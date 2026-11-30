"""Conservative incremental format-2 fields, without a spatial routing cutoff.

A finite old pixel can change only if a route reaches an edited arc tail before
its old arrival upper bound. Reverse multi-source Dijkstra bounds that prefix.
Newly reachable targets are checked separately on the SCC condensation graphs.
All geometry/window intersections and changed source roads are invalidated.
"""
from collections import OrderedDict
from copy import deepcopy
import heapq
import json
from pathlib import Path
import struct
import time
import numpy as np
from .configuration import atomic_json, own, stamp
from .timefields import Archive, CHUNK, FIELD, load_prepared, predict
from .cache import prepare_build
from .cache_build import make_container
from .vector_update import (read_vector,apply_edits,filter_components,differences,
                            update_cells,write_release)
from ..runtime import ROOT


def reverse_distances(v,tails):
    """One exact float64 reverse search for all edited tails; no city radius limit."""
    a=v.arcs;order=np.argsort(a['v'],kind='stable');a=a[order]
    offsets=np.r_[0,np.cumsum(np.bincount(a['v'],minlength=len(v.nodes)))];dist=np.full(len(v.nodes),np.inf)
    queue=[]
    for node in tails:
        if node<len(dist):dist[node]=0.;heapq.heappush(queue,(0.,node))
    while queue:
        t,node=heapq.heappop(queue)
        if t!=dist[node]:continue
        for arc in a[offsets[node]:offsets[node+1]]:
            u=int(arc['u']);candidate=t+float(arc['delay'])+float(arc['move'])
            if candidate<dist[u]:dist[u]=candidate;heapq.heappush(queue,(candidate,u))
    return dist


def source_nodes(v,origins):
    by_p=np.full((len(v.ids),2),-1,dtype=int)
    by_p[v.arcs['p'],1-v.arcs['forward']]=np.arange(len(v.arcs))
    p=origins['physical'];ref=v.arcs[np.max(by_p[p],axis=1)]
    start=np.where(ref['forward'],ref['u'],ref['v']);end=np.where(ref['forward'],ref['v'],ref['u'])
    return by_p,start,end


def source_distances(v,origins,dist):
    by_p,start,end=source_nodes(v,origins);f=origins['fraction'];out=np.full(len(origins),np.inf)
    at_start=f<=1e-12;at_end=f>=1-1e-12;inside=~(at_start|at_end)
    out[at_start]=dist[start[at_start]];out[at_end]=dist[end[at_end]]
    for col in (0,1):
        indices=by_p[origins['physical'],col];hit=inside&(indices>=0);arcs=v.arcs[indices[hit]]
        movement=np.where(arcs['forward'],1-f[hit],f[hit])*arcs['move']
        out[hit]=np.minimum(out[hit],movement+dist[arcs['v']])
    return out


def windows(origins):
    lower=np.floor(np.column_stack((origins['x'],origins['y']))/10)*10-1500
    return np.column_stack((lower,lower+3000))


def road_boxes(v,roads):
    result=[]
    for p in roads:
        xy=v.road(p)
        if len(xy):result.append([xy[:,0].min()-10,xy[:,1].min()-10,xy[:,0].max()+10,xy[:,1].max()+10])
    return np.asarray(result,dtype=float).reshape(-1,4)


def spatial_hits(tree,boxes):
    import shapely
    if not len(boxes):return np.empty(0,dtype=int)
    return np.unique(tree.query(shapely.box(*boxes.T),predicate='intersects')[1])


class Reachability:
    """Shared source-component reachability; never merge by XY coordinates."""
    def __init__(self,v):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        a=v.arcs;adj=csr_matrix((np.ones(len(a),dtype='u1'),(a['u'],a['v'])),shape=(len(v.nodes),len(v.nodes)))
        adj.data[:]=1
        count,self.component=connected_components(adj,directed=True,connection='strong')
        u,w=self.component[a['u']],self.component[a['v']];hit=u!=w
        self.dag=csr_matrix((np.ones(np.count_nonzero(hit),dtype='i8'),(u[hit],w[hit])),shape=(count,count))
        self.cache=OrderedDict();self.v=v

    def roads(self,seeds):
        key=tuple(sorted(set(map(int,self.component[list(seeds)]))))
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        reached=np.zeros(self.dag.shape[0],bool);stack=list(key);reached[stack]=True
        while stack:
            u=stack.pop()
            for w in self.dag.indices[self.dag.indptr[u]:self.dag.indptr[u+1]]:
                if not reached[w]:reached[w]=True;stack.append(int(w))
        roads=np.zeros(len(self.v.ids),bool);a=self.v.arcs
        roads[a['p'][reached[self.component[a['u']]]]]=True
        self.cache[key]=roads
        if len(self.cache)>32:self.cache.popitem(last=False)
        return roads


def newly_reachable_fields(old,new,origins,candidates,tree):
    if not len(candidates):return np.zeros(len(origins),bool),0
    before=Reachability(old);after=Reachability(new);subset=origins[candidates];by_p,start,end=source_nodes(old,subset)
    groups={}
    for j,i in enumerate(candidates):
        o=origins[i];f=float(o['fraction']);p=int(o['physical'])
        if f<=1e-12:seeds=(int(start[j]),)
        elif f>=1-1e-12:seeds=(int(end[j]),)
        else:seeds=tuple(int(old.arcs[k]['v']) for k in by_p[p] if k>=0)
        key=(tuple(sorted(set(map(int,before.component[list(seeds)])))),tuple(sorted(set(map(int,after.component[list(seeds)])))))
        groups.setdefault(key,[seeds,[]])[1].append(int(i))
    affected=np.zeros(len(origins),bool)
    for seeds,indices in groups.values():
        oldroads=before.roads(seeds);newroads=after.roads(seeds).copy();newroads[:len(oldroads)]&=~oldroads
        expanded=np.flatnonzero(newroads)
        if len(expanded):
            hits=spatial_hits(tree,road_boxes(new,expanded));affected[np.intersect1d(hits,indices,assume_unique=False)]=True
    return affected,len(groups)


def anchor_key(o):
    return (int(o['physical']),float(o['fraction']),float(o['x']),float(o['y']),int(o['col']),int(o['row']))


def finite_bound(archive,aid,record,decode=False):
    """Certified old truth upper bound, including frozen-codebook escapes.

Legacy releases need no all-city index rebuild. Decode only coarse candidates;
use symbol interval upper edges, rather than approximate representatives.
"""
    _,_,_,n,nf,extra,stream=record
    if not nf:return 0.
    o=archive.d['anchors'][aid];lo=np.floor([o['x']/10,o['y']/10])*10-1500
    corners=np.array([[lo[0]+5,lo[1]+5],[lo[0]+2995,lo[1]+5],[lo[0]+5,lo[1]+2995],[lo[0]+2995,lo[1]+2995]])
    radius=float(np.linalg.norm(corners-np.array([o['x'],o['y']]),axis=1).max())
    curve=archive.cfg['curve']
    if curve['kind']=='linear':prediction=max(0.,float(predict(curve,np.array([radius]))[0]))
    elif curve['kind']=='quadratic':
        a,b=curve['coefficients'];rs=[0.,radius]
        if b and 0<-a/(2*b)*1000<radius:rs.append(-a/(2*b)*1000)
        prediction=float(predict(curve,np.asarray(rs)).max())
    else:
        vals=np.asarray(curve['values']);r=np.asarray(curve['r_m'])
        prediction=max(float(predict(curve,np.array([0.,radius])).max()),float(vals[r<=radius].max(initial=-np.inf)))
    bound=0.;ne=len(extra)//4
    if nf>ne:
        delta=3600.+1e-9
        if decode:
            codes=np.frombuffer(archive.native.decode(archive.model,stream,np.array([n],'<u4')),'u1')
            normal=codes[codes<254]
            if len(normal)!=nf-ne or np.count_nonzero(codes==254)!=ne:raise ValueError('Legacy field finite-symbol count mismatch')
            delta=min(delta,float(np.asarray(archive.cfg['edges_s'])[int(normal.max())+1]))
        bound=max(0.,prediction+delta)
    if ne:bound=max(bound,float(np.frombuffer(extra,'<u4').max())+.5)
    return bound+1e-6


def classify(base,old,new,diff,prepared):
    import shapely
    origins=prepared['anchors'];count=len(origins);lookup={}
    for aid,o in enumerate(base.d['anchors']):
        if base.fields[aid]['chunk']>=0:lookup.setdefault(anchor_key(o),aid)
    mapping=np.array([lookup.get(anchor_key(o),-1) for o in origins],dtype='<i8')
    geometry=np.unique(diff['geometry']);tree=shapely.STRtree(shapely.box(*windows(origins).T))
    bounds=np.full(count,np.nan);reasons=np.zeros(count,dtype='<u1')
    reasons[mapping<0]|=1
    reasons[np.isin(origins['physical'],diff['changed'])]|=2
    boxes=np.vstack((road_boxes(old,[p for p in geometry if p<len(old.ids)]),road_boxes(new,geometry)))
    reasons[spatial_hits(tree,boxes)]|=4
    dist=source_distances(old,origins[mapping>=0],reverse_distances(old,diff['tails']))
    proximity=np.full(count,np.inf);proximity[mapping>=0]=dist
    knownpath=base.folder/'field-max-times.npy';known=np.load(knownpath,mmap_mode='r') if knownpath.exists() else None
    if known is not None and known.shape!=(len(base.fields),):raise ValueError('Invalid base field bound index')
    missing_support=[];decoded=0
    # Traversing by chunk lets one decompression serve up to 64 independent fields.
    matched=np.flatnonzero(mapping>=0);matched=matched[np.argsort(base.fields['chunk'][mapping[matched]],kind='stable')]
    for k,i in enumerate(matched):
        aid=int(mapping[i]);entry=base.fields[aid];record=base.chunk(int(entry['chunk']))[int(entry['record'])]
        if record[0]!=aid:raise ValueError('Base record identity mismatch')
        value=float(known[aid]) if known is not None else np.nan
        if not np.isfinite(value):
            value=finite_bound(base,aid,record)
            if reasons[i]==0 and proximity[i]<=value+max(1e-6,abs(value)*1e-8):
                value=finite_bound(base,aid,record,decode=True);decoded+=1
        bounds[i]=value
        if proximity[i]<=value+max(1e-6,abs(value)*1e-8):reasons[i]|=8
        if reasons[i]==0 and record[4]<record[3]:missing_support.append(int(i))
        if (k+1)%4096==0:print(json.dumps(dict(stage='classifying-fields',done=k+1,total=len(matched))),flush=True)
    groups=0
    if diff['reachability_may_expand']:
        expansion,groups=newly_reachable_fields(old,new,origins,np.asarray(missing_support,dtype=int),tree)
        reasons[expansion]|=16
    # Alias/root definitions are regenerated from the complete edited topology.
    full=np.array([i for i in range(count) if i not in prepared['aliases']],dtype=int)
    reused=full[reasons[full]==0];changed=full[reasons[full]!=0]
    return mapping,bounds,reasons,dict(total_full_fields=len(full),reused_fields=len(reused),rebuilt_fields=len(changed),
        reuse_fraction=len(reused)/max(len(full),1),legacy_fields_decoded=decoded,reachability_source_groups=groups,
        reasons={name:int(np.count_nonzero(reasons[full]&bit)) for bit,name in ((1,'new_or_moved_anchor'),(2,'edited_source_road'),(4,'changed_window_geometry'),(8,'routing_prefix_within_old_arrival_bound'),(16,'newly_reachable_targets'))})


def seed_fields(base,folder,prepared,mapping,bounds,reasons,limit):
    """Remap headers and group unchanged ANS streams, without decoding/reencoding."""
    folder=Path(folder);count=len(prepared['anchors']);full=np.array([i for i in range(count) if i not in prepared['aliases']],dtype=int)
    # Without reuse.json these are exclusively uncommitted seed artifacts.
    # Clear only their exact owned paths before retrying a partial seed commit.
    for name in ('seed-fields.npy','seed-chunks.npy','seed-bounds.npy','seed.pack','fields.npy','chunks.npy','field-max-times.npy','fields.pack','checkpoint.json'):
        path=folder/name
        if path.exists():path.unlink()
    reuse=full[reasons[full]==0];reuse=reuse[np.argsort(base.fields['chunk'][mapping[reuse]],kind='stable')]
    capacity=(len(full)+63)//64+1
    index=np.lib.format.open_memmap(folder/'seed-fields.npy',mode='w+',dtype=FIELD,shape=(count,));index[:]=(-1,-1)
    chunks=np.lib.format.open_memmap(folder/'seed-chunks.npy',mode='w+',dtype=CHUNK,shape=(capacity,));chunks[:]=0
    maxima=np.lib.format.open_memmap(folder/'seed-bounds.npy',mode='w+',dtype='<f8',shape=(count,));maxima[:]=np.nan
    pending=[];ids=[];nc=0
    fixed=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file() and p.name!='seed.pack')
    with (folder/'seed.pack').open('wb') as pack:
        def flush():
            nonlocal nc
            blob=make_container(pending)
            if fixed+pack.tell()+len(blob)+20_000_000>limit:raise ValueError('Reused cache exceeds byte budget')
            offset=pack.tell();pack.write(blob);chunks[nc]=(offset,len(blob),len(pending))
            for j,i in enumerate(ids):index[i]=(nc,j)
            nc+=1;pending.clear();ids.clear()
        for i in reuse:
            aid=int(mapping[i]);entry=base.fields[aid]
            stored,left,bottom,n,nf,extra,stream=base.chunk(int(entry['chunk']))[int(entry['record'])]
            if stored!=aid:raise ValueError('Base anchor ID mismatch')
            pending.append((struct.pack('<IiiIII',int(i),left,bottom,n,nf,len(extra)//4),extra,stream));ids.append(int(i));maxima[i]=bounds[i]
            if len(pending)==64:flush()
        if pending:flush()
        pack_bytes=pack.tell();pack.flush()
    index.flush();chunks.flush();maxima.flush();del index,chunks,maxima
    for src,dst in (('seed-fields.npy','fields.npy'),('seed-chunks.npy','chunks.npy'),('seed-bounds.npy','field-max-times.npy'),('seed.pack','fields.pack')):
        (folder/src).replace(folder/dst)
    atomic_json(folder/'checkpoint.json',dict(done=len(reuse),chunks=nc,pack_bytes=pack_bytes))
    atomic_json(folder/'reuse.json',dict(reused_fields=len(reuse),chunks=nc,pack_bytes=pack_bytes,streams_reencoded=False))


def update(config,output,base_folder,edit_path,dry_run=False):
    from .ingestion import prepare_mask
    from .manifold.common import writer_lock
    from ..unified import validate_graph_sources
    started=time.perf_counter();output=Path(output).resolve();base_folder=Path(base_folder).resolve();edit_path=Path(edit_path).resolve()
    if output==ROOT or not output.is_relative_to(ROOT) or output==base_folder or output.is_relative_to(base_folder) or base_folder.is_relative_to(output):
        raise ValueError('Incremental output must be a separate workspace job, outside the base cache')
    baseinfo=json.loads((base_folder/'preparation.json').read_text());basegraph=ROOT/baseinfo['graph'];basevector=basegraph.parent
    if output==basevector or output.is_relative_to(basevector) or basevector.is_relative_to(output):raise ValueError('Output overlaps the base vector release')
    report=json.loads((basevector/'filter.json').read_text());validate_graph_sources(config,report)
    if baseinfo['dataset']!=config['dataset'] or report['dataset']!=config['dataset']:raise ValueError('Base cache dataset mismatch')
    if baseinfo['spacing_m']!=config['cache']['anchor_spacing_m'] or (baseinfo['pixel_m'],baseinfo['window_m'])!=(10,3000):raise ValueError('Incremental updates require the same spacing and format-2 grid')
    if (report['maximum_component_length_m'],report.get('population','all'))!=(config['graph']['component_max_m'],config['graph']['population']):raise ValueError('Incremental updates cannot change the graph filtering policy')
    boundary=ROOT/baseinfo['boundary']
    original_boundary=ROOT/baseinfo.get('incremental_base_boundary',baseinfo['boundary'])
    if config['cache']['boundary'] and (ROOT/config['cache']['boundary']).resolve() not in (boundary.resolve(),original_boundary.resolve()):raise ValueError('Incremental updates cannot change the origin boundary')
    document=json.loads(edit_path.read_text(encoding='utf-8'))
    if document.get('dataset',config['dataset'])!=config['dataset']:raise ValueError('Road edits dataset mismatch')
    protected=[base_folder/n for n in ('manifest.json','preparation.json','lookup.npz','codec.json','model.u16.zst','fields.npy','chunks.npy','fields.pack','mask.bin.gz')]
    protected += [basegraph,basevector/'filter.json',base_folder/baseinfo['cells_file'],boundary,original_boundary,edit_path]
    for p in (basevector/'physical_ids.json',basevector/'access-rules.json',base_folder/'field-max-times.npy',base_folder/'geometry-cumulative.npy'):
        if p.exists():protected.append(p)
    parameters=dict(contract='incremental-cache-v1',config=config,base_cache=str(base_folder),road_edits=str(edit_path))
    output.mkdir(parents=True,exist_ok=True)
    with writer_lock(output/'pipeline.lock'):
        own(output,dict(config=config,indices=None),[])
        own(output/'update-contract',parameters,protected)
        if (output/'update-result.json').exists():
            result=json.loads((output/'update-result.json').read_text())
            if result.get('status')=='complete':return result
        with Archive(base_folder) as base:
            if base.manifest.get('verification')!='passed':raise ValueError('Incremental updates require a verified complete base cache')
            old=read_vector(basegraph);new,excluded=filter_components(apply_edits(old,document),config['graph']);diff=differences(old,new)
            vector=output/'graphs'/config['dataset'];cache=output/'cache'
            guard=vector/'update-vector.json'
            if not guard.exists():
                target=write_release(new,basevector,vector,boundary,report,excluded,diff,edit_path,baseinfo['crs'])
                atomic_json(guard,dict(graph=stamp(vector/'graph.bin'),boundary=str(target)))
            else:
                saved=json.loads(guard.read_text());target=Path(saved['boundary'])
                if saved['graph']!=stamp(vector/'graph.bin'):raise ValueError('Owned updated graph changed')
            mask=vector/'_mask/mask.bin';prepare_mask(target,baseinfo['crs'],mask)
            if not (vector/'cells.bin').exists() or not (vector/'cell-update.json').exists():cellmetrics=update_cells(base_folder/baseinfo['cells_file'],new,diff['geometry'],mask,vector/'cells.bin');atomic_json(vector/'cell-update.json',cellmetrics)
            else:cellmetrics=json.loads((vector/'cell-update.json').read_text())
            effective=deepcopy(config);effective['cache']['boundary']=str(target);effective['cache']['codec_seed']=str(base_folder)
            prepare_build(effective,cache,vector/'graph.bin',vector/'cells.bin',prepare_only=True,reference_graph=basegraph,reference_cache=base_folder)
            if not json.loads((cache/'preparation.json').read_text()).get('incremental_base_boundary'):
                prepared_info=json.loads((cache/'preparation.json').read_text());prepared_info['incremental_base_boundary']=str(original_boundary.resolve())
                # The copied boundary remains guarded; this stamp also protects reuse through the original configuration.
                prepared_info['sources'].append(dict(path=str(original_boundary.resolve()),bytes=original_boundary.stat().st_size,mtime_ns=original_boundary.stat().st_mtime_ns))
                atomic_json(cache/'preparation.json',prepared_info)
            d,_,aliases,info=load_prepared(cache);d['aliases']=aliases
            planpath=output/'field-update-plan.npz'
            if planpath.exists() and (output/'update-plan.json').exists():
                with np.load(planpath) as plan:mapping,bounds,reasons=(plan[k] for k in ('mapping','bounds','reasons'))
                metrics=json.loads((output/'update-plan.json').read_text())
            else:
                mapping,bounds,reasons,fields=classify(base,old,new,diff,d)
                tmp=planpath.with_suffix('.pending')
                with tmp.open('wb') as f:np.savez_compressed(f,mapping=mapping,bounds=bounds,reasons=reasons)
                tmp.replace(planpath)
                metrics=dict(dataset=config['dataset'],base_cache=str(base_folder),vector=str(vector),cache=str(cache),changes=diff,cell_update=cellmetrics,fields=fields,
                    rule='Old-route prefix lower bounds plus geometry/source identity and directed newly reachable target checks; no fixed geographic cutoff',
                    downstream='Coverage/features/fits/terrain are not inherited from the old road release')
                atomic_json(output/'update-plan.json',metrics)
            print(json.dumps(dict(stage='incremental-plan',**metrics['fields'])),flush=True)
            if dry_run:return dict(status='planned',**metrics,seconds=time.perf_counter()-started)
            if not (cache/'reuse.json').exists():seed_fields(base,cache,d,mapping,bounds,reasons,effective['cache']['limit_bytes'])
            full=np.array([i for i in range(len(d['anchors'])) if i not in aliases],dtype=int);changed=full[reasons[full]!=0]
            affected_origins=np.flatnonzero(np.any(reasons[d['refs']]!=0,axis=1))
            samples=affected_origins[np.linspace(0,len(affected_origins)-1,min(32,len(affected_origins)),dtype=int)] if len(affected_origins) else []
            own(output/'update-contract',parameters,protected)
        manifest=prepare_build(effective,cache,vector/'graph.bin',vector/'cells.bin',field_ids=changed,sample_indices=samples,reference_graph=basegraph,reference_cache=base_folder)
        if manifest.get('status')!='complete' or manifest.get('verification')!='passed':raise RuntimeError('Incremental fields are incomplete; resume the same job')
        own(output/'update-contract',parameters,protected)
        result=dict(status='complete',**metrics,seconds=time.perf_counter()-started,validation=manifest['storage_validation'])
        atomic_json(output/'update-result.json',result)
        atomic_json(output/'stages/graph.json',dict(stage='graph',status='complete',result=dict(graph=str(vector/'graph.bin'),incremental=True)))
        atomic_json(output/'stages/cache.json',dict(stage='cache',status='complete',result=dict(cache=str(cache),incremental=True)))
        return result

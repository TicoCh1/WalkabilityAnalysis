"""Topology anchor preparation on a declared graph and road-cell inventory."""
import math
import struct
from collections import defaultdict
import numpy as np
import shapely
from .timefields import ARC, VISIT, cost_to_exit
from ..runtime import ROOT
ORIGIN=np.dtype([('physical','<u4'),('pad','<u4'),('fraction','<f8'),('x','<f8'),('y','<f8'),('col','<i4'),('row','<i4')])
BOUNDS=[528000,179000,533000,184000]
def anchor_stops(length, max_anchor_spacing_m, closed=False):
    n = max(1, math.ceil(length/max_anchor_spacing_m))
    if closed: n = max(2, n)
    return np.linspace(0, length, n+1)

def topology_terminals(adj, degree, lengths):
    return {n for n,es in adj.items() if degree[n]!=2 or len(es)!=2
            or any(lengths[p]<=1e-9 for p in es)}

def sample_road_origins(segments, indices, pids, a, delta, segment_lengths,
                        cumulative, offsets, lengths, bounds, pixel_m,
                        candidate_centres=None, boundary=None):
    """Bounded-memory nearest point constrained to the target cell and boundary."""
    if candidate_centres is None:
        x0,y0,x1,y1 = bounds
        xs,ys = np.meshgrid(np.arange(x0+pixel_m/2,x1,pixel_m),np.arange(y0+pixel_m/2,y1,pixel_m))
        candidates = np.column_stack((xs.ravel(),ys.ravel()))
    else:
        candidates = np.asarray(candidate_centres)
    tree = shapely.STRtree(segments); records=[]
    if boundary is not None: shapely.prepare(boundary)
    for begin in range(0,len(candidates),32768):
        xy = candidates[begin:begin+32768]
        if boundary is not None: xy = xy[shapely.covers(boundary,shapely.points(xy))]
        if not len(xy): continue
        xs,ys = xy.T; half = pixel_m/2
        boxes = shapely.box(xs-half,ys-half,xs+half,ys+half)
        if boundary is not None:
            edge = ~shapely.covers(boundary,boxes)
            boxes[edge] = shapely.intersection(boxes[edge],boundary)
        hc,hs = tree.query(boxes,predicate='intersects')
        if not len(hc): continue
        clipped = shapely.intersection(segments[hs],boxes[hc])
        centres = shapely.points(xs[hc],ys[hc]); distance = shapely.distance(clipped,centres)
        hp = pids[hs]; order = np.lexsort((hp,distance,hc))
        _,first = np.unique(hc[order],return_index=True); chosen = order[first]
        selected_cells = hc[chosen]; selected_segments = indices[hs[chosen]]; selected_roads = hp[chosen]
        closest = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(centres[chosen],clipped[chosen]),-1))
        t = np.sum((closest-a[selected_segments])*delta[selected_segments],axis=1)/segment_lengths[selected_segments]**2
        fractions = (cumulative[selected_segments]-cumulative[offsets[selected_roads]]+t*segment_lengths[selected_segments])/lengths[selected_roads]
        origins = np.zeros(len(chosen),dtype=ORIGIN)
        origins['physical'] = selected_roads; origins['fraction'] = np.clip(fractions,0,1)
        origins['x'],origins['y'] = closest.T
        origins['col'] = (xs[selected_cells]//pixel_m).astype(int); origins['row'] = (ys[selected_cells]//pixel_m).astype(int)
        records.append(origins)
    return np.concatenate(records) if records else np.zeros(0,dtype=ORIGIN)

def prepare(max_anchor_spacing_m=100, chain_mode='compatible', bounds=None,
            pixel_m=10, cells_path=None, candidate_centres=None, boundary=None, graph_path=None,
            reference_graph_path=None,reference_cumulative_path=None):
    if not math.isfinite(max_anchor_spacing_m) or max_anchor_spacing_m<=0:
        raise ValueError('Anchor spacing must be positive and finite')
    if chain_mode not in ('compatible', 'topology'):
        raise ValueError('Unknown chain mode')
    bounds = list(BOUNDS if bounds is None else bounds)
    graph = ROOT/'outputs/network-cleaning/london/graph.bin' if graph_path is None else graph_path
    cells = ROOT/'outputs/network-cleaning/london/cells.bin' if cells_path is None else cells_path
    stamps = [{'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size,
               'mtime_ns': p.stat().st_mtime_ns} for p in (graph,cells)]
    with graph.open('rb') as f:
        _, nn, nr, na, nv, *_ = struct.unpack('<8I', f.read(32))
    arcs = np.memmap(graph, mode='r', dtype=ARC, offset=32+nn*16, shape=(na,))
    offsets = np.memmap(graph, mode='r', dtype='<u8', offset=32+nn*16+na*32, shape=(nr+1,))
    points = np.memmap(graph, mode='r', dtype='<f8', offset=32+nn*16+na*32+(nr+1)*8, shape=(nv,2))
    physical = np.full((nr,2), -1, dtype=np.int32)
    physical[arcs['p'],1-arcs['forward']] = np.arange(na)
    active = np.flatnonzero(np.any(physical>=0,axis=1))
    ref = np.max(physical,axis=1)
    selected = arcs[ref[active]]
    u = np.full(nr,-1,dtype=np.int64);v=u.copy()
    u[active]=np.where(selected['forward'],selected['u'],selected['v'])
    v[active]=np.where(selected['forward'],selected['v'],selected['u'])
    degree=np.bincount(np.concatenate((u[active],v[active])),minlength=nn)
    a,b=points[:-1],points[1:]
    delta=b-a
    segment_lengths=np.linalg.norm(delta,axis=1)
    ends=np.asarray(offsets[1:],dtype=np.int64)-1
    ends=ends[(ends>=0)&(ends<len(segment_lengths))]
    segment_lengths[ends]=0
    cumulative=np.concatenate(([0.],np.cumsum(segment_lengths)))
    if reference_graph_path is not None:
        # Preserve the original floating-point arc-length offsets on unchanged
        # physical roads. An earlier road edit must not move every later anchor
        # through citywide cumulative-sum cancellation noise.
        from .vector_update import read_vector
        reference=read_vector(reference_graph_path)
        old_segments=np.linalg.norm(np.diff(reference.points,axis=0),axis=1)
        old_ends=reference.offsets[1:].astype('i8')-1
        old_segments[old_ends[(old_ends>=0)&(old_ends<len(old_segments))]]=0
        old_cumulative=np.load(reference_cumulative_path) if reference_cumulative_path else np.r_[0.,np.cumsum(old_segments)]
        if old_cumulative.shape!=(len(reference.points),):raise ValueError('Reference geometry cumulative index shape mismatch')
        for p in range(min(nr,len(reference.ids))):
            begin,end=int(offsets[p]),int(offsets[p+1]);old_begin,old_end=int(reference.offsets[p]),int(reference.offsets[p+1])
            if np.array_equal(points[begin:end],reference.points[old_begin:old_end]):
                cumulative[begin:end]=old_cumulative[old_begin:old_end]
    # Removed leading roads may have zero offsets: avoid unsigned -1 wraparound.
    lengths=cumulative[np.maximum(offsets[1:].astype('i8')-1,0)]-cumulative[np.minimum(offsets[:-1],nv-1)]
    lengths[np.diff(offsets)<2]=0
    x0,y0,x1,y1=bounds
    keep=((np.maximum(a[:,0],b[:,0])>=x0)&(np.minimum(a[:,0],b[:,0])<=x1)
          &(np.maximum(a[:,1],b[:,1])>=y0)&(np.minimum(a[:,1],b[:,1])<=y1)
          & (segment_lengths>0))
    indices=np.flatnonzero(keep)
    segments=shapely.linestrings(np.stack((a[keep],b[keep]),axis=1))
    pids=np.searchsorted(offsets,indices,side='right')-1
    boxes=shapely.box(*bounds)
    local=np.unique(pids[shapely.intersects(segments,boxes)])
    adj=defaultdict(list)
    for p in local:
        adj[int(u[p])].append(int(p));adj[int(v[p])].append(int(p))

    # Contraction is allowed only across a bidirectional, zero-entry-delay,
    # constant-speed degree-two join. Other cost/direction changes stay anchors.
    compatible=np.zeros(nr,dtype=bool);speeds=np.zeros(nr)
    both=active[np.all(physical[active]>=0,axis=1)]
    af,ab=arcs[physical[both,0]],arcs[physical[both,1]]
    compatible[both]=(af['delay']==0)&(ab['delay']==0)&np.isclose(af['move'],ab['move'],rtol=1e-10,atol=1e-8)
    speeds[both]=af['move']/lengths[both]
    compatible_terminal={n for n,es in adj.items() if degree[n]!=2 or len(es)!=2
              or not all(compatible[p] for p in es)
              or not math.isclose(speeds[es[0]],speeds[es[1]],rel_tol=1e-8,abs_tol=1e-8)}
    # Topology mode retains physical edges and their directional costs; only
    # anchor placement crosses these joins. Its decoder must integrate costs
    # edge by edge, not multiply a whole chain by the source edge's speed.
    terminal = compatible_terminal if chain_mode == 'compatible' else topology_terminals(adj, degree, lengths)
    road_chain={};road_start={};road_forward={};chains=[];visited=set()
    def walk(start,edge):
        node=start;distance=0.;parts=[];cid=len(chains)
        while edge not in visited:
            visited.add(edge);forward=int(u[edge])==node
            road_chain[edge]=cid;road_start[edge]=distance;road_forward[edge]=forward
            parts.append((edge,forward,distance));distance+=float(lengths[edge])
            node=int(v[edge]) if forward else int(u[edge])
            if node in terminal:break
            candidates=[p for p in adj[node] if p not in visited]
            if not candidates:break
            edge=candidates[0]
        chains.append({'start':start,'end':node,'length':distance,'parts':parts})
    for node in sorted(terminal):
        for edge in adj[node]:
            if edge not in visited:walk(node,edge)
    for p in local:
        if int(p) not in visited:walk(int(u[p]),int(p))

    origins=sample_road_origins(segments,indices,pids,a,delta,segment_lengths,cumulative,offsets,lengths,
                                bounds,pixel_m,candidate_centres,boundary)
    # Match the prior benchmark's spatial gzip grouping and ordering.
    order=np.lexsort((origins['col'],origins['row'],origins['row']//8,origins['col']//8))
    origins=origins[order]
    used_chains=sorted({road_chain[int(p)] for p in origins['physical']})
    anchor_records=[];node_anchor={};chain_anchors={};chain_stops={}
    def record_at(cid,s):
        ch=chains[cid];parts=ch['parts']
        k=min(len(parts)-1,max(0,np.searchsorted([p[2] for p in parts],s,side='right')-1))
        p,forward,start=parts[k];f=np.clip((s-start)/lengths[p],0,1)
        if not forward:f=1-f
        vertex_start=int(offsets[p]);vertex_end=int(offsets[p+1])
        target=cumulative[vertex_start]+f*lengths[p]
        j=int(np.searchsorted(cumulative[vertex_start:vertex_end],target,side='right'))-1
        j=min(vertex_end-vertex_start-2,max(0,j))+vertex_start
        ratio=np.clip((target-cumulative[j])/segment_lengths[j],0,1)
        xy=points[j]+ratio*(points[j+1]-points[j])
        return (p,0,f,float(xy[0]),float(xy[1]),int(xy[0]//pixel_m),int(xy[1]//pixel_m))
    for cid in used_chains:
        ch=chains[cid];stops=anchor_stops(ch['length'],max_anchor_spacing_m,ch['start']==ch['end'])
        n=len(stops)-1;ids=[]
        for j,s in enumerate(stops):
            node=ch['start'] if j==0 else ch['end'] if j==n else None
            if node is not None and node in node_anchor:aid=node_anchor[node]
            else:
                aid=len(anchor_records);anchor_records.append(record_at(cid,s))
                if node is not None:node_anchor[node]=aid
            ids.append(aid)
        chain_anchors[cid]=ids;chain_stops[cid]=stops
    refs=np.zeros((len(origins),2),dtype=np.int32);fractions=np.zeros(len(origins));positions=np.zeros(len(origins));origin_chains=np.zeros(len(origins),dtype=np.int32);intervals=np.zeros((len(origins),2))
    for i,o in enumerate(origins):
        p=int(o['physical']);cid=road_chain[p];origin_chains[i]=cid
        s=road_start[p]+(float(o['fraction']) if road_forward[p] else 1-float(o['fraction']))*lengths[p]
        positions[i]=s;stops=chain_stops[cid];k=min(len(stops)-2,max(0,int(np.searchsorted(stops,s,side='right'))-1))
        refs[i]=chain_anchors[cid][k:k+2];intervals[i]=stops[k:k+2]
        fractions[i]=np.clip((s-stops[k])/(stops[k+1]-stops[k]),0,1)
    anchors=np.array(anchor_records,dtype=ORIGIN)
    # Omit anchors that no selected 10 m origin actually references.
    used=np.unique(refs);old_to_new=np.full(len(anchors),-1,dtype=np.int32)
    used=used[np.lexsort((anchors[used]['col'],anchors[used]['row'],anchors[used]['row']//8,anchors[used]['col']//8))]
    old_to_new[used]=np.arange(len(used));anchors=anchors[used];refs=old_to_new[refs]
    with cells.open('rb') as f:cn,co,cv=struct.unpack('<3Q',f.read(24))
    centres=np.memmap(cells,mode='r',dtype='<f8',offset=24,shape=(cn,2))
    voff=np.memmap(cells,mode='r',dtype='<u8',offset=24+cn*16,shape=(co,))
    visits=np.memmap(cells,mode='r',dtype=VISIT,offset=24+cn*16+co*8,shape=(cv,))
    cellxy=np.floor(centres/pixel_m).astype(np.int32)
    return locals()
def build_aliases(d):
    """Use global physical degrees, so ROI cuts cannot create false dead ends.

    Stop at the first junction, missing local continuation, or visited edge.
    Keep the furthest existing anchor as the root. Every omitted anchor must
    have a legal forward path to it. Isolated paths retain one root, not a cycle.
    """
    paths = []; visited = set(); anchors = d['anchors']
    road_anchors = {}; node_anchors = {}
    for aid, anchor in enumerate(anchors):
        p = int(anchor['physical']); f = float(anchor['fraction'])
        road_anchors.setdefault(p, []).append((aid, f))
        if f <= 1e-12: node_anchors[int(d['u'][p])] = aid
        elif f >= 1-1e-12: node_anchors[int(d['v'][p])] = aid
    aliases = {}; candidates = 0; one_way = 0
    for leaf in sorted(n for n in d['adj'] if d['degree'][n] == 1):
        edge = d['adj'][leaf][0]
        if edge in visited: continue
        node = leaf; length = 0.; parts = []; stops = [(node, 0.)]
        while edge not in visited:
            visited.add(edge); forward = int(d['u'][edge]) == node
            parts.append((edge, forward, length)); length += float(d['lengths'][edge])
            node = int(d['v'][edge]) if forward else int(d['u'][edge]); stops.append((node, length))
            if d['degree'][node] != 2 or len(d['adj'].get(node, [])) != 2: break
            other = [p for p in d['adj'][node] if p != edge]
            edge = other[0]
        positions = {}
        for p, forward, start in parts:
            for aid, f in road_anchors.get(p, []):
                positions[aid] = start + (f if forward else 1-f) * float(d['lengths'][p])
        for node, s in stops:
            if node in node_anchors: positions[node_anchors[node]] = s
        if len(positions) < 2: continue
        root = max(positions, key=lambda k: (positions[k], k)); root_s = positions[root]
        path = {'parts': parts, 'length': length, 'root': int(root), 'root_position': root_s}
        current = []
        for aid, position in positions.items():
            if aid == root or position >= root_s - 1e-9: continue
            candidates += 1; offset = cost_to_exit(d, path, position, root_s)
            if not math.isfinite(offset): continue
            assert aid not in aliases
            current.append((aid, position, offset))
        if not current: continue
        pid = len(paths); paths.append(path)
        for aid, position, offset in current:
            aliases[aid] = {'root': int(root), 'path': pid, 'position': position, 'offset': offset}
        if any(np.count_nonzero(d['physical'][p] >= 0) == 1 for p, _, _ in parts):
            one_way += len(current)
    assert not any(a['root'] in aliases for a in aliases.values())
    return paths, aliases, {'candidate_aliases': candidates, 'blocked_by_direction': candidates-len(aliases),
                            'aliased_anchors_on_paths_with_oneway_edges': one_way,
                            'optimized_paths': len(paths), 'removed_full_fields': len(aliases),
                            'unique_exit_roots': len({a['root'] for a in aliases.values()})}

"""Parameterized timefield -> polar/Fourier features, with streamed border completion."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import struct
import subprocess
import time
import uuid
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from .timefields import Archive
from .configuration import own,atomic_json
from .native import build
from .polar_baseline import read_exact
from ..runtime import ROOT

def sector_operator(policy):
    radius=policy['radius_m'];side=int(radius/5);q=int(10/policy['quadrature_m'])
    if radius==1200 and policy['rings']==24 and policy['sectors']==72 and q==10:
        registered=json.loads((ROOT/'config/inner-ulez-research.json').read_text())['paths']['polar_operator']
        if (ROOT/registered).exists():return sparse.load_npz(ROOT/registered)
    width=side*q;coords=(np.arange(width)+.5)/q*10-radius
    # Blocked construction avoids the six full-city quadrature work arrays.
    parts=[];nr,nt=policy['rings'],policy['sectors']
    for begin in range(0,width,128):
        x,y=np.meshgrid(coords,coords[begin:begin+128]);r=np.hypot(x,y);hit=r<radius
        rr,cc=np.nonzero(hit);ring=np.minimum(nr-1,np.floor(r[hit]/(radius/nr)).astype('i4'))
        angle=np.mod(np.arctan2(y[hit],x[hit])+np.pi/nt,2*np.pi)
        sector=np.floor(angle*nt/(2*np.pi)).astype('i4')%nt
        pixels=((rr+begin)//q)*side+cc//q
        parts.append(sparse.coo_matrix((np.full(len(rr),1/q**2),(ring*nt+sector,pixels)),shape=(nr*nt,side**2)).tocsr())
    result=sum(parts[1:],parts[0]);return result.tocsr()

def describe(values,roads,op,policy):
    affinity=np.zeros_like(values,dtype='f8');finite=roads&np.isfinite(values)
    affinity[finite]=np.exp(-np.maximum(values[finite],0)/policy['decay_s'])
    kind=policy['descriptor']
    if kind=='cartesian-time':return np.where(finite,values,0).ravel().astype('f4')
    if kind=='cartesian-affinity':return affinity.ravel().astype('f4')
    nr,nt=policy['rings'],policy['sectors'];count=op@roads.ravel().astype(float)
    channels=[]
    for channel in policy['channels']:
        if channel=='affinity':
            a=np.divide(op@affinity.ravel(),count,out=np.zeros(nr*nt),where=count>0)
        else:a=count/np.asarray(op.sum(axis=1)).ravel()
        channels.append(a.reshape(nr,nt))
    p=np.stack(channels)
    if kind=='polar':return p.ravel().astype('f4')
    z=np.fft.rfft(p,axis=-1)/nt
    weights=np.ones((nr,z.shape[-1]))
    if policy['area_weights']:weights*=((2*np.arange(nr)+1)/nr**2)[:,None]
    if policy['hermitian_weights']:
        herm=np.full(z.shape[-1],2.);herm[0]=1
        if nt%2==0:herm[-1]=1
        weights*=herm[None,:]
    z*=np.sqrt(weights)
    if kind=='fourier-magnitude':return np.abs(z).ravel().astype('f4')
    return np.concatenate((z.real.ravel(),z.imag.ravel())).astype('f4')

def crop(a,index,policy):
    values,low,high,requested=a.query(index);side=int(policy['radius_m']/5)
    left=requested+(300-side)//2;end=left+side
    lo=np.maximum(low,left);hi=np.minimum(high,end)
    result=np.full((side,side),np.inf);observed=np.zeros((side,side),bool)
    if np.all(hi>lo):
        dst=(slice(lo[1]-left[1],hi[1]-left[1]),slice(lo[0]-left[0],hi[0]-left[0]))
        src=(slice(lo[1]-low[1],hi[1]-low[1]),slice(lo[0]-low[0],hi[0]-low[0]))
        result[dst]=values[src];observed[dst]=True
    x,y=left-a.lo;roads=a.mask[y:y+side,x:x+side]
    if roads.shape!=result.shape:raise ValueError('Feature crop exceeds declared archive geometry')
    return result,roads,observed,np.r_[low-requested,high-requested].astype('<i4')

def select(a,config):
    p=config['features'];origins=a.d['origins']
    if p['population']=='atlas':
        if config['dataset']!='london':raise ValueError('Atlas population is a London-only preset')
        with np.load(ROOT/p['origin_file']) as s:ids=s['archive_indices'].copy()
        expected=json.loads((ROOT/'config/inner-ulez-research.json').read_text())['paths']['cache']
        if a.folder.resolve()!=(ROOT/expected).resolve():
            # Stable index positions cannot be assumed after changing anchors/filters.
            with np.load(ROOT/p['origin_file']) as s:
                if len(ids) and (ids.max()>=len(origins) or not np.array_equal(origins['col'][ids],s['cols']) or not np.array_equal(origins['row'][ids],s['rows'])
                    or not np.allclose(origins['x'][ids],s['x'],rtol=0,atol=1e-8) or not np.allclose(origins['y'][ids],s['y'],rtol=0,atol=1e-8)):
                    raise ValueError('Atlas origin inventory does not match this rebuilt archive; use population=boundary')
        return ids
    ids=np.arange(len(origins),dtype='i8')
    if p['population']=='boundary':
        from ..study_service import read_boundary
        from .configuration import dataset
        import shapely
        boundary=read_boundary(ROOT/p['boundary'],dataset(config['dataset'])['crs'])
        ids=ids[shapely.covers(boundary,shapely.points(origins['x'],origins['y']))]
    if p['main_component_only']:
        arcs=a.d['arcs'];graph=sparse.coo_matrix((np.ones(len(arcs)),(arcs['u'],arcs['v'])),shape=(a.d['nn'],a.d['nn'])).tocsr()
        _,labels=connected_components(graph,directed=False)
        main=np.argmax(np.bincount(labels));pid=origins['physical'][ids];ids=ids[labels[a.d['u'][pid]]==main]
    return ids

def worker(job,rows,config,cache,output):
    folder=Path(output);policy=config['features'];started=time.perf_counter()
    indices=np.load(folder/'archive-indices.npy',mmap_mode='r');features=np.load(folder/'features.npy',mmap_mode='r+')
    op=sparse.load_npz(folder/'sector-operator.npz');side=int(policy['radius_m']/5)
    with threadpool_limits(limits=1), Archive(cache) as a:
        # Increase anchor reuse for contiguous feature batches; bound memory per worker.
        # Archive's own 32-field LRU remains the authoritative default for interactive use.
        pending=[int(row) for row in rows if not np.isfinite(features[row]).all()]
        border_rows=[];bounds=[]
        # Window support is pure integer metadata; avoid decoding every field twice.
        roots=np.arange(len(a.windows))
        for k,v in a.aliases.items():roots[k]=v['root']
        for row in pending:
            index=int(indices[row]);o=a.d['origins'][index]
            requested=np.array([int(o['x']//10),int(o['y']//10)])-150
            refs=a.d['refs'][index]
            low=np.maximum(requested,np.max(a.windows[refs],axis=0))
            high=np.minimum(requested+300,np.min(a.windows[refs]+300,axis=0))
            low=np.maximum(low,np.max(a.windows[roots[refs]],axis=0))
            high=np.minimum(high,np.min(a.windows[roots[refs]]+300,axis=0))
            left=requested+(300-side)//2
            if policy['border']=='exact' and (np.any(low>left) or np.any(high<left+side)):
                border_rows.append(row);bounds.append(np.r_[low-requested,high-requested])
        proc=None;log=(folder/f'border-worker-{job}.log').open('wb')
        if border_rows:
            proc=subprocess.Popen([str(build('polar_border_truth')),str(a.d['graph']),str(a.d['cells']),'300','10','time',str(side),'1'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
            proc.stdin.write(struct.pack('<I',len(border_rows)))
            proc.stdin.write(a.d['origins'][indices[border_rows]].tobytes())
            proc.stdin.write(np.asarray(bounds,dtype='<i4').tobytes());proc.stdin.close()
        wanted=set(border_rows)
        try:
            for offset,row in enumerate(pending):
                values,roads,observed,_=crop(a,int(indices[row]),policy)
                if row in wanted:
                    values[~observed]=np.frombuffer(read_exact(proc.stdout,int((~observed).sum())*8),'<f8')
                features[row]=describe(values,roads,op,policy)
                if (offset+1)%config['execution']['batch']==0:features.flush()
            features.flush()
            if proc:
                trailer=read_exact(proc.stdout,36)
                if proc.wait()!=0:raise RuntimeError('Border routing failed')
            atomic_json(folder/f'worker-{job}.json',dict(status='complete',rows=len(pending),border_reroutes=len(border_rows),seconds=time.perf_counter()-started))
        finally:
            if proc and proc.poll() is None:proc.kill();proc.wait()
            log.close()
    return len(pending)

def run(config,output,cache=None,indices=None):
    output=Path(output);cache=Path(cache or ROOT/config['cache']['path']);policy=config['features']
    sources=[cache/p for p in ('manifest.json','lookup.npz','fields.pack','codec.json','model.u16.zst')]
    if policy['population']=='atlas':sources.append(ROOT/policy['origin_file'])
    if policy['population']=='boundary':sources.append(ROOT/policy['boundary'])
    record=own(output,dict(features=policy,graph=config['graph'],indices=indices),sources)
    if (output/'dataset.json').exists():
        complete=json.loads((output/'dataset.json').read_text())
        if complete.get('status')=='complete':return complete
    started=time.perf_counter()
    with Archive(cache) as a:
        ids=select(a,config) if indices is None else np.asarray(indices,dtype='i8')
        if not len(ids):raise ValueError('Empty feature population')
        origins=a.d['origins'][ids];np.save(output/'archive-indices.npy',ids)
        np.savez_compressed(output/'origins.npz',archive_indices=ids,x=origins['x'],y=origins['y'],cols=origins['col'],rows=origins['row'])
        op=sector_operator(policy);sparse.save_npz(output/'sector-operator.npz',op)
        values,roads,_,_=crop(a,int(ids[0]),policy);dimensions=len(describe(values,roads,op,policy))
    path=output/'features.npy'
    if not path.exists():
        x=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(ids),dimensions));x[:]=np.nan;x.flush();del x
    else:
        x=np.load(path,mmap_mode='r');assert x.shape==(len(ids),dimensions);del x
    chunks=np.array_split(np.arange(len(ids)),min(config['execution']['feature_workers'],len(ids)))
    if len(chunks)==1:worker(0,chunks[0],config,str(cache),str(output))
    else:
        # Compile once before process launch rather than racing cl.exe across workers.
        if policy['border']=='exact':build('polar_border_truth')
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futures=[pool.submit(worker,i,rows,config,str(cache),str(output)) for i,rows in enumerate(chunks)]
            for future in as_completed(futures):print('Features committed:',future.result(),flush=True)
    x=np.load(path,mmap_mode='r');norm=0
    for begin in range(0,len(x),4096):
        batch=x[begin:begin+4096]
        if not np.isfinite(batch).all():raise ValueError('Incomplete feature rows')
        norm+=np.linalg.norm(batch,axis=1).sum()
    own(output,record['parameters'],sources)
    data=dict(format_version=1,status='complete',dataset_id=str(uuid.uuid4()),points=len(ids),dimensions=dimensions,dtype='float32',
        features_file='features.npy',origins_file='origins.npz',feature_bytes=path.stat().st_size,
        feature_policy=policy,normalization='raw; configurable during fit',outside_boundary_context_preserved=True,
        mean_raw_l2_norm=float(norm/len(ids)),seconds=time.perf_counter()-started)
    atomic_json(output/'dataset.json',data);return data

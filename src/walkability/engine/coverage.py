"""Coverage and direction from the shared timefield, or the exact C++ oracle."""
from pathlib import Path
import json
import math
import time
import subprocess
import numpy as np
from .timefields import Archive
from .configuration import own,atomic_json,stamp,dataset
from .native import build
from ..runtime import ROOT

RESULT=np.dtype([('covered','<u4'),('total','<u4'),('percent','<f8'),('east','<f8'),('north','<f8')])
ORIGIN=np.dtype([('physical','<u4'),('pad','<u4'),('fraction','<f8'),('x','<f8'),('y','<f8'),('col','<i4'),('row','<i4')])

def circle_total(x,y,radius,pixel=10):
    rows=np.arange(math.ceil((y-radius)/pixel-.5),math.floor((y+radius)/pixel-.5)+1)
    q=np.maximum(0,radius**2-((rows+.5)*pixel-y)**2)
    dx=np.sqrt(q)
    first=np.ceil((x-dx)/pixel-.5-1e-11).astype('i8')
    last=np.floor((x+dx)/pixel-.5+1e-11).astype('i8')
    return int(np.maximum(last-first+1,0).sum())

def cached_query(a,index,policy):
    values,low,high,requested=a.query(index);o=a.d['origins'][index]
    x,y=float(o['x']),float(o['y']);radius=policy['radius_m']
    cols=np.arange(low[0],high[0]);rows=np.arange(low[1],high[1])
    dx=(cols+.5)*10-x;dy=(rows+.5)*10-y
    circle=dx[None,:]**2+dy[:,None]**2<=radius*radius+1e-8
    reached=circle&np.isfinite(values)&(values<=policy['horizon_s'])
    covered=int(reached.sum());total=circle_total(x,y,radius)
    # Count omitted ROAD support inside the circle, separately from known unreachable cells.
    nx=(np.arange(requested[0],requested[0]+300)+.5)*10-x
    ny=(np.arange(requested[1],requested[1]+300)+.5)*10-y
    inside=nx[None,:]**2+ny[:,None]**2<=radius*radius+1e-8
    mx,my=requested-a.lo;nominal=a.mask[my:my+300,mx:mx+300]
    lx,ly=low-a.lo;retained=a.mask[ly:ly+values.shape[0],lx:lx+values.shape[1]]
    missing=int((inside&nominal).sum()-(circle&retained).sum())
    return (covered,total,100*covered/total,float(np.dot(reached.sum(axis=0),dx)/(covered*radius)) if covered else 0,
        float(np.dot(reached.sum(axis=1),dy)/(covered*radius)) if covered else 0),missing

_COVERAGE_WORKER=None

def initialize_coverage_worker(cache,output,policy):
    import atexit
    global _COVERAGE_WORKER
    archive=Archive(cache);folder=Path(output)
    _COVERAGE_WORKER=(archive,np.load(folder/'archive-indices.npy',mmap_mode='r'),
        np.load(folder/'coverage.npy',mmap_mode='r+'),np.load(folder/'missing-road-slots.npy',mmap_mode='r+'),policy,folder)
    atexit.register(archive.close)

def coverage_chunk(bounds,state=None):
    a,ids,results,missing,policy,folder=state or _COVERAGE_WORKER
    first,last=bounds;values=np.empty(last-first,dtype=RESULT);omitted=np.empty(last-first,dtype='<u4')
    for j,row in enumerate(range(first,last)):values[j],omitted[j]=cached_query(a,int(ids[row]),policy)
    results[first:last]=values;missing[first:last]=omitted
    results.flush();missing.flush()
    atomic_json(folder/'chunks'/f'{first}-{last}.json',dict(first=first,last=last,status='complete'))
    return last-first

def run_cached(config,output,indices=None,cache=None):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    output=Path(output);cache=Path(cache or ROOT/config['cache']['path']);policy=config['coverage']
    sources=[cache/x for x in ('manifest.json','preparation.json','lookup.npz','fields.pack','codec.json','model.u16.zst')]
    owner=own(output,dict(coverage=policy,cache=config['cache'],graph=config['graph'],indices=indices),sources)
    record=output/'manifest.json'
    if record.exists() and json.loads(record.read_text()).get('status')=='complete':return
    started=time.perf_counter()
    with Archive(cache) as a:
        ids=np.arange(len(a.d['origins']),dtype='i8') if indices is None else np.array(indices,dtype='i8')
        if not len(ids) or ids.ndim!=1 or (ids<0).any() or (ids>=len(a.d['origins'])).any():raise ValueError('Invalid cache origin selection')
        np.save(output/'archive-indices.npy',ids);np.save(output/'origins.npy',np.asarray(a.d['origins'][ids]))
        resumed=(output/'progress.json').exists() and (output/'coverage.npy').exists()
        results=np.lib.format.open_memmap(output/'coverage.npy',mode='r+' if resumed else 'w+',dtype=RESULT,shape=(len(ids),))
        missing=np.lib.format.open_memmap(output/'missing-road-slots.npy',mode='r+' if resumed else 'w+',dtype='<u4',shape=(len(ids),))
        if results.shape!=(len(ids),) or missing.shape!=(len(ids),):raise ValueError('Incompatible coverage checkpoint')
        batch=config['execution']['batch'];ranges=[(i,min(i+batch,len(ids))) for i in range(0,len(ids),batch)]
        pending=[b for b in ranges if not (output/'chunks'/f'{b[0]}-{b[1]}.json').exists()]
        workers=min(config['execution']['coverage_workers'],max(1,len(pending)))
        crs=a.info.get('crs',dataset(config['dataset'])['crs'])
        if workers==1:
            state=(a,ids,results,missing,policy,output)
            for bounds in pending:
                coverage_chunk(bounds,state)
                atomic_json(output/'progress.json',dict(done=len(ids)-sum(y-x for x,y in pending[pending.index(bounds)+1:]),total=len(ids),checkpoint='committed disjoint chunks'))
    if workers>1:
        done=len(ids)-sum(y-x for x,y in pending)
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize_coverage_worker,initargs=(str(cache),str(output),policy)) as pool:
            for future in as_completed([pool.submit(coverage_chunk,b) for b in pending]):
                done+=future.result();atomic_json(output/'progress.json',dict(done=done,total=len(ids),checkpoint='committed disjoint chunks'))
    if not np.isfinite(results['percent']).all():raise ValueError('Nonfinite coverage output')
    info=dict(status='complete',method='compressed-timefield-threshold-and-centroid',exact=False,
        origins='road10 archive origins; snapped coordinates, no connector time',pixel_m=10,
        coverage=policy,source_owner=owner,quantizer='unchanged signed254/rANS format 2',
        approximation='Quantized seconds; omitted anchor/alias window strips are excluded from the numerator and reported separately.',
        threshold_warning='Quantization can move pixels across the horizon; no claim of exact 15-minute coverage.',
        missing_road_slots=int(missing.astype('u8').sum()),count=len(ids),crs=crs,workers=workers,
        elapsed_s=time.perf_counter()-started)
    atomic_json(record,info);return info

def run_exact(config,output,graph,cells,mask,indices=None):
    output=Path(output);p=config['coverage'];binary=build('directional_coverage')
    sources=[graph,cells,mask];own(output,dict(policy=p,graph=config['graph'],indices=indices),sources)
    record=output/'manifest.json'
    if record.exists() and json.loads(record.read_text()).get('status')=='complete':return
    origins=output/'origins.bin'
    if p['origins']=='snap':
        subprocess.run([str(binary),'snap',str(graph),str(mask),str(origins),str(p['snap_m'])],check=True)
    else:
        temporary=output/'cells.bin'
        subprocess.run([str(binary),'prepare',str(graph),str(mask),str(temporary),str(origins)],check=True)
        cells=temporary
    source=np.memmap(origins,dtype=ORIGIN,mode='r')
    if indices is not None:
        selected=np.asarray(source[np.asarray(indices,dtype='i8')]).copy();del source
        selected.tofile(origins)
    started=time.perf_counter();target=output/'results.bin'
    subprocess.run([str(binary),'compute',str(graph),str(cells),str(origins),str(target),str(config['execution']['threads']),
        '0',str(p['horizon_s']),str(p['radius_m'])],check=True)
    origins_data=np.fromfile(origins,dtype=ORIGIN);results=np.fromfile(target,dtype=RESULT)
    if len(origins_data)!=len(results) or not np.isfinite(results['percent']).all():raise ValueError('Invalid exact coverage output')
    np.save(output/'origins.npy',origins_data);np.save(output/'coverage.npy',results)
    info=dict(status='complete',method='exact-directed-road-interval-occupancy',exact=True,coverage=p,pixel_m=10,
        count=len(results),crs=dataset(config['dataset'])['crs'],elapsed_s=time.perf_counter()-started,
        origin_policy='Nearest polyline at each selected origin, zero access time',missing_road_slots=0)
    atomic_json(record,info);return info

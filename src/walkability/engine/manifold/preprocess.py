"""Checkpointed exact L2 covariance PCA and shared exact nearest neighbors."""
from pathlib import Path
import time
import numpy as np
from . import common
from .common import atomic_json, atomic_npz, atomic_npy, array_backend, durable_flush, event, host, mapped_array, read_or, release, safe_point, sync
from .core import normalize_l2, tile_knn

def input_block(raw,xp,config):
    if config['normalization']=='row-l2':return normalize_l2(raw,xp)
    block=xp.asarray(raw,dtype=xp.float64)
    if not bool(host(xp.isfinite(block).all(),xp)):raise ValueError('Nonfinite feature row')
    return block


def pca(data, out, config):
    out=Path(out); xp=array_backend(config['backend']); started=time.perf_counter()
    if read_or(out/'pca.json',{}).get('status')=='complete': return
    raw=np.load(Path(data)/'features.npy',mmap_mode='r'); n,d=raw.shape; k=config['pca_dimensions']
    if not 1 <= k <= d: raise ValueError('Invalid PCA dimensions.')
    if n<2:raise ValueError('PCA needs at least two rows')
    model_path=out/'pca-model.npz';batch_size=config['pca_batch'];previous=0.
    if n<d and k<=n:
        # Exact thin SVD for small populations avoids a 1776-square eigensolve.
        # Full-population builds retain the proven streamed float64 covariance path.
        if not model_path.exists():
            block=input_block(raw,xp,config);mean=block.mean(axis=0);block-=mean
            _,singular,components=xp.linalg.svd(block,full_matrices=False)
            values=xp.zeros(d,dtype=xp.float64);values[:len(singular)]=singular**2/(n-1)
            components=components[:k];pivot=xp.argmax(xp.abs(components),axis=1)
            components*=xp.where(components[xp.arange(k),pivot]>=0,1,-1)[:,None]
            trace=float(host(values.sum(),xp))
            atomic_npz(model_path,mean=host(mean,xp),components=host(components,xp),eigenvalues=host(values,xp),total_variance=trace)
            del block,components,mean,values,singular
    if not model_path.exists():
        state_path=out/'pca-covariance-state.npz'
        if state_path.exists():
            with np.load(state_path) as state:
                end=int(state['next_row']); total=xp.asarray(state['total']); cross=xp.asarray(state['cross']); previous=float(state['seconds'])
        else:
            end=0; total=xp.zeros(d,dtype=xp.float64); cross=xp.zeros((d,d),dtype=xp.float64); previous=0.0
        batch_size=config['pca_batch']; last_commit=end
        for begin in range(end,n,batch_size):
            block=input_block(raw[begin:begin+batch_size],xp,config)
            total+=block.sum(axis=0); cross+=block.T@block
            end=begin+len(block); del block
            if end-last_commit>=config['checkpoint_rows'] or common.STOP or end==n:
                sync(xp)
                atomic_npz(state_path,next_row=end,total=host(total,xp),cross=host(cross,xp),seconds=previous+time.perf_counter()-started)
                event(out,'pca-covariance',done=end,total=n,seconds=previous+time.perf_counter()-started)
                last_commit=end; safe_point()
        if not model_path.exists():
            mean=total/n; covariance=(cross-n*xp.outer(mean,mean))/(n-1)
            values,vectors=xp.linalg.eigh(covariance)
            values=values[::-1]; vectors=vectors[:,::-1]
            trace=float(host(xp.trace(covariance),xp))
            if float(host(values[-1],xp)) < -1e-9*trace: raise RuntimeError('Invalid covariance eigenvalues.')
            values=xp.maximum(values,0); components=vectors[:,:k].T
            pivot=xp.argmax(xp.abs(components),axis=1)
            components*=xp.where(components[xp.arange(k),pivot]>=0,1,-1)[:,None]
            atomic_npz(model_path,mean=host(mean,xp),components=host(components,xp),eigenvalues=host(values,xp),total_variance=trace)
            del covariance,vectors,values,components,mean
        del cross,total
    release(xp)
    with np.load(model_path) as model:
        mean=xp.asarray(model['mean']); components=xp.asarray(model['components']); values=model['eigenvalues']; trace=float(model['total_variance'])
    scores=mapped_array(out/f'pca{k}.npy',(n,k))
    progress=read_or(out/'pca-projection-state.json',dict(next_row=0))
    last_commit=progress['next_row']
    for begin in range(last_commit,n,batch_size):
        block=input_block(raw[begin:begin+batch_size],xp,config)
        projected=(block-mean)@components.T
        if config['whiten']:projected/=xp.sqrt(xp.maximum(xp.asarray(values[:k]),1e-30))
        scores[begin:begin+len(block)]=host(projected,xp).astype('f4')
        end=begin+len(block); del block,projected
        if end-last_commit>=config['checkpoint_rows'] or common.STOP or end==n:
            durable_flush(scores); atomic_json(out/'pca-projection-state.json',dict(next_row=end))
            event(out,'pca-projection',done=end,total=n); last_commit=end; safe_point()
    cumulative=np.clip(np.cumsum(values)/trace,0,1); cumulative[-1]=1
    if k==3:durable_flush(scores)
    else:atomic_npy(out/'pca3.npy',np.asarray(scores[:,:3]))
    variance=[dict(dimensions=j,retained_variance=float(cumulative[j-1]),lost_variance=float(1-cumulative[j-1]))
              for j in [3,32,64,128,256,384,512,768,1024,1536,d] if j<=d]
    atomic_json(out/'pca.json',dict(status='complete',points=n,input_dimensions=d,output_dimensions=k,
        retained_variance=float(cumulative[k-1]),variance=variance,seconds=previous+time.perf_counter()-started,
        backend=config['backend'],method=('Centered exact thin SVD in float64; padded zero eigenvalues.' if n<d and k<=n else 'All-origin centered exact covariance in float64; full eigenvalue spectrum.'),
        normalization=config['normalization'],whiten=config['whiten'],
        precision='float64 covariance/model;float32 projected coordinates.'))


def nearest_engine(z, config, xp):
    """Return an explicit exact/approximate policy; never silently change it."""
    mode=config['knn_backend']
    if mode=='faiss-hnsw':
        import faiss
        # Single-threaded seeded construction is reproducible; queries can parallelize.
        faiss.omp_set_num_threads(config['hnsw_build_threads'])
        index=faiss.IndexHNSWFlat(z.shape[1],config['hnsw_m'])
        index.hnsw.efConstruction=config['hnsw_construction']
        index.hnsw.rng=faiss.RandomGenerator(config['seed'])
        for first in range(0,len(z),65536):index.add(np.ascontiguousarray(z[first:first+65536],dtype='f4'))
        faiss.omp_set_num_threads(config['threads'])
        def search(q,ids,k):
            index.hnsw.efSearch=max(k+1,config['hnsw_search'])
            distances,indices=index.search(np.ascontiguousarray(q,dtype='f4'),k+1)
            good=(indices!=np.asarray(ids)[:,None]) & (indices>=0)
            order=np.argsort(~good,axis=1,kind='stable')[:,:k]
            ii=np.take_along_axis(indices,order,axis=1).astype('i4')
            dd=np.maximum(np.take_along_axis(distances,order,axis=1),0)
            sort=np.argsort(dd,axis=1,kind='stable')
            return np.take_along_axis(dd,sort,axis=1),np.take_along_axis(ii,sort,axis=1)
        return search,'faiss-cpu-hnsw-float32-approximate'
    if config['backend']=='cpu' or mode in ('faiss-cpu','numpy'):
        if mode in ('auto','faiss-cpu'):
            try:
                import faiss
            except ImportError:
                if mode=='faiss-cpu':raise RuntimeError('Install the CPU extra for FAISS exact SIMD search')
            else:
                faiss.omp_set_num_threads(config['threads'])
                index=faiss.IndexFlatL2(z.shape[1])
                for first in range(0,len(z),65536):index.add(np.ascontiguousarray(z[first:first+65536],dtype='f4'))
                def search(q,ids,k):
                    distances,indices=index.search(np.ascontiguousarray(q,dtype='f4'),k+1)
                    good=indices!=np.asarray(ids)[:,None]
                    order=np.argsort(~good,axis=1,kind='stable')[:,:k]
                    ii=np.take_along_axis(indices,order,axis=1).astype('i4')
                    dd=np.maximum(np.take_along_axis(distances,order,axis=1),0)
                    sort=np.argsort(dd,axis=1,kind='stable')
                    return np.take_along_axis(dd,sort,axis=1),np.take_along_axis(ii,sort,axis=1)
                return search,'faiss-cpu-flat-float32-exact'
        elif mode not in ('numpy','cupy'):raise ValueError('CPU kNN requires auto, numpy or faiss-cpu')
        return lambda q,ids,k:tile_knn(z,q,ids,k,np,config['reference_batch']), 'numpy-tiled-exact'
    if mode=='cuvs':
        from cuvs.neighbors import brute_force
        database=xp.asarray(z,dtype=xp.float32,order='C')
        index=brute_force.build(database,metric='sqeuclidean')
        def search(q,ids,k):
            # Retain database for the lifetime of the native index.
            _=database
            distances,indices=brute_force.search(index,xp.asarray(q,dtype=xp.float32,order='C'),k+1)
            dd=host(xp.asarray(distances),xp);ii=host(xp.asarray(indices),xp)
            good=ii!=np.asarray(ids)[:,None]
            take=np.argsort(~good,axis=1,kind='stable')[:,:k]
            dd=np.maximum(np.take_along_axis(dd,take,axis=1),0)
            ii=np.take_along_axis(ii,take,axis=1).astype('i4')
            sort=np.argsort(dd,axis=1,kind='stable')
            return np.take_along_axis(dd,sort,axis=1),np.take_along_axis(ii,sort,axis=1)
        return search,'cuvs-brute-force-float32-exact'
    if mode in ['auto','faiss-gpu']:
        try:
            import faiss
        except ImportError:
            faiss=None
        if faiss is not None and hasattr(faiss,'StandardGpuResources'):
            resource=faiss.StandardGpuResources(); resource.setTempMemory(config['faiss_scratch_mib']*1024**2)
            options=faiss.GpuIndexFlatConfig();options.device=0;options.useFloat16=False
            index=faiss.GpuIndexFlatL2(resource,z.shape[1],options)
            for begin in range(0,len(z),65536):index.add(np.ascontiguousarray(z[begin:begin+65536],dtype='f4'))
            def search(q,ids,k):
                distances,indices=index.search(np.ascontiguousarray(q,dtype='f4'),k+1)
                good=indices!=np.asarray(ids)[:,None]
                order=np.argsort(~good,axis=1,kind='stable')[:,:k]
                ii=np.take_along_axis(indices,order,axis=1).astype('i4')
                dd=np.maximum(np.take_along_axis(distances,order,axis=1),0)
                sort=np.argsort(dd,axis=1,kind='stable')
                return np.take_along_axis(dd,sort,axis=1),np.take_along_axis(ii,sort,axis=1)
            return search,'faiss-gpu-flat-float32-exact'
        if mode=='faiss-gpu':raise RuntimeError('Faiss GPU unavailable; bootstrap the supported conda GPU environment.')
    if mode not in ['auto','cupy']:raise ValueError(mode)
    database=xp.asarray(z,dtype=xp.float32)
    return lambda q,ids,k:tile_knn(database,q,ids,k,xp,config['reference_batch']), 'cupy-tiled-exact'


def neighbors(data, out, config):
    out=Path(out); xp=array_backend(config['backend']); started=time.perf_counter()
    if read_or(out/'neighbors.json',{}).get('status')=='complete':return
    z=np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r')
    n=len(z); k=min(n-1,max(int(3*config['perplexity']+1),config['phate_neighbors_max'],config['neighbors']+50))
    dist=mapped_array(out/'neighbor-d2.npy',(n,k)); idx=mapped_array(out/'neighbor-indices.npy',(n,k),'i4')
    search,backend=nearest_engine(z,config,xp)
    old=read_or(out/'neighbor-state.json',dict(next_row=0,backend=backend))
    if old['backend']!=backend:raise RuntimeError('Nearest-neighbor backend changed during resume. Keep the original backend or use a new run.')
    batch=config['query_batch']
    for begin in range(old['next_row'],n,batch):
        end=min(n,begin+batch); rows=np.arange(begin,end)
        dd,ii=search(z[begin:end],rows,k)
        assert np.isfinite(dd).all() and np.all(dd>=0) and np.all((ii>=0)&(ii<n))
        assert not np.any(ii==rows[:,None])
        dist[begin:end]=dd;idx[begin:end]=ii
        durable_flush(dist);durable_flush(idx)
        atomic_json(out/'neighbor-state.json',dict(next_row=end,backend=backend))
        if end%max(batch,config['checkpoint_rows'])<batch or end==n or common.STOP:
            event(out,'neighbors',done=end,total=n,backend=backend,seconds=time.perf_counter()-started)
        safe_point()
    # Independent double-precision, direct-difference verification avoids GEMM cancellation.
    queries=np.random.default_rng(config['seed']+1).choice(n,min(32,n),replace=False)
    distance_error=0.0; boundary_violations=0;recalls=[]
    for i in queries:
        exact=np.empty(n,'f8'); query=np.asarray(z[i],dtype='f8')
        for start in range(0,n,4096):
            delta=np.asarray(z[start:start+4096],dtype='f8')-query
            exact[start:start+len(delta)]=np.einsum('ij,ij->i',delta,delta)
        exact[i]=np.inf; selected=np.asarray(idx[i])
        distance_error=max(distance_error,float(np.max(np.abs(exact[selected]-dist[i]))))
        cutoff=np.partition(exact,k-1)[k-1]
        boundary_violations+=int(np.any(exact[selected]>cutoff+config['distance_tolerance']))
        recalls.append(float(np.mean(exact[selected]<=cutoff+config['distance_tolerance'])))
    approximate=config['knn_backend']=='faiss-hnsw'
    if (not approximate and boundary_violations) or distance_error>config['distance_tolerance']:
        raise RuntimeError(f'Neighbor verification failed;distance error {distance_error},ranking violations {boundary_violations}.')
    if approximate and min(recalls)<config['hnsw_min_recall']:
        raise RuntimeError('HNSW audit recall below configured minimum; increase hnsw_search/construction or use exact neighbors in a new output directory')
    atomic_json(out/'neighbors.json',dict(status='complete',points=n,neighbors=k,backend=backend,seconds=time.perf_counter()-started,
        distances='Squared Euclidean float32; self excluded; distinct duplicates retained.',audit_queries=len(queries),
        max_distance_error=distance_error,ranking_boundary_violations=boundary_violations,
        exact=not approximate,audit_min_recall=float(min(recalls)),audit_mean_recall=float(np.mean(recalls)),
        graph_policy='One shared PCA-space neighbor cache; approximation is explicit and audited, never an automatic fallback.'))

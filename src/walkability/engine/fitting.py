"""One configurable fit path; original exact PCA and optimized GPU solvers retained."""
from pathlib import Path
import json
import time
import numpy as np
from .configuration import own,atomic_json
from .manifold.options import DEFAULTS,stage

def link_or_copy(source,target):
    import os,shutil
    try:os.link(source,target)
    except OSError:
        if shutil.disk_usage(Path(target).parent).free<Path(source).stat().st_size:
            raise RuntimeError('Insufficient disk space to carry completed PCA into CPU fallback')
        pending=Path(str(target)+'.pending');shutil.copyfile(source,pending);pending.replace(target)

def choose_backend(policy,source):
    n,d=np.load(Path(source)/'features.npy',mmap_mode='r').shape
    if policy['backend']=='cpu':return dict(backend='cpu',reason='explicit pure CPU profile',points=n)
    if policy['backend']=='auto' and n<=policy['cpu_below_points']:
        return dict(backend='cpu',reason='small population avoids GPU startup',points=n)
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError('No CUDA device')
        free,total=cp.cuda.runtime.memGetInfo()
        dims=policy['options'].get('pca_dimensions',policy['pca_dimensions'])
        need=policy['gpu_scratch_bytes']+(n*dims*4 if set(policy['methods'])-{'pca'} else 4*d*d*8)
        if need>free*policy['gpu_memory_fraction']:raise RuntimeError(f'Estimated {need} GPU bytes exceed configured fraction of {free} free bytes')
        return dict(backend='gpu',reason='CUDA available within configured memory budget',free_bytes=free,estimated_bytes=need,points=n)
    except Exception as exc:
        if not policy['cpu_fallback']:raise RuntimeError('GPU unavailable and CPU fallback disabled: '+str(exc)) from exc
        return dict(backend='cpu',reason='GPU availability/memory fallback: '+str(exc),points=n)

def cpu_neighbors(policy):
    """Retain exactness when switching an explicitly GPU-specific search library."""
    conversions={'faiss-gpu':'faiss-cpu','cuvs':'auto','cupy':'numpy'}
    policy['knn_backend']=conversions.get(policy['knn_backend'],policy['knn_backend'])

def run(config,source,output):
    """Keep user policy separate from actual execution and switch only on GPU resource failure."""
    from copy import deepcopy
    import os,tempfile,gc
    from ..runtime import ROOT
    source=Path(source);output=Path(output)
    own(output/'request-contract',config['fit'],[source/n for n in ('dataset.json','features.npy','origins.npz')])
    complete=output/'manifest.json'
    if complete.exists() and json.loads(complete.read_text()).get('status')=='complete':return
    runtime=ROOT/'.cache/numerical-runtime';runtime.mkdir(parents=True,exist_ok=True)
    tempfile.tempdir=str(runtime);os.environ.setdefault('CUPY_CACHE_DIR',str(ROOT/'.cache/cupy'))
    os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.cache/numba'))
    decision_file=output/'backend.json'
    decision=json.loads(decision_file.read_text()) if decision_file.exists() else choose_backend(config['fit'],source)
    atomic_json(decision_file,decision)
    selected=deepcopy(config);selected['fit']['backend']=decision['backend']
    if decision['backend']=='cpu':cpu_neighbors(selected['fit'])
    try:return execute(selected,source,output)
    except Exception as exc:
        if decision['backend']!='gpu' or not config['fit']['cpu_fallback']:raise
        import cupy as cp
        runtime_allocation=isinstance(exc,cp.cuda.runtime.CUDARuntimeError) and getattr(exc,'status',None)==2
        native_allocation=isinstance(exc,RuntimeError) and 'cudamalloc' in str(exc).lower() and ('out of memory' in str(exc).lower() or 'error 2' in str(exc).lower())
        if not (isinstance(exc,cp.cuda.memory.OutOfMemoryError) or runtime_allocation or native_allocation):raise
        reason=str(exc);exc.__traceback__=None;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        cpu=output/'cpu-fallback';cpu.mkdir(exist_ok=True)
        if (output/'pca.json').exists() and json.loads((output/'pca.json').read_text()).get('status')=='complete':
            # Committed PCA is immutable. Link it rather than duplicate multi-GB scores.
            for name in ('pca-model.npz','pca.json',f"pca{selected['fit']['pca_dimensions']}.npy",'pca3.npy'):
                if (output/name).exists() and not (cpu/name).exists():link_or_copy(output/name,cpu/name)
            atomic_json(cpu/'imported-pca.json',dict(source=str(output),original_backend='gpu',reason='reuse completed immutable PCA'))
        selected['fit']['backend']='cpu';cpu_neighbors(selected['fit']);execute(selected,source,cpu)
        info=json.loads((cpu/'manifest.json').read_text());info.update(cpu_fallback=str(cpu),fallback_reason=reason)
        atomic_json(complete,info);atomic_json(decision_file,dict(backend='cpu',reason='GPU allocation failure',execution_directory=str(cpu)))
        return info

def execute(config,source,output):
    source=Path(source);output=Path(output);p=config['fit'];methods=p['methods']
    own(output/'input-contract',p,[source/'dataset.json',source/'features.npy',source/'origins.npz'])
    if (output/'manifest.json').exists() and json.loads((output/'manifest.json').read_text()).get('status')=='complete':return
    cfg=DEFAULTS.copy();cfg.update({k:v for k,v in p.items() if k in DEFAULTS});cfg['threads']=config['execution']['threads']
    if set(p['options'])-set(DEFAULTS):raise ValueError('Unknown fit options: '+str(set(p['options'])-set(DEFAULTS)))
    cfg.update(p['options'])
    if p['backend']=='gpu':
        import os,tempfile
        from ..runtime import ROOT
        runtime=ROOT/'.cache/gpu-runtime';runtime.mkdir(parents=True,exist_ok=True)
        tempfile.tempdir=str(runtime)
        os.environ.setdefault('CUPY_CACHE_DIR',str(ROOT/'.cache/cupy'))
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError('GPU fit requires a CUDA device')
    started=time.perf_counter();stage('pca',source,output,cfg)
    native_methods={'tsne','phate','pacmap','diffusion','kmeans'}
    if set(methods)&native_methods:stage('neighbors',source,output,cfg)
    for method in methods:
        if method in native_methods:stage(method,source,output,cfg)
        elif method=='localmap':
            local=output/'localmap';local.mkdir(exist_ok=True)
            dimensions=cfg['localmap_pca_dimensions']
            z=np.load(output/f"pca{cfg['pca_dimensions']}.npy",mmap_mode='r')
            if dimensions>z.shape[1]:raise ValueError('LocalMAP dimensions exceed available PCA components')
            local_cfg={**cfg,'pca_dimensions':dimensions}
            own(local/'input-contract',local_cfg,[source/'dataset.json',output/'pca-model.npz'])
            path=local/f'pca{dimensions}.npy'
            if not path.exists():
                target=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(z),dimensions))
                for start in range(0,len(z),4096):target[start:start+4096]=z[start:start+4096,:dimensions]
                target.flush();del target
            from .manifold.localmap import fit
            from .manifold.common import array_backend
            if p['backend']=='cpu':
                import numba
                numba.set_num_threads(min(cfg['threads'],numba.config.NUMBA_NUM_THREADS))
            fit(local,local,local_cfg,array_backend(p['backend']))
            np.save(output/'localmap3.npy',np.load(local/'localmap3.npy'))
        elif method in ('isomap','lle','umap','mds'):
            z=np.load(output/f"pca{cfg['pca_dimensions']}.npy",mmap_mode='r')
            if method=='umap':
                from umap import UMAP
                model=UMAP(n_components=3,n_neighbors=p['neighbors'],random_state=p['seed'])
            elif method=='isomap':
                from sklearn.manifold import Isomap
                model=Isomap(n_components=3,n_neighbors=p['neighbors'],n_jobs=cfg['threads'])
            elif method=='lle':
                from sklearn.manifold import LocallyLinearEmbedding
                model=LocallyLinearEmbedding(n_components=3,n_neighbors=p['neighbors'],random_state=p['seed'],n_jobs=cfg['threads'])
            else:
                from sklearn.manifold import MDS
                model=MDS(n_components=3,random_state=p['seed'],n_jobs=cfg['threads'])
            np.save(output/(method+'3.npy'),model.fit_transform(z))
    info=dict(status='complete',fit=p,seconds=time.perf_counter()-started,source_dataset=str(source))
    atomic_json(output/'manifest.json',info);return info

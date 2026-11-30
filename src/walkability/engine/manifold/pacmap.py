"""Bounded pair generation and GPU PaCMAP3 with official loss and Adam."""
from pathlib import Path
import json
import time
import numpy as np
from . import common
from .common import atomic_json,atomic_npz,atomic_npy,array_backend,durable_flush,event,host,mapped_array,read_or,release,safe_point
from .core import pacmap_gradient,pacmap_weights,adam_step


def prepare_pairs(out, config, xp):
    out=Path(out)
    if read_or(out/'pairs.json',{}).get('status')=='complete':return
    z=np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r');n=len(z);k=min(config['neighbors'],n-2)
    if n<7 or n<=k+1:raise ValueError('PaCMAP pair generation needs non-neighbor candidates.')
    mn=max(1,int(k*config['mid_neighbor_ratio']));fp=max(1,int(k*config['far_pair_ratio']))
    arrays=[mapped_array(out/name,(n*count,2),'i4') for name,count in
            [('pairs-neighbors.npy',k),('pairs-mid.npy',mn),('pairs-far.npy',fp)]]
    idx=np.load(out/'neighbor-indices.npy',mmap_mode='r');d2=np.load(out/'neighbor-d2.npy',mmap_mode='r')
    state=read_or(out/'pair-state.json',dict(next_row=0))
    rng=np.random.default_rng(config['seed'])
    if 'rng' in state:rng.bit_generator.state=state['rng']
    sig=np.maximum(np.mean(np.sqrt(d2[:,3:6]),axis=1),1e-10)
    gpu_z=xp.asarray(z,dtype=xp.float32)
    last_commit=state['next_row']
    for start in range(last_commit,n,config['pair_batch']):
        end=min(n,start+config['pair_batch']);b=end-start;rows=np.arange(start,end,dtype='i4')
        candidates=np.asarray(idx[start:end,:min(k+50,idx.shape[1])])
        scaled=d2[start:end,:candidates.shape[1]]/(sig[start:end,None]*sig[candidates])
        chosen=np.argsort(scaled,axis=1,kind='stable')[:,:k]
        near=np.take_along_axis(candidates,chosen,axis=1)
        arrays[0][start*k:end*k]=np.column_stack([np.repeat(rows,k),near.ravel()])
        sample=rng.integers(0,n,size=(b,mn,6),dtype='i4')
        while True:
            bad=sample==rows[:,None,None]
            for j in range(1,6):bad[:,:,j]|=np.any(sample[:,:,:j]==sample[:,:,j,None],axis=-1)
            if not bad.any():break
            sample[bad]=rng.integers(0,n,size=int(bad.sum()),dtype='i4')
        ss=xp.asarray(sample);rr=xp.asarray(rows)
        delta=gpu_z[ss]-gpu_z[rr[:,None,None]]
        distance=xp.sum(delta*delta,axis=-1)
        pick=xp.argsort(distance,axis=-1)[:,:,1]
        middle=host(xp.take_along_axis(ss,pick[:,:,None],axis=-1)[:,:,0],xp)
        arrays[1][start*mn:end*mn]=np.column_stack([np.repeat(rows,mn),middle.ravel()])
        far=rng.integers(0,n,size=(b,fp),dtype='i4')
        while True:
            bad=(far==rows[:,None]) | np.any(far[:,:,None]==near[:,None,:],axis=-1)
            if not bad.any():break
            far[bad]=rng.integers(0,n,size=int(bad.sum()),dtype='i4')
        arrays[2][start*fp:end*fp]=np.column_stack([np.repeat(rows,fp),far.ravel()])
        del delta,distance,ss,rr,pick
        if end-last_commit>=config['checkpoint_rows'] or common.STOP or end==n:
            for a in arrays:durable_flush(a)
            atomic_json(out/'pair-state.json',dict(next_row=end,rng=rng.bit_generator.state))
            event(out,'pacmap-pairs',done=end,total=n);last_commit=end;safe_point()
    atomic_json(out/'pairs.json',dict(status='complete',points=n,neighbors=k,mid_per_point=mn,far_per_point=fp,
        selection='Scaled NN among first k+50;MN is second closest of6 distinct nonself random candidates;FP excludes self and selected NN.',
        difference='Official sampling distribution and objective;seeded NumPy random sequence differs from legacy numba sampler. Exact shared neighbors replace legacy approximate HNSW.'))
    del gpu_z;release(xp)


def pacmap(data, out, config):
    out=Path(out);xp=array_backend(config['backend'])
    if read_or(out/'pacmap.json',{}).get('status')=='complete':return
    started=time.perf_counter();prepare_pairs(out,config,xp)
    z=np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r')
    pairs=[xp.asarray(np.load(out/name,mmap_mode='r+' if xp is np else 'r')) for name in ['pairs-neighbors.npy','pairs-mid.npy','pairs-far.npy']]
    checkpoint=out/'pacmap-optimizer.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            y=xp.asarray(saved['y']);m=xp.asarray(saved['m']);v=xp.asarray(saved['v']);begin=int(saved['iteration'])
    else:
        y=xp.asarray(np.asarray(z[:,:3],dtype='f4')*.01);m=xp.zeros_like(y);v=xp.zeros_like(y);begin=0
    phases=tuple(config['pacmap_iterations']);iterations=sum(phases)
    for iteration in range(begin,iterations):
        weights=pacmap_weights(iteration,phases)
        grad,loss=pacmap_gradient(y,pairs,weights,xp,config['gradient_pair_batch'])
        adam_step(y,grad,m,v,iteration,xp,learning_rate=config['learning_rate'])
        if bool(host(xp.any(~xp.isfinite(y)),xp)):raise RuntimeError('Nonfinite PaCMAP optimization.')
        if (iteration+1)%config['optimizer_checkpoint_iterations']==0 or common.STOP or iteration+1==iterations:
            atomic_npz(checkpoint,y=host(y,xp),m=host(m,xp),v=host(v,xp),iteration=iteration+1)
            event(out,'pacmap-optimizer',done=iteration+1,total=iterations,loss=float(host(loss,xp)))
            safe_point()
    atomic_npy(out/'pacmap3.npy',host(y,xp).astype('f4'))
    atomic_json(out/'pacmap.json',dict(status='complete',points=len(z),seconds=time.perf_counter()-started,
        backend=config['backend'],iterations=iterations,loss=float(host(loss,xp)) if begin<iterations else None,
        objective='Official PaCMAP NN/MN/FP loss and phase weights;full-batch gradient;Adam beta1=.9 beta2=.999 eps1e-7 lr1.',
        initialization='0.01 x first3 fitted PCA coordinates;explicit fixed initialization.',
        reproducibility='GPU atomic sums and custom seeded pair sampling need not reproduce legacy CPU coordinates bit-for-bit.',
        checkpoint='Durable pair-row checkpoints plus Y/Adam states every configured optimizer checkpoint.'))


def kmeans(data, out, config):
    out=Path(out);xp=array_backend(config['backend'])
    if read_or(out/'kmeans.json',{}).get('status')=='complete':return
    started=time.perf_counter();z=np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r');x=xp.asarray(z)
    n,d=x.shape;k=config['clusters'];rng=np.random.default_rng(config['seed'])
    checkpoint=out/'kmeans-state.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as state:
            centers=xp.asarray(state['centers']);begin=int(state['iteration'])
            rng.bit_generator.state=json.loads(str(state['rng']))
    else:
        centers=xp.empty((k,d),dtype=xp.float32);first=int(rng.integers(n));centers[0]=x[first]
        nearest=xp.full(n,xp.inf,dtype=xp.float32)
        for j in range(1,k):
            for start in range(0,n,config['kmeans_batch']):
                block=x[start:start+config['kmeans_batch']]
                nearest[start:start+len(block)]=xp.minimum(nearest[start:start+len(block)],xp.sum((block-centers[j-1])**2,axis=1))
            p=host(nearest,xp).astype('f8');total=p.sum()
            selected=int(rng.choice(n,p=p/total)) if total>0 else int(rng.integers(n))
            centers[j]=x[selected]
        begin=0
    labels=xp.empty(n,dtype=xp.int32);ks=xp.arange(k)
    for iteration in range(begin,config['kmeans_iterations']):
        sums=xp.zeros((k,d),dtype=xp.float64);counts=xp.zeros(k,dtype=xp.int64);inertia=0.0
        for start in range(0,n,config['kmeans_batch']):
            block=x[start:start+config['kmeans_batch']]
            dd=xp.maximum(xp.sum(block*block,axis=1)[:,None]+xp.sum(centers*centers,axis=1)[None,:]-2*block@centers.T,0)
            lab=xp.argmin(dd,axis=1).astype(xp.int32);labels[start:start+len(block)]=lab
            onehot=(lab[:,None]==ks[None,:]).astype(xp.float32)
            sums+=(onehot.T@block).astype(xp.float64);counts+=xp.bincount(lab,minlength=k)
            inertia+=float(host(xp.sum(dd[xp.arange(len(block)),lab],dtype=xp.float64),xp))
        new=(sums/xp.maximum(counts,1)[:,None]).astype(xp.float32)
        empty=host(xp.flatnonzero(counts==0),xp)
        for j in empty:new[j]=x[int(rng.integers(n))]
        shift=float(host(xp.linalg.norm(new-centers),xp));centers=new
        atomic_npz(checkpoint,centers=host(centers,xp),iteration=iteration+1,rng=json.dumps(rng.bit_generator.state))
        event(out,'kmeans',done=iteration+1,total=config['kmeans_iterations'],inertia=inertia,center_shift=shift)
        safe_point()
        if shift<1e-5:break
    # Reassign against final centers, rather than labels from the previous Lloyd step.
    inertia=0.0
    for start in range(0,n,config['kmeans_batch']):
        block=x[start:start+config['kmeans_batch']]
        dd=xp.maximum(xp.sum(block*block,axis=1)[:,None]+xp.sum(centers*centers,axis=1)[None,:]-2*block@centers.T,0)
        lab=xp.argmin(dd,axis=1).astype(xp.int32);labels[start:start+len(block)]=lab
        inertia+=float(host(xp.sum(dd[xp.arange(len(block)),lab],dtype=xp.float64),xp))
    atomic_npy(out/'labels16.npy',host(labels,xp));atomic_npy(out/'kmeans-centers.npy',host(centers,xp))
    atomic_json(out/'kmeans.json',dict(status='complete',points=n,clusters=k,seconds=time.perf_counter()-started,inertia=inertia,
        backend=config['backend'],definition='NEW K-means in this fitted L2 PCA space. Cluster IDs are not the prior raw Type01-Type16 identities.',
        sizes=np.bincount(host(labels,xp),minlength=k).tolist()))

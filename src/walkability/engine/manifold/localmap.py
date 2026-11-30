"""GPU LocalMAP3: official phase schedule/gradient plus bounded local FP sampling.
This is an explicit GPU port, not the pacmap.LocalMAP CPU optimizer. Exact
PCA-space neighbors replace its approximate FAISS graph. Seeded samplers and
atomic summation do not reproduce CPU coordinates bit-for-bit. The intended
100-retry cap also covers distance rejections, avoiding the upstream loop bug.
"""

from pathlib import Path

import argparse

import importlib.metadata

import json

import time

import numpy as np

from . import common

from .common import atomic_json, atomic_npy, atomic_npz, host, event, safe_point, read_or, writer_lock

from .core import pacmap_weights, adam_step

from .pacmap import prepare_pairs

from .preprocess import neighbors, nearest_engine

GRADIENT = r'''
extern "C" __global__ void localmap_grad(const float* y, const int* pairs,
    float* grad, double* losses, long long count, int kind, float weight,
    float local_coefficient) {
  long long t=(long long)blockDim.x*blockIdx.x+threadIdx.x;
  if(t>=count) return;
  int i=pairs[2*t], j=pairs[2*t+1];
  float a=y[3*i]-y[3*j], b=y[3*i+1]-y[3*j+1], c=y[3*i+2]-y[3*j+2];
  float d=1.f+a*a+b*b+c*c, scale; double loss;
  if(kind==0) {
    scale=weight*20.f/((10.f+d)*(10.f+d));
    if(local_coefficient>0) scale*=local_coefficient/sqrtf(d);
    loss=weight*d/(10.f+d);
  } else if(kind==1) {
    scale=weight*20000.f/((10000.f+d)*(10000.f+d));
    loss=weight*d/(10000.f+d);
  } else {
    scale=-weight*2.f/((1.f+d)*(1.f+d)); loss=weight/(1.f+d);
  }
  atomicAdd(grad+3*i,a*scale); atomicAdd(grad+3*j,-a*scale);
  atomicAdd(grad+3*i+1,b*scale); atomicAdd(grad+3*j+1,-b*scale);
  atomicAdd(grad+3*i+2,c*scale); atomicAdd(grad+3*j+2,-c*scale);
  losses[t]=loss;
}
'''

RESAMPLE = r'''
__device__ unsigned long long mix64(unsigned long long x) {
  x+=0x9e3779b97f4a7c15ULL;
  x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;
  return x^(x>>31);
}
extern "C" __global__ void local_fp(const float* y, const int* near,
    int* far, unsigned char* fallback, int n, int k, int fp,
    float threshold2, unsigned long long seed, int max_attempts) {
  int i=blockDim.x*blockIdx.x+threadIdx.x; if(i>=n) return;
  for(int slot=0;slot<fp;slot++) {
    long long offset=(long long)i*fp+slot;
    bool accepted=false; int chosen=far[2*offset+1];
    for(int attempt=0;attempt<max_attempts;attempt++) {
      unsigned long long key=seed ^ ((unsigned long long)offset*0xd6e8feb86659fd93ULL)
                                  ^ ((unsigned long long)attempt*0xa0761d6478bd642fULL);
      int j=(int)(mix64(key)%(unsigned long long)n);
      if(j==i) continue;
      float a=y[3*i]-y[3*j], b=y[3*i+1]-y[3*j+1], c=y[3*i+2]-y[3*j+2];
      if(a*a+b*b+c*c>threshold2) continue;
      bool reject=false;
      for(int p=0;p<k;p++) if(near[2*((long long)i*k+p)+1]==j) {reject=true;break;}
      if(reject) continue;
      for(int p=0;p<slot;p++) if(far[2*((long long)i*fp+p)+1]==j) {reject=true;break;}
      if(reject) continue;
      chosen=j; accepted=true; break;
    }
    far[2*offset+1]=chosen; fallback[offset]=accepted?0:1;
  }
}
'''

def gradient(y, pairs, weights, xp, local_coefficient=0., batch=262144):
    if xp is np:
        from pacmap.pacmap import pacmap_grad,pacmap_grad_nearby_recip_sqrt
        args=[y,*pairs,*map(np.float32,weights)]
        g=pacmap_grad_nearby_recip_sqrt(*args,np.float32(local_coefficient)) if local_coefficient else pacmap_grad(*args)
        return g[:-1],g[-1,0]
    kernel=xp.RawKernel(GRADIENT,'localmap_grad',options=('--std=c++11',))
    grad=xp.zeros_like(y);loss=xp.asarray(0.,dtype='f8')
    for kind,(p,weight) in enumerate(zip(pairs,weights)):
        if weight==0:continue
        for start in range(0,len(p),batch):
            block=p[start:start+batch];values=xp.empty(len(block),'f8')
            kernel(((len(block)+255)//256,),(256,),
                (y,block,grad,values,np.int64(len(block)),np.int32(kind),np.float32(weight),np.float32(local_coefficient)))
            loss+=values.sum()
    return grad,loss

def resample(y, near, far, xp, seed, k=30, threshold=10., attempts=100):
    if xp is np:
        from .cpu_local_pairs import resample as cpu_resample
        return float(cpu_resample(y,near,far,np.uint64(seed),k,np.float32(threshold),attempts))
    n=len(y);fp=len(far)//n;flags=xp.empty(len(far),'u1')
    kernel=xp.RawKernel(RESAMPLE,'local_fp',options=('--std=c++11',))
    kernel(((n+127)//128,),(128,),
        (y,near,far,flags,np.int32(n),np.int32(k),np.int32(fp),np.float32(threshold**2),np.uint64(seed),np.int32(attempts)))
    return float(flags.mean().get())

def unique_initial_far(out, config):
    """Official initial FP sampling excludes previously chosen FP for each row."""
    out=Path(out)
    if (out/'initial-fp-uniqueness.json').exists():return
    near=np.load(out/'pairs-neighbors.npy',mmap_mode='r')
    far=np.load(out/'pairs-far.npy',mmap_mode='r+')
    n=len(np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r'));k=len(near)//n;fp=len(far)//n
    if n <= k+fp:raise ValueError('LocalMAP unique far pairs require points > neighbors + far pairs')
    nn=near.reshape(n,k,2);ff=far.reshape(n,fp,2);rng=np.random.default_rng(config['seed']+3);changed=0
    for first in range(0,n,4096):
        block=ff[first:first+4096,:,1]
        ordered=np.sort(block,axis=1);bad=np.flatnonzero(np.any(ordered[:,1:]==ordered[:,:-1],axis=1))
        for offset in bad:
            i=first+offset;used=set(nn[i,:,1]);used.add(i)
            for slot in range(fp):
                j=int(ff[i,slot,1])
                if j in used:
                    changed+=1
                    while j in used:j=int(rng.integers(0,n))
                    ff[i,slot,1]=j
                used.add(j)
    far.flush()
    atomic_json(out/'initial-fp-uniqueness.json',dict(status='complete',replaced_duplicate_pairs=changed,
        policy='Initial FP excludes self, selected NN and earlier FP in the same row, as in the official sampler.'))

def fit(data, out, config, xp):
    out=Path(out);z=np.load(Path(data)/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r');n=len(z)
    if read_or(out/'localmap.json',{}).get('status')=='complete':return
    # The input is already the requested PCA128. Global scalar preprocessing
    # only changes the initialization scale, not any Euclidean graph ordering.
    pca_path=out/f'pca{config["pca_dimensions"]}.npy'
    if not pca_path.exists():
        import shutil
        shutil.copyfile(Path(data)/pca_path.name,pca_path)
    neighbors(data,out,config);prepare_pairs(out,config,xp);unique_initial_far(out, config)
    pairs=[xp.asarray(np.load(out/name,mmap_mode='r+' if xp is np else 'r')) for name in ('pairs-neighbors.npy','pairs-mid.npy','pairs-far.npy')]
    if xp is np:pairs[2]=pairs[2].copy()
    state=out/'localmap-optimizer.npz';prior=0.;fallback_log=[]
    if state.exists():
        with np.load(state) as saved:
            y=xp.asarray(saved['y']);m=xp.asarray(saved['m']);v=xp.asarray(saved['v']);begin=int(saved['iteration'])
            pairs[2]=xp.asarray(saved['far']);prior=float(saved['seconds'])
            fallback_log=json.loads(str(saved['fallback_log']))
    else:
        span=float(np.max(z)-np.min(z))
        if not span:raise ValueError('LocalMAP needs nonconstant input')
        center=np.asarray(z[:,:3],dtype='f8').mean(0)
        y=xp.asarray(((np.asarray(z[:,:3],dtype='f8')-center)/span*.01).astype('f4'))
        m=xp.zeros_like(y);v=xp.zeros_like(y);begin=0
    started=time.perf_counter()
    phases=tuple(config['pacmap_iterations']);iterations=sum(phases)
    for iteration in range(begin,iterations):
        weights=pacmap_weights(iteration,phases)
        grad,loss=gradient(y,pairs,weights,xp,config['localmap_coefficient'] if iteration>config['localmap_resample_start'] else 0.,config['gradient_pair_batch'])
        adam_step(y,grad,m,v,iteration,xp,learning_rate=config['learning_rate'])
        if bool(host(xp.any(~xp.isfinite(y)),xp)):raise RuntimeError('Nonfinite LocalMAP coordinates.')
        if iteration>config['localmap_resample_start'] and iteration%config['localmap_resample_every']==0:
            step=time.perf_counter();fallback=resample(y,pairs[0],pairs[2],xp,config['seed']+iteration*100003,k=len(pairs[0])//n,threshold=config['localmap_threshold'],attempts=config['localmap_attempts'])
            fallback_log.append(dict(iteration=iteration,fraction=fallback,seconds=time.perf_counter()-step))
        if (iteration+1)%10==0 or common.STOP or iteration+1==iterations:
            elapsed=prior+time.perf_counter()-started
            event(out,'localmap-optimizer',done=iteration+1,total=iterations,optimizer_seconds=elapsed,
                  loss=float(host(loss,xp)),fallback_fraction=fallback_log[-1]['fraction'] if fallback_log else None,
                  gpu_used_bytes=int(xp.get_default_memory_pool().used_bytes()) if xp is not np else 0)
        if (iteration+1)%config['optimizer_checkpoint_iterations']==0 or common.STOP or iteration+1==iterations:
            atomic_npz(state,y=host(y,xp),m=host(m,xp),v=host(v,xp),far=host(pairs[2],xp),iteration=iteration+1,
                seconds=prior+time.perf_counter()-started,fallback_log=json.dumps(fallback_log))
            safe_point()
    atomic_npy(out/'localmap3.npy',host(y,xp))
    atomic_json(out/'localmap.json',dict(status='complete',points=n,input_dimensions=config['pca_dimensions'],output_dimensions=3,
        optimizer_seconds=prior+time.perf_counter()-started,
        parameters=config,
        backend=config['backend'],algorithm='Shared CPU/GPU LocalMAP gradients/Adam, configurable phases and bounded local pair resampling.',
        differences=['Shared declared exact PCA-space neighbor backend.','Seeded NumPy initial pair sampler and GPU counter-hash local sampler;GPU atomic accumulation.',
                     'Configured retry cap applies to all rejected local FP proposals;retain previous pair if exhausted.'],
        initialization='0.01 x existing first3 PCA scores / global PCA128 scalar span, centered;equivalent PCA basis initialization without hidden PCA100.',
        resampling=fallback_log,checkpoint='Atomic Y/Adam/current FP pair snapshot at configured intervals; resumes at last committed snapshot.',
        implementation_note='Official non2D embeddings less thoroughly tested;GPU formulas validated on identical3D inputs/pairs.'))
    del pairs,y,m,v,grad
    if xp is not np:xp.get_default_memory_pool().free_all_blocks()

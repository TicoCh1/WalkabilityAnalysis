"""Parallel CPU LocalMAP pair resampling with the same bounded counter-hash policy."""
import numpy as np
from numba import njit,prange

@njit(cache=True)
def mix64(x):
    x+=np.uint64(0x9e3779b97f4a7c15)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return x^(x>>np.uint64(31))

@njit(cache=True,parallel=True,nogil=True)
def resample(y,near,far,seed,k,threshold,attempts):
    n=len(y);fp=len(far)//n;flags=np.empty(len(far),np.uint8)
    for i in prange(n):
        for slot in range(fp):
            offset=i*fp+slot;chosen=far[offset,1];accepted=False
            for attempt in range(attempts):
                key=np.uint64(seed)^(np.uint64(offset)*np.uint64(0xd6e8feb86659fd93))^(np.uint64(attempt)*np.uint64(0xa0761d6478bd642f))
                j=int(mix64(key)%np.uint64(n))
                if j==i:continue
                a=y[i,0]-y[j,0];b=y[i,1]-y[j,1];c=y[i,2]-y[j,2]
                if a*a+b*b+c*c>threshold*threshold:continue
                reject=False
                for p in range(k):
                    if near[i*k+p,1]==j:reject=True;break
                if reject:continue
                for p in range(slot):
                    if far[i*fp+p,1]==j:reject=True;break
                if reject:continue
                chosen=j;accepted=True;break
            far[offset,1]=chosen;flags[offset]=0 if accepted else 1
    return flags.mean()

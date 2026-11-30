"""Signed 2D normal-map direction and an independent linear coverage channel."""
import numpy as np

COLOR_VERSION='normal2d-global-coverage-v3'
RGB_RULE='R=255*(1+east)/2; G=255*(1+north)/2; B=255*coverage_pct/shared_max_percent; alpha=validity.'

def direction_normal(east,north):
 east,north=np.broadcast_arrays(np.asarray(east,dtype=float),np.asarray(north,dtype=float))
 return np.stack([east,north,np.sqrt(np.maximum(0,1-east*east-north*north))],axis=-1)

def direction_rgb(east,north,percent,maximum):
 if not np.isfinite(maximum) or maximum<=0:raise ValueError('Shared colour maximum must be positive')
 east,north,percent=np.broadcast_arrays(np.asarray(east,dtype=float),np.asarray(north,dtype=float),np.asarray(percent,dtype=float))
 rgb=np.stack([(1+east)/2,(1+north)/2,percent/maximum],axis=-1)
 return np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)

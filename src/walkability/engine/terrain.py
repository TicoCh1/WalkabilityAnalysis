"""Parameterized analytical textures and display relief, with explicit validity."""
from pathlib import Path
import json
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,cg
from scipy.fft import dctn,idctn
from scipy.ndimage import distance_transform_edt
from .configuration import own,atomic_json
from .terrain_fill import fill_multiscale

def integrate(height,east,north,screen=4e-6,tolerance=2e-4,iterations=240,*,known=None,rule='uniform-direction',smooth=.02,slope_scale=10.):
    """Screened Poisson least squares of directional slope, using a DCT preconditioner."""
    h,w=height.shape
    # A direction field is an experimental target slope, not measured terrain.
    gx=east.astype('f8');gy=-north.astype('f8')
    wx=np.ones((h,w));wy=wx.copy()
    def divergence(x,y):
        r=np.zeros_like(x);r[:,:-1]-=x[:,:-1];r[:,1:]+=x[:,:-1]
        r[:-1]-=y[:-1];r[1:]+=y[:-1];return r
    if rule=='weighted-normal':
        if known is None:raise ValueError('Weighted integration requires the sample mask')
        gx=np.divide(-east,height,out=np.zeros((h,w),'f8'),where=known & (height>0))
        gy=np.divide(north,height,out=np.zeros((h,w),'f8'),where=known & (height>0))
        weight=np.where(known,1/(1+gx*gx+gy*gy),0)
        wx[:]=smooth;wy[:]=smooth
        wx[:,:-1]+=.5*(weight[:,:-1]+weight[:,1:]);wy[:-1]+=.5*(weight[:-1]+weight[1:])
        tx=np.zeros_like(gx);ty=np.zeros_like(gy)
        tx[:,:-1]=slope_scale*.5*(weight[:,:-1]*gx[:,:-1]+weight[:,1:]*gx[:,1:])
        ty[:-1]=slope_scale*.5*(weight[:-1]*gy[:-1]+weight[1:]*gy[1:])
        b=divergence(tx,ty)  # Original zero-height screen, not a coverage anchor.
    else:b=divergence(gx,gy)+screen*height
    wx[:,-1]=0;wy[-1]=0
    def apply(flat):
        a=flat.reshape(h,w);dx=np.zeros_like(a);dy=np.zeros_like(a)
        dx[:,:-1]=a[:,1:]-a[:,:-1];dy[:-1]=a[1:]-a[:-1]
        return (divergence(wx*dx,wy*dy)+screen*a).ravel()
    mean=(wx.mean()+wy.mean())/2
    denominator=screen+mean*(2-2*np.cos(np.pi*np.arange(h)[:,None]/h)+2-2*np.cos(np.pi*np.arange(w)[None,:]/w))
    def precondition(flat):return idctn(dctn(flat.reshape(h,w),type=2,norm='ortho')/denominator,type=2,norm='ortho').ravel()
    u,status=cg(LinearOperator((h*w,h*w),matvec=apply),b.ravel(),M=LinearOperator((h*w,h*w),matvec=precondition),
        rtol=tolerance,maxiter=iterations)
    residual=float(np.linalg.norm(b.ravel()-apply(u))/max(np.linalg.norm(b),1e-30))
    if status or residual>tolerance:raise RuntimeError(('Terrain integration did not converge',status,residual))
    u=u.reshape(h,w);u-=u.min();scale=u.max();u=u/scale if scale else u
    return u.astype('f4'),dict(relative_residual=residual,rule=rule,smooth=smooth,slope_scale=slope_scale,
        solver='CPU float64 preconditioned CG; same weighted-normal objective as the archived GPU experiment; display min/max normalized')

def compute(values,known,east,north,p,domain=None):
    ratio=np.clip(values/p['maximum_percent'],0,1)
    if p['transform']=='sqrt':height=np.sqrt(ratio)
    elif p['transform']=='log':height=np.log1p(values)/np.log1p(p['maximum_percent'])
    else:height=ratio
    height=np.where(known,height,0).astype('f4');details={}
    if p['fill']=='harmonic':
        if not known.any():raise ValueError('Harmonic fill needs known samples')
        records=[];height=fill_multiscale(height,known,records);details['fill']=records
    elif p['fill']=='integrated':
        height,details['integration']=integrate(height,east,north,p['integration_screen'],p['integration_tolerance'],p['integration_iterations'],
            known=known,rule=p['integration_rule'],smooth=p['integration_smooth'],slope_scale=p['integration_slope_scale'])
    elif p['fill']=='edited':
        height=np.load(p['edited_height'])
        if height.shape!=known.shape or not np.isfinite(height).all():raise ValueError('Edited height grid is incompatible')
        height=np.clip(height,0,1).astype('f4')
    if p['fade_m']:
        selected=known if p['fade_domain']=='samples' else domain
        if selected is None:raise ValueError('Boundary fade requires an explicit domain mask')
        height*=np.clip(distance_transform_edt(np.pad(selected,1))[1:-1,1:-1]*10/p['fade_m'],0,1)
    if domain is not None:height=np.where(domain,height,0)
    if p['normal']=='height-gradient':
        dy,dx=np.gradient(height,10);vectors=np.stack((-dx,dy,np.ones_like(height)),axis=-1)
    elif p['normal']=='normal2d':vectors=np.stack((east,north,np.ones_like(height)),axis=-1)
    else:vectors=np.stack((east,north,height),axis=-1)
    length=np.linalg.norm(vectors,axis=-1);normals=np.zeros_like(vectors);normals[:,:,2]=1
    np.divide(vectors,length[:,:,None],out=normals,where=length[:,:,None]>0)
    return height,np.rint(np.clip((normals+1)*127.5,0,255)).astype('u1'),details

def run(config,source,output):
    source=Path(source);output=Path(output);p=config['terrain']
    protected=[source/n for n in ('coverage.npy','origins.npy','manifest.json')]
    from .configuration import dataset
    from ..runtime import ROOT
    boundary=ROOT/(p['boundary'] or dataset(config['dataset'])['boundary'])
    if p['fade_domain']=='boundary':protected.append(boundary)
    if p['edited_height']:protected.append(Path(p['edited_height']))
    own(output,p,protected)
    if (output/'manifest.json').exists() and json.loads((output/'manifest.json').read_text()).get('status')=='complete':return
    started=time.perf_counter();origins=np.load(source/'origins.npy',mmap_mode='r');values=np.load(source/'coverage.npy',mmap_mode='r')
    left,right=int(origins['col'].min()),int(origins['col'].max())+1
    bottom,top=int(origins['row'].min()),int(origins['row'].max())+1
    if p['frame']!='data':
        left,bottom,right,top=[int(v/10) for v in p['bounds']]
        keep=(origins['col']>=left)&(origins['col']<right)&(origins['row']>=bottom)&(origins['row']<top)
        origins=origins[keep];values=values[keep]
        if not len(origins):raise ValueError('No coverage origins inside the selected terrain frame')
    shape=(top-bottom,right-left);known=np.zeros(shape,bool)
    rr,cc=top-1-origins['row'],origins['col']-left;known[rr,cc]=True
    percent=np.zeros(shape,'f4');east=np.zeros_like(percent);north=np.zeros_like(percent)
    percent[rr,cc]=values['percent'];east[rr,cc]=values['east'];north[rr,cc]=values['north']
    domain=None
    if p['fade_domain']=='boundary':
        from ..study_service import read_boundary
        from shapely import intersects_xy
        info=json.loads((source/'manifest.json').read_text())
        polygon=read_boundary(boundary,info['crs']);domain=np.zeros(shape,bool)
        x=(np.arange(left,right)+.5)*10
        for first in range(0,shape[0],128):
            y=(top-1-np.arange(first,min(first+128,shape[0]))+.5)*10
            domain[first:first+len(y)]=intersects_xy(polygon,x[None,:],y[:,None])
    height,normals,details=compute(percent,known,east,north,p,domain)
    np.save(output/'height.npy',height);np.save(output/'normals.npy',normals);np.save(output/'validity.npy',known)
    info=json.loads((source/'manifest.json').read_text());transform=(left*10,10,0,top*10,0,-10)
    manifest=dict(status='complete',terrain=p,source_coverage=str(source),source_exact=info['exact'],
        crs=info['crs'],transform=transform,pixel_m=10,valid_samples=int(known.sum()),
        units='dimensionless experimental relief; not physical elevation',details=details,seconds=time.perf_counter()-started)
    atomic_json(output/'manifest.json',manifest)
    return manifest

def geotiff(source,output):
    """Called through QGIS Python; keep optional GDAL out of numerical imports."""
    from osgeo import gdal,osr
    gdal.UseExceptions();source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    info=json.loads((source/'manifest.json').read_text());srs=osr.SpatialReference();srs.SetFromUserInput(info['crs'])
    own(output,info,[source/(n+'.npy') for n in ('height','normals','validity')])
    commit=output/'verified.json'
    names=['height.tif','normals.tif','validity.tif']
    if commit.exists():
        from .configuration import stamp
        record=json.loads(commit.read_text())
        if record.get('files')=={n:stamp(output/n) for n in names}:return dict(verified=True,reused=True)
    for name in ('height','normals','validity'):
        a=np.load(source/(name+'.npy'),mmap_mode='r');h,w=a.shape[:2]
        n=a.shape[2] if a.ndim==3 else 1
        if name=='height':kind=gdal.GDT_UInt16;a=np.rint(a*65535).astype('u2')
        else:kind=gdal.GDT_Byte;a=a.astype('u1')
        ds=gdal.GetDriverByName('GTiff').Create(str(output/(name+'.tif')),w,h,n,kind,options=['TILED=YES','COMPRESS=DEFLATE','BIGTIFF=IF_SAFER'])
        ds.SetGeoTransform(info['transform']);ds.SetProjection(srs.ExportToWkt())
        ds.SetMetadata(dict(PIPELINE='unified-walkability-v1',SOURCE_EXACT=str(info['source_exact']),TERRAIN=json.dumps(info['terrain']),UNITS=info['units']))
        for i in range(n):ds.GetRasterBand(i+1).WriteArray(a[:,:,i] if n>1 else a)
        ds.FlushCache();ds=None
        check=gdal.Open(str(output/(name+'.tif')));actual=check.ReadAsArray()
        if n>1:actual=np.moveaxis(actual,0,-1)
        np.testing.assert_array_equal(a,actual)
    from .configuration import stamp
    atomic_json(commit,dict(verified=True,files={n:stamp(output/n) for n in names}))
    return dict(verified=True,files=['height.tif','normals.tif','validity.tif'])

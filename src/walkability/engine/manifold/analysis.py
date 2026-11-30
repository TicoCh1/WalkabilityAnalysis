"""Same-origin quality metrics and bounded affine Oklab raster outputs."""
from pathlib import Path
import json
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score,davies_bouldin_score,calinski_harabasz_score
from .common import atomic_json,array_backend,event,host,read_or,safe_point
from .preprocess import nearest_engine

LAYOUTS=['pca3','tsne3','localmap3','pacmap3','phate3','phate-sgd3','phate2','isomap3','lle3','umap3','mds3']

def layouts(out):
    return [name for name in LAYOUTS if (out/(name+'.npy')).exists()]+[p.stem for p in sorted(out.glob('diffusion-t*-*.npy'))]


def evaluate(data, out, config):
    out=Path(out)
    if read_or(out/'quality.json',{}).get('status')=='complete':return
    started=time.perf_counter();xp=array_backend(config['backend'])
    z=np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r');n=len(z)
    idx=np.load(out/'neighbor-indices.npy',mmap_mode='r');labels=np.load(out/'labels16.npy')
    rng=np.random.default_rng(config['seed']+7)
    queries=rng.choice(n,min(config['quality_queries'],n),replace=False)
    pairs=rng.integers(0,n,size=(config['quality_pairs'],2))
    sample=rng.choice(n,min(config['silhouette_sample'],n),replace=False)
    baseline=np.empty(len(pairs),'f8')
    for start in range(0,len(pairs),2048):
        p=pairs[start:start+2048];delta=np.asarray(z[p[:,0]],dtype='f8')-np.asarray(z[p[:,1]],dtype='f8')
        baseline[start:start+len(p)]=np.linalg.norm(delta,axis=1)
    np.savez_compressed(out/'quality-sampling.npz',queries=queries,pairs=pairs,silhouette_rows=sample)
    count=min(15,idx.shape[1]);truth=idx[queries,:count];results={}
    for name in layouts(out):
        path=out/(name+'.npy')
        if not path.exists():continue
        y=np.load(path,mmap_mode='r');assert len(y)==n and np.isfinite(y).all()
        search,backend=nearest_engine(y,config,xp)
        found=[]
        for start in range(0,len(queries),config['query_batch']):
            qq=queries[start:start+config['query_batch']];_,ii=search(y[qq],qq,count);found.append(ii)
        neighbors=np.concatenate(found)
        recalls=[len(set(a)&set(b))/count for a,b in zip(neighbors,truth)]
        lower=np.linalg.norm(y[pairs[:,0]]-y[pairs[:,1]],axis=1)
        correlation=float(spearmanr(baseline,lower).statistic)
        sampled_labels=labels[sample];ys=np.asarray(y[sample])
        scores={}
        if 1<len(np.unique(sampled_labels))<len(sample):
            scores=dict(silhouette=float(silhouette_score(ys,sampled_labels)),davies_bouldin=float(davies_bouldin_score(ys,sampled_labels)),
                        calinski_harabasz=float(calinski_harabasz_score(ys,sampled_labels)))
        results[name]=dict(pca_space_recall15=float(np.mean(recalls)),global_pair_distance_spearman=correlation if np.isfinite(correlation) else None,
                           nearest_neighbor_backend=backend,sampled_cluster_separation=scores)
        event(out,'quality',method=name,recall15=results[name]['pca_space_recall15']);del search;safe_point()
    raw=np.asarray(z[sample]);sampled_labels=labels[sample]
    cluster_scores={}
    if 1<len(np.unique(sampled_labels))<len(sample):
        cluster_scores=dict(silhouette=float(silhouette_score(raw,sampled_labels)),davies_bouldin=float(davies_bouldin_score(raw,sampled_labels)),
                            calinski_harabasz=float(calinski_harabasz_score(raw,sampled_labels)))
    purity=float(np.mean(labels[truth]==labels[queries,None]))
    atomic_json(out/'quality.json',dict(status='complete',points=n,seconds=time.perf_counter()-started,queries=len(queries),pairs=len(pairs),
        silhouette_sample=len(sample),reference=f'Current fitted L2 PCA{config["pca_dimensions"]};not original1776D.',
        cluster_definition='New normalized-PCA K-means labels shared across layouts;not prior Type01-Type16.',
        pca_cluster_separation=cluster_scores,pca15nn_cluster_purity=purity,results=results,
        interpretation='Recall/global-rank measured BEFORE colors/axis stretching. Silhouette/DB/CH use a fixed sample,not every point.'))


def oklab_to_linear_rgb(lab):
    l,a,b=lab.T
    roots=np.column_stack([l+.3963377774*a+.2158037573*b,l-.1055613458*a-.0638541728*b,l-.0894841775*a-1.291485548*b])
    cubes=roots**3
    return cubes@np.array([[4.0767416621,-1.2684380046,-.0041960863],[-3.3077115913,2.6097574011,-.7034186147],[.2309699292,-.3413193965,1.7076147010]])


def affine_colors(y, allowance=.0475):
    dim=y.shape[1];lo,hi=np.quantile(y,[.005,.995],axis=0);center=(lo+hi)/2;span=np.maximum((hi-lo)/2,1e-12)
    base=np.zeros((dim,3),'f8')
    if dim==3:base[np.arange(3),np.arange(3)]=[.13,.18,.18]/span
    else:base[0,1]=.18/span[0];base[1,2]=.18/span[1]
    origin=np.array([.65,0,0])
    def mapped(scale):
        lab=(np.asarray(y,dtype='f8')-center)@(base*scale)+origin
        linear=oklab_to_linear_rgb(lab)
        outside=np.any((linear<0)|(linear>1),axis=1)
        adjust=outside|(lab[:,0]<.5)|(lab[:,0]>.8)
        return lab,linear,outside,adjust
    lower,upper=0.0,1.0
    for _ in range(26):
        mid=(lower+upper)/2;_,_,_,adjust=mapped(mid)
        if np.mean(adjust)<=allowance:lower=mid
        else:upper=mid
    lab,linear,outside,adjust=mapped(lower)
    # Only the <=4.75% tails receive bounded lightness/gamut adjustment.
    bounded=lab.copy();bounded[:,0]=np.clip(bounded[:,0],.5,.8)
    linear=np.clip(oklab_to_linear_rgb(bounded),0,1)
    rgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    matrix=base*lower;bias=origin-center@matrix
    report=dict(matrix=matrix.tolist(),bias=bias.tolist(),rank=int(np.linalg.matrix_rank(matrix)),scale=lower,
                raw_rgb_outside_fraction=float(np.mean(outside)),adjusted_fraction=float(np.mean(adjust)),
                transform='One affine embedding-to-Oklab transform;standard nonlinear Oklab/sRGB conversion;only recorded tail fraction adjusted.')
    assert report['raw_rgb_outside_fraction']<=.05 and report['adjusted_fraction']<=allowance+1e-9
    return np.rint(np.clip(rgb,0,1)*255).astype('u1'),report


def raster_grid(origin):
    """Place colors in original cells; x/y may be snapped road positions."""
    cols=np.asarray(origin['cols'],dtype='i8');rows=np.asarray(origin['rows'],dtype='i8')
    if cols.ndim!=1 or rows.shape!=cols.shape or not len(cols):
        raise ValueError('Expected matching nonempty original grid indices.')
    mincol,maxrow=int(cols.min()),int(rows.max())
    width=int(cols.max()-mincol+1);height=int(maxrow-rows.min()+1)
    px=cols-mincol;py=maxrow-rows
    if len(np.unique(py*width+px))!=len(cols):
        raise ValueError('Original grid indices contain duplicate cells.')
    return px,py,width,height,mincol*10.,(maxrow+1)*10.


def render(data, out, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,TiffImagePlugin
    out=Path(out)
    if read_or(out/'render.json',{}).get('status')=='complete':return
    started=time.perf_counter();origin=np.load(Path(data)/'origins.npz');n=len(origin['x'])
    px,py,width,height,left,top=raster_grid(origin)
    labels=np.load(out/'labels16.npy') if (out/'labels16.npy').exists() else None
    sample=np.random.default_rng(config['seed']).choice(n,min(config['plot_points'],n),replace=False)
    available=layouts(out);manifest=[]
    if not available:raise ValueError('No committed fitted layouts to render')
    epsg=int(config['epsg'])
    fig=plt.figure(figsize=(15,4*((len(available)+3)//4)),layout='constrained')
    for index,name in enumerate(available):
        y=np.load(out/(name+'.npy'),mmap_mode='r')
        if len(y)!=n or not np.isfinite(y).all():raise ValueError('Layout/population mismatch: '+name)
        rgb,palette=affine_colors(y)
        rgba=np.zeros((height,width,4),'u1');rgba[py,px,:3]=rgb;rgba[py,px,3]=255
        Image.fromarray(rgba).save(out/(name+'-rgb.png'))
        tags=TiffImagePlugin.ImageFileDirectory_v2()
        tags[33550]=(10.,10.,0.);tags[33922]=(0.,0.,0.,left,top,0.)
        tags[34735]=(1,1,0,3,1024,0,1,1,1025,0,1,1,3072,0,1,epsg)
        Image.fromarray(rgba).save(out/(name+'-rgb-10m.tif'),compression='tiff_deflate',tiffinfo=tags)
        atomic_json(out/(name+'-colors.json'),palette)
        entry=dict(method=name,points=n,png=name+'-rgb.png',tif=name+'-rgb-10m.tif',**palette);manifest.append(entry)
        points=y[sample]
        colors=plt.colormaps['tab20'](labels[sample]%20/20) if labels is not None else rgb[sample]/255
        if points.shape[1]==2:
            ax=fig.add_subplot((len(available)+3)//4,4,index+1)
            ax.scatter(*points.T,c=colors,s=.7,alpha=.65,rasterized=True);ax.set_aspect('equal',adjustable='box')
        else:
            ax=fig.add_subplot((len(available)+3)//4,4,index+1,projection='3d')
            ax.scatter(*points.T,c=colors,s=.7,alpha=.65,rasterized=True)
            # Equal native units; empty viewing space keeps flat layouts readable.
            center=(points.min(0)+points.max(0))/2;radius=max(float(np.ptp(points,axis=0).max())*.55,1e-12)
            ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius)
            ax.set_zlim(center[2]-radius,center[2]+radius);ax.set_box_aspect((1,1,1))
        ax.set_title(name)
        event(out,'render',method=name,outside_rgb=palette['raw_rgb_outside_fraction']);safe_point()
    fig.suptitle(('Shared PCA-space clusters' if labels is not None else 'Saved map colors')+' | native coordinate proportions | fixed random sample')
    fig.savefig(out/'manifold-comparison.png',dpi=170);plt.close(fig)
    with np.load(out/'pca-model.npz') as model:curve=np.cumsum(model['eigenvalues'])/float(model['total_variance'])
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.plot(np.arange(1,len(curve)+1),curve*100)
    ax.axvline(config['pca_dimensions'],color='tab:red',linestyle='--');ax.set(xlabel='PCA dimensions (linear)',ylabel='Retained variance (%)',ylim=(0,100))
    ax.grid(alpha=.25);fig.savefig(out/'pca-variance-linear.png',dpi=160);plt.close(fig)
    atomic_json(out/'maps.json',dict(pixel_m=10,epsg=epsg,width=width,height=height,points=n,methods=manifest,left=left,top=top,
                                   cell_placement='Original cols/rows; snapped road x/y are not raster indices.',
                                   palette_policy='Independent affine palettes per method;equal RGB across different layouts is not a type-equivalence claim.'))
    atomic_json(out/'render.json',dict(status='complete',points=n,seconds=time.perf_counter()-started,methods=available))

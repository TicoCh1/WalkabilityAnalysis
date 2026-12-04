"""Compare browser drag routing with independent shortest paths on the full graph."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from walkability.engine.atlas import AtlasData


def reference(d, graph, o, left, bottom):
    arcs=d['arcs']
    f=float(o['fraction'])
    directions=d['physical'][o['physical']]
    seeds={}
    result=np.full(90000,np.inf)
    def paint(ids,base,anchor):
        roads=arcs['p'][ids]
        lengths=np.diff(d['voff'])[roads].astype(int)
        offsets=np.cumsum(lengths)-lengths
        j=np.repeat(np.arange(len(ids)),lengths)
        visits=d['visits'][d['voff'][roads[j]].astype(int)+np.arange(len(j))-offsets[j]]
        x,y=(d['cellxy'][visits['cell']]-[left,bottom]).T
        a=arcs[ids[j]]
        forward=a['forward']!=0
        start=np.broadcast_to(anchor,len(ids))[j]
        valid=np.where(forward,visits['last']>=start-1e-12,visits['first']<=start+1e-12)
        valid &= (x>=0)&(y>=0)&(x<300)&(y<300)
        delta=np.where(forward,visits['first']-start,start-visits['last'])
        t=np.broadcast_to(base,len(ids))[j]+np.maximum(delta,0)*a['move']
        np.minimum.at(result,(300*y+x)[valid],t[valid])
    for k in directions:
        if k<0:continue
        a=arcs[k]
        if f<=1e-12 or f>=1-1e-12:
            seeds[a['v'] if round(f)==a['forward'] else a['u']]=0
        else:
            paint(np.array([k]),0,f)
            seeds[a['v']]=min(seeds.get(a['v'],np.inf),abs(f-a['forward'])*a['move'])
    dist=np.minimum.reduce([dijkstra(graph,indices=u,limit=901)+t for u,t in seeds.items()])
    times=dist[arcs['u']]+arcs['delay']
    ids=np.flatnonzero(times<=901)
    paint(ids,times[ids],1-arcs['forward'][ids])
    return result


def check(path,count):
    atlas=AtlasData()
    d=atlas.archive.d
    arcs=d['arcs']
    perm=np.argsort(arcs['u'],kind='stable')
    graph=csr_matrix(((arcs['move']+arcs['delay'])[perm],arcs['v'][perm],
                      np.r_[0,np.bincount(arcs['u'],minlength=d['nn']).cumsum()]),
                     shape=(d['nn'],d['nn']))
    order=np.lexsort((atlas.cols,atlas.rows,atlas.cols//32,atlas.rows//32))
    origins=d['origins'][atlas.ids[order]]
    rng=np.random.default_rng(42)
    indices=rng.choice(len(origins),count,replace=False).tolist()
    for f in (0,1):
        choices=np.flatnonzero(origins['fraction']==f)
        if len(choices):indices.append(int(choices[0]))
    jobs=[[i,int(origins[i]['col'])-150,int(origins[i]['row'])-150] for i in indices]
    module=Path(__file__).resolve().parents[1]/'web/inner-ulez/drag-network.js'
    js="""
    const fs=require('fs'),z=require('zlib');
    const [modulePath,file,n,jobs,out]=process.argv.slice(1);
    const raw=z.gunzipSync(fs.readFileSync(file));
    const net=require(modulePath)(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length),+n);
    for(const [i,x,y] of JSON.parse(jobs))fs.writeFileSync(out+'/'+i,net.route(i,x,y));
    """
    worst=0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['node','-e',js,str(module),str(path),str(len(origins)),json.dumps(jobs),tmp],check=True)
        for i,x,y in jobs:
            ref=reference(d,graph,origins[i],x,y)
            got=np.fromfile(Path(tmp)/str(i),'<f4')
            assert np.all(got[ref<899.99]>=0) and np.all(got[ref>900.01]<0),i
            keep=got>=0
            worst=max(worst,float(np.max(np.abs(got[keep]-ref[keep]))))
    assert worst<.01,worst
    print(len(jobs),'origins, maximum time error in seconds',worst)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--count',type=int,default=24)
    args=parser.parse_args()
    check(args.path,args.count)

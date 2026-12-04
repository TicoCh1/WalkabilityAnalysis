"""Build a London-only public data snapshot from the registered research inputs."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import zstandard
from PIL import Image
from pyproj import Transformer
from walkability.engine.atlas import AtlasData, BASE, LOCAL, METHODS, CACHE
from walkability.engine.timefields import along_cost, local_values


def dump(path, obj):
    raw = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw, 2, mtime=0) if path.suffix == '.gz' else raw)


def maps(a, out):
    # Resample the saved national grid onto a regular Web Mercator image.
    g = a.grid
    x, y = g['left'], g['top']
    u, v = a.to_web.transform([x, x+10*g['width']]*2,
                              [y, y, y-10*g['height'], y-10*g['height']])
    l, r, b, t = min(u)-30, max(u)+30, min(v)-30, max(v)+30
    n = 4096
    ix = np.full((n,n), -1, np.int32)
    for j in range(0,n,128):
        xx, yy = np.meshgrid(l+(np.arange(n)+.5)*(r-l)/n, t-(np.arange(j,j+128)+.5)*(t-b)/n)
        east,north = a.web_to_bng.transform(xx,yy)
        col = np.floor((east-x)/10).astype(int)
        row = np.floor((y-north)/10).astype(int)
        valid = (col>=0)&(col<g['width'])&(row>=0)&(row<g['height'])
        ix[j:j+128][valid] = (row*g['width']+col)[valid]
    for key,_ in METHODS:
        src = (LOCAL if key=='localmap3' else BASE/'results')/(key+'-rgb.png')
        pixels = np.asarray(Image.open(src).convert('RGBA')).reshape(-1,4)
        Image.fromarray(np.vstack((pixels,np.zeros((1,4),'u1')))[ix]).save(out/(key+'.png'))
    ll = Transformer.from_crs(3857,4326,always_xy=True)
    return [ll.transform(i,j) for i,j in [(l,t),(r,t),(r,b),(l,b)]]


def export(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in ('points','fields'):
        (out/name).mkdir()
    a = AtlasData()
    ar, ids = a.archive, a.ids
    d = ar.d
    cfg = {k:a.config[k] for k in ('boundary','scope','population','metric_scope','preview_accuracy')}
    cfg['methods'] = [{k:m[k] for k in ('id','label','input_dimensions')} for m in a.config['methods']]
    dump(out/'sample.json',a.sample())
    cfg['corners'] = maps(a,out)
    # A local projection grid preserves the source datum transformation in the browser.
    lo = np.array([a.cols.min(),a.rows.min()])-400
    hi = np.array([a.cols.max(),a.rows.max()])+400
    x,y = np.meshgrid(*(np.arange(i,j+51,50) for i,j in zip(lo,hi)))
    lng,lat = a.to_ll.transform(x*10,y*10)
    cfg['grid'] = dict(lo=lo.tolist(),step=50,n=x.shape[1],ll=np.stack([lng,lat],-1).reshape(-1,2).tolist())
    x0,y0 = lo-ar.lo
    w,h = hi-lo
    mask = ar.mask[y0:y0+h,x0:x0+w]
    assert mask.shape==(h,w)
    cfg['width'] = int(w)
    (out/'mask.gz').write_bytes(gzip.compress(np.packbits(mask,bitorder='little').tobytes(),mtime=0))
    cfg.update(curve=ar.cfg['curve'],levels=ar.cfg['levels_s'])
    (out/'model.bin').write_bytes(zstandard.ZstdDecompressor().decompress((CACHE/'model.u16.zst').read_bytes()))
    # Group by nearby cells. The index maps archive IDs and cells to packet rows.
    order = np.lexsort((a.cols,a.rows,a.cols//32,a.rows//32))
    cells = (a.rows[order]-lo[1])*w+a.cols[order]-lo[0]
    index = np.column_stack((ids[order],cells)).astype('<u4')
    (out/'index.gz').write_bytes(gzip.compress(index.tobytes(),3,mtime=0))
    aliases = ar.aliases
    roots = {aliases.get(int(k),{}).get('root',int(k)) for k in np.unique(d['refs'][ids])}
    b64 = lambda raw: base64.b64encode(raw).decode()
    for chunk in np.unique(ar.fields[list(roots)]['chunk']):
        packet = {}
        for k,left,bottom,n,_,extra,stream in ar.chunk(int(chunk)):
            if k in roots:
                o = d['anchors'][k]
                packet[k] = [left,bottom,float(o['x']),float(o['y']),n,b64(extra),b64(stream)]
        dump(out/'fields'/f'{chunk}.gz',packet)
    print('Fields ready',len(roots),flush=True)
    corrections = {}
    for start in range(0,len(order),512):
        packet = []
        for row in order[start:start+512]:
            i = int(ids[row])
            o = d['origins'][i]
            chain = d['chains'][int(d['origin_chains'][i])]
            pos = d['positions'][i]
            ends = d['intervals'][i]
            low = np.floor([o['x']/10,o['y']/10]).astype(int)-150
            high = low+300
            refs,fix = [],[]
            def add(values,delay):
                cells,times = values
                if np.isfinite(delay):
                    fix.extend(np.column_stack((d['cellxy'][cells],times+delay)).ravel().tolist())
            add(local_values(d,chain,pos,*ends),0)
            for k,end in zip(d['refs'][i],ends):
                k = int(k)
                delay = along_cost(d,chain,pos,end)
                low,high = np.maximum(low,ar.windows[k]),np.minimum(high,ar.windows[k]+300)
                if k in aliases:
                    alias = aliases[k]
                    if k not in corrections:
                        corrections[k] = local_values(d,ar.paths[alias['path']],alias['position'])
                    add(corrections[k],delay)
                    delay += alias['offset']
                    k = alias['root']
                    low,high = np.maximum(low,ar.windows[k]),np.minimum(high,ar.windows[k]+300)
                if np.isfinite(delay):
                    refs.append([int(ar.fields[k]['chunk']),k,delay])
            packet.append([float(o['x']),float(o['y']),low.tolist(),high.tolist(),refs,fix,
                           {key:a.embeddings[key][row].tolist() for key,_ in METHODS}])
        dump(out/'points'/f'{start//512}.gz',packet)
        if start%51200==0:
            print(start,flush=True)
    dump(out/'config.json',cfg)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    export(parser.parse_args().output)

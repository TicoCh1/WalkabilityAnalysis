"""Export the directed London network needed for 15-minute pointer previews."""
import argparse
import gzip
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from walkability.engine.atlas import AtlasData


def export(path):
    atlas = AtlasData()
    d = atlas.archive.d
    order = np.lexsort((atlas.cols, atlas.rows, atlas.cols//32, atlas.rows//32))
    origins = d['origins'][atlas.ids[order]]
    arcs = d['arcs']
    # Start at both ends of every selectable road. This overestimates the
    # reachable set and retains paths that leave and re-enter the study area.
    seed = np.isin(arcs['p'], np.unique(origins['physical']))
    nodes = np.unique(np.concatenate([arcs[k][seed] for k in ('u','v')]))
    order = arcs['u'].argsort(kind='stable')
    adj = csr_matrix(((arcs['move']+arcs['delay'])[order], arcs['v'][order],
                      np.r_[0,np.bincount(arcs['u'],minlength=d['nn']).cumsum()]),
                     shape=(d['nn'],d['nn']))
    dist = dijkstra(adj, indices=nodes, min_only=True, limit=900)
    keep = np.unique(arcs['p'][dist[arcs['u']]<=900])
    a = arcs[np.isin(arcs['p'],keep)]
    a = a[a['u'].argsort(kind='stable')]
    nodes = np.union1d(a['u'],a['v'])
    offsets = np.r_[0,np.bincount(np.searchsorted(nodes,a['u']),minlength=len(nodes)).cumsum()]
    counts = np.diff(d['voff'])[keep].astype(np.int64)
    starts = np.r_[0,counts.cumsum()]
    idx = np.arange(starts[-1])+np.repeat(d['voff'][keep].astype(np.int64)-starts[:-1],counts)
    visits = d['visits'][idx]
    xy = d['cellxy'][visits['cell']]
    # Columnar arrays compress well and can be viewed directly in a worker.
    # Fractions and costs retain float32 precision. Endpoints stay explicit.
    fraction = origins['fraction'].copy()
    interior = (fraction>1e-12)&(fraction<1-1e-12)
    fraction[interior] = np.clip(fraction[interior],1e-10,1-2**-24)
    fraction[~interior] = np.rint(fraction[~interior])
    dx = np.rint((origins['x']-origins['col']*10)*100)
    dy = np.rint((origins['y']-origins['row']*10)*100)
    assert max(abs(dx).max(),abs(dy).max())<32768
    assert np.all(keep[np.searchsorted(keep,origins['physical'])]==origins['physical'])
    with gzip.open(path,'xb',compresslevel=4) as f:
        f.write(struct.pack('<4s5I',b'LDN1',len(nodes),len(a),len(keep),len(visits),len(origins)))
        def put(values,dtype='<u4'):
            f.write(np.asarray(values,dtype=dtype).tobytes())
        put(offsets)
        put(np.searchsorted(nodes,a['v']))
        put(2*np.searchsorted(keep,a['p'])+a['forward'])
        put(a['move'],'<f4')
        put(a['delay'],'<f4')
        put(starts)
        put(xy[:,0]+65536*xy[:,1])
        put(visits['first'],'<f4')
        put(visits['last'],'<f4')
        put(np.searchsorted(keep,origins['physical']))
        put(fraction,'<f4')
        put(dx,'<i2')
        put(dy,'<i2')
    print(len(nodes),len(a),len(keep),len(visits),len(origins),path.stat().st_size)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    export(parser.parse_args().path)

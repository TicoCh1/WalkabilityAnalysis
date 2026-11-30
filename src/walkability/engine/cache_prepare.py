"""Prepare 10 m origins, topology anchors and aliases without routing fields."""
import gc
import io
import json
import math
import struct
import sys
import time
import numpy as np
from pyproj import datadir
from ..runtime import ROOT
from . import anchors as base
from . import anchors as dead
from . import timefields as old

OUT=ROOT/'outputs/anchor-cache/london/10m-200m-residual254-rans-20260929'
CAP=10_000_000_000
GRAPH=ROOT/'outputs/network-cleaning/london/graph.bin'
CELLS=ROOT/'outputs/network-cleaning/london/cells.bin'
BOUNDARY=ROOT/'data/london/source/greater_london.gpkg'
CRS='EPSG:27700'
CITY='london'
SPACING=200
REFERENCE_GRAPH=None
REFERENCE_CUMULATIVE=None

def stamp(p):
    s=p.stat();return dict(path=str(p.relative_to(ROOT)),bytes=s.st_size,mtime_ns=s.st_mtime_ns)

def usage(folder=None):return sum(p.stat().st_size for p in (OUT if folder is None else folder).rglob('*') if p.is_file())

class SizeLimit(RuntimeError):pass

def write_checked(path,blob,reserve=20_000_000):
    if usage()+len(blob)+reserve>CAP:raise SizeLimit('Cache budget reached before '+path.name)
    pending=path.with_suffix(path.suffix+'.pending');pending.write_bytes(blob)
    # Antivirus/indexing can briefly hold an existing Windows checkpoint.
    for attempt in range(30):
        try:
            pending.replace(path);break
        except PermissionError:
            if attempt==29:raise
            time.sleep(.1)

def write_json(path,obj):write_checked(path,json.dumps(obj,indent=2).encode())

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'preparation.json').exists():
        print('Preparation already exists; not replacing it.',flush=True);return
    start=time.perf_counter();write_json(OUT/'progress.json',dict(stage='preparing origins and anchors',limit_bytes=CAP))
    datadir.append_data_dir(str(ROOT/'data/proj'));sys.path.insert(0,str(ROOT/'src'))
    from walkability.study_service import read_boundary
    boundary=read_boundary(BOUNDARY,CRS)
    bounds=[math.floor(boundary.bounds[0]/10)*10,math.floor(boundary.bounds[1]/10)*10,
            math.ceil(boundary.bounds[2]/10)*10,math.ceil(boundary.bounds[3]/10)*10]
    with CELLS.open('rb') as f:cn,co,cv=struct.unpack('<3Q',f.read(24))
    candidates=np.memmap(CELLS,mode='r',dtype='<f8',offset=24,shape=(cn,2))
    print(json.dumps(dict(stage='preparing',candidate_road_cells=cn,bounds=bounds)),flush=True)
    d=base.prepare(SPACING,chain_mode='topology',bounds=bounds,pixel_m=10,cells_path=CELLS,
                   candidate_centres=candidates,boundary=boundary,graph_path=GRAPH,reference_graph_path=REFERENCE_GRAPH,
                   reference_cumulative_path=REFERENCE_CUMULATIVE)
    print(json.dumps(dict(stage='aliasing',origins=len(d['origins']),anchors=len(d['anchors']))),flush=True)
    paths,aliases,topology=dead.build_aliases(d)
    keys=('origins','anchors','refs','fractions','positions','origin_chains','intervals','lengths','physical','u','v')
    arrays={k:d[k] for k in keys}
    arrays['chain_headers'],arrays['chain_parts']=old.pack_paths(d['chains'])
    arrays['alias_headers'],arrays['alias_parts']=old.pack_paths(paths)
    arrays['aliases']=np.array([(k,a['root'],a['path'],a['position'],a['offset']) for k,a in sorted(aliases.items())],dtype=old.ALIAS)
    target=io.BytesIO();np.savez_compressed(target,**arrays);write_checked(OUT/'lookup.npz',target.getvalue())
    target=io.BytesIO();np.save(target,d['cumulative'],allow_pickle=False);write_checked(OUT/'geometry-cumulative.npy',target.getvalue())
    # Copy existing derived 10 m geometry into this complete cache accounting.
    size=CELLS.stat().st_size
    if usage()+size+20_000_000>CAP:raise SizeLimit('Geometry would exceed budget')
    with CELLS.open('rb') as src,(OUT/'road-cells-10m.bin').open('wb') as dst:
        while block:=src.read(8*1024*1024):dst.write(block)
    info=dict(format=2,dataset=CITY,crs=CRS,pixel_m=10,spacing_m=SPACING,window_m=3000,side=300,
        origins=len(d['origins']),logical_anchors=len(d['anchors']),full_fields=len(d['anchors'])-len(aliases),
        aliases=len(aliases),topology=topology,bounds=bounds,graph=str(GRAPH.relative_to(ROOT)),
        cells_file='road-cells-10m.bin',sources=[stamp(GRAPH),stamp(CELLS)],boundary=str(BOUNDARY.resolve()),limit_bytes=CAP,
        origin_policy='Nearest clipped road point per 10 m road cell whose centre is covered by the selected administrative boundary',
        preparation_s=time.perf_counter()-start)
    write_json(OUT/'preparation.json',info);write_json(OUT/'progress.json',dict(stage='prepared',**info,bytes=usage()))
    print(json.dumps(info),flush=True)

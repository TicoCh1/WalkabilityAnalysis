"""Connect canonical OSM tables to the production binary graph without coordinate merging."""
from pathlib import Path
import csv
import json
import struct
import numpy as np
from shapely import from_wkt, intersects_xy
from ..io import read_json, rows
from ..network_cleaning import short_components
from ..study_service import read_boundary
from .configuration import atomic_json, own, stamp
from .timefields import ARC

def prepare_mask(boundary_file,crs,output):
    """Rebuild a required land mask from its boundary, independently of old exports."""
    output=Path(output);own(output.parent,dict(pixel_m=10,crs=crs),[Path(boundary_file)])
    if output.exists():return output
    boundary=read_boundary(boundary_file,crs)
    x0,y0,x1,y1=boundary.bounds;left,bottom=int(np.floor(x0/10)),int(np.floor(y0/10))
    right,top=int(np.ceil(x1/10)),int(np.ceil(y1/10));width,height=right-left,top-bottom
    pending=output.with_suffix('.pending')
    with pending.open('wb') as f:
        f.write(struct.pack('<4i',left,bottom,width,height));x=(np.arange(left,right)+.5)*10
        for first in range(bottom,top,128):
            y=(np.arange(first,min(first+128,top))+.5)*10
            intersects_xy(boundary,x[None,:],y[:,None]).astype('u1').tofile(f)
    pending.replace(output);return output

def snapshot_graph(network,geometry,output):
    """Build an unsampled native graph directly from the retained metric/geometry."""
    import sqlite3
    from contextlib import closing
    from ..range_service import gpkg_line
    network=Path(network);geometry=Path(geometry);output=Path(output)
    manifest=network.with_name('manifest.json');info=read_json(manifest);profile=info['routing_profile']
    own(output.parent,dict(contract='snapshot-native-graph-v1',profile=profile),[network,geometry,manifest])
    if output.exists():return output
    epsg=int(info['source']['crs'].split(':')[-1])
    with closing(sqlite3.connect(network.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        n=db.execute('SELECT count(*) FROM nodes').fetchone()[0];xy=np.empty((n,2),'<f8');nodes={}
        for i,(index,name,x,y) in enumerate(db.execute('SELECT idx,node_id,x,y FROM nodes ORDER BY idx')):
            if index!=i:raise ValueError('Non-contiguous snapshot node identity')
            nodes[name]=i;xy[i]=(x,y)
        physical={name:i for i,(name,) in enumerate(db.execute('SELECT DISTINCT physical_id FROM edges WHERE allowed=1 ORDER BY physical_id'))}
        n=db.execute('SELECT count(*) FROM edges WHERE allowed=1').fetchone()[0];arcs=np.empty(n,ARC)
        for i,(eid,p,u,v,length,speed,delay) in enumerate(db.execute('SELECT edge_id,physical_id,from_id,to_id,length_m,speed_mps,entry_delay_s FROM edges WHERE allowed=1 ORDER BY idx')):
            if eid not in (p+'f',p+'r') or speed<=0 or delay<0:raise ValueError('Invalid snapshot directed cost')
            arcs[i]=(nodes[u],nodes[v],physical[p],int(eid==p+'f'),length/(speed*profile['speed_multiplier']),delay*profile['delay_multiplier'])
    pending=output.with_suffix('.pending');offsets=np.zeros(len(physical)+1,'<u8');vertices=0;count=0
    with pending.open('wb') as f,closing(sqlite3.connect(geometry.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        f.write(bytes(32));xy.tofile(f);arcs.tofile(f);offset_position=f.tell();offsets.tofile(f)
        for pid,blob in db.execute('SELECT physical_edge_id,geom FROM network_segments ORDER BY physical_edge_id'):
            if pid not in physical:continue
            if physical[pid]!=count:raise ValueError('Physical geometry identity mismatch')
            points=np.asarray(gpkg_line(blob,epsg).coords,dtype='<f8');points.tofile(f)
            count+=1;vertices+=len(points);offsets[count]=vertices
        if count!=len(physical):raise ValueError('Missing physical road geometry')
        f.seek(offset_position);offsets.tofile(f);f.seek(0)
        f.write(struct.pack('<8I',0x57435031,len(nodes),len(physical),len(arcs),vertices,0,0,0))
    pending.replace(output);return output

def graph(source, boundary_file, output, city, policy):
    source=Path(source);output=Path(output)
    files=[source/name for name in ('dataset.json','nodes.csv','edges.csv','edge_geometry.csv')]
    own(output,dict(dataset=city,graph=policy),[*files,Path(boundary_file)])
    if (output/'complete.json').exists():return output/'graph.bin'
    manifest=read_json(source/'dataset.json')
    nodes={r['node_id']:(float(r['x']),float(r['y'])) for r in rows(source/'nodes.csv',{'node_id','x','y','level'})}
    ids={n:i for i,n in enumerate(nodes)}
    with (source/'edges.csv').open(encoding='utf-8-sig',newline='') as f:
        edges=[r for r in csv.DictReader(f) if r['allowed']=='true']
    physical=sorted({r['physical_edge_id'] for r in edges});pi={p:i for i,p in enumerate(physical)}
    reference={}
    for r in edges:reference.setdefault(r['physical_edge_id'],r)
    components=short_components([(p,r['from_node'],r['to_node'],float(r['length_m'])) for p,r in reference.items()],policy['component_max_m'])
    if policy['population']=='largest':
        for i,r in enumerate(components):r['excluded']=i>0
    excluded={p for r in components if r['excluded'] for p in r['physical_ids']}
    geometry={}
    with (source/'edge_geometry.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            p=r['physical_edge_id']
            if p in pi:geometry[p]=r
    if not edges or set(geometry)!=set(physical):raise ValueError('Canonical graph needs eligible roads and matching geometry')
    arcs=[];points=[];offsets=[0]
    for p in physical:
        g=geometry[p]
        if p not in excluded:points.extend(from_wkt(g['wkt']).coords)
        offsets.append(len(points))
    for r in edges:
        p=r['physical_edge_id']
        if p in excluded:continue
        g=geometry[p];forward=r['from_node']==g['from_node']
        if not (forward and r['to_node']==g['to_node'] or not forward and r['from_node']==g['to_node'] and r['to_node']==g['from_node']):
            raise ValueError('Arc endpoints do not match canonical physical geometry')
        length,speed,delay=map(float,(r['length_m'],r['speed_mps'],r['entry_delay_s']))
        if not (np.isfinite([length,speed,delay]).all() and length>0 and speed>0 and delay>=0):raise ValueError('Invalid canonical road cost')
        arcs.append((ids[r['from_node']],ids[r['to_node']],pi[p],int(forward),length/speed,delay))
    with (output/'graph.bin').open('wb') as f:
        f.write(struct.pack('<8I',0x57435031,len(nodes),len(physical),len(arcs),len(points),0,0,0))
        np.asarray(list(nodes.values()),'<f8').tofile(f);np.asarray(arcs,dtype=ARC).tofile(f)
        np.asarray(offsets,'<u8').tofile(f);np.asarray(points,'<f8').tofile(f)
    boundary=read_boundary(boundary_file,manifest['crs'])
    x0,y0,x1,y1=boundary.bounds;left,bottom=int(np.floor(x0/10)),int(np.floor(y0/10))
    right,top=int(np.ceil(x1/10)),int(np.ceil(y1/10));width,height=right-left,top-bottom
    with (output/'mask.bin').open('wb') as f:
        f.write(struct.pack('<4i',left,bottom,width,height))
        x=(np.arange(left,right)+.5)*10
        for first in range(bottom,top,128):
            y=(np.arange(first,min(first+128,top))+.5)*10
            intersects_xy(boundary,x[None,:],y[:,None]).astype('u1').tofile(f)
    report=dict(method='whole-weak-components-v1',dataset=city,maximum_component_length_m=policy['component_max_m'],
        population=policy['population'],canonical_source=str(source),boundary=str(boundary_file),crs=manifest['crs'],
        excluded_physical_ids=sorted(excluded),sources=[stamp(p) for p in files],
        note='Fresh node-ID topology')
    atomic_json(output/'physical_ids.json',physical);atomic_json(output/'filter.json',report)
    atomic_json(output/'complete.json',dict(status='complete',arcs=len(arcs),nodes=len(nodes),physical_roads=len(physical)))
    return output/'graph.bin'

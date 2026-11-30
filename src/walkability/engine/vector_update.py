"""Stable-ID native vector edits and local road/cell rasterization.

Indices are identities, never coordinate-based node merges. Unchanged road visits
are copied verbatim; cell IDs remain stable, including unreferenced tombstones.
"""
from dataclasses import dataclass
from contextlib import closing
from pathlib import Path
import json
import shutil
import sqlite3
import struct
import subprocess
import numpy as np
from .timefields import ARC, VISIT
from .configuration import atomic_json, stamp
from .native import build


@dataclass
class Vector:
    nodes: np.ndarray
    arcs: np.ndarray
    offsets: np.ndarray
    points: np.ndarray
    ids: list

    def road(self, p):
        return self.points[int(self.offsets[p]):int(self.offsets[p+1])]

    def write(self, path, physical=None):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        arcs=self.arcs if physical is None else self.arcs[np.isin(self.arcs['p'],physical)]
        lengths=np.diff(self.offsets).copy()
        if physical is not None:lengths[~np.isin(np.arange(len(self.ids)),physical)]=0
        offsets=np.r_[np.uint64(0),np.cumsum(lengths,dtype='<u8')]
        pending=path.with_suffix('.pending')
        with pending.open('wb') as f:
            f.write(struct.pack('<8I',0x57435031,len(self.nodes),len(self.ids),len(arcs),int(offsets[-1]),0,0,0))
            self.nodes.astype('<f8',copy=False).tofile(f);arcs.tofile(f);offsets.tofile(f)
            if physical is None:self.points.tofile(f)
            else:
                for p in sorted(physical):self.road(p).tofile(f)
        pending.replace(path)


def read_vector(path):
    path=Path(path)
    with path.open('rb') as f:
        raw=f.read(32)
        if len(raw)!=32:raise ValueError('Truncated native graph')
        magic,nn,nr,na,nv,*_=struct.unpack('<8I',raw)
        if magic!=0x57435031:raise ValueError('Unsupported native graph')
        nodes=np.fromfile(f,'<f8',nn*2).reshape(nn,2);arcs=np.fromfile(f,ARC,na)
        offsets=np.fromfile(f,'<u8',nr+1);points=np.fromfile(f,'<f8',nv*2).reshape(nv,2)
    identity=path.with_name('physical_ids.json')
    ids=json.loads(identity.read_text(encoding='utf-8')) if identity.exists() else [f'physical:{p}' for p in range(nr)]
    if len(ids)!=nr or any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=nr:
        raise ValueError('Invalid physical road identity table')
    v=Vector(nodes,arcs,offsets,points,ids);validate_vector(v);return v


def validate_vector(v):
    if not np.isfinite(v.nodes).all() or not np.isfinite(v.points).all():raise ValueError('Nonfinite vector coordinates')
    if len(v.offsets)!=len(v.ids)+1 or v.offsets[0]!=0 or v.offsets[-1]!=len(v.points) or np.any(v.offsets[1:]<v.offsets[:-1]):
        raise ValueError('Invalid physical geometry offsets')
    a=v.arcs
    if not len(a):raise ValueError('The edited graph has no eligible roads')
    if np.any(a['u']>=len(v.nodes)) or np.any(a['v']>=len(v.nodes)) or np.any(a['p']>=len(v.ids)) or np.any(a['forward']>1):
        raise ValueError('Invalid native arc reference')
    if not np.isfinite(a['move']).all() or not np.isfinite(a['delay']).all() or np.any(a['move']<=0) or np.any(a['delay']<0):
        raise ValueError('Arc movement must be positive; entry delay must be nonnegative')
    keys=a['p'].astype('u8')*2+a['forward']
    if len(np.unique(keys))!=len(a):raise ValueError('Duplicate physical road direction')
    lengths=np.diff(v.offsets)
    if np.any(lengths[a['p']]<2):raise ValueError('Active road has no polyline')
    u=np.where(a['forward'],a['u'],a['v']);w=np.where(a['forward'],a['v'],a['u'])
    order=np.argsort(a['p'],kind='stable');same=a['p'][order][1:]==a['p'][order][:-1]
    if np.any(same&((u[order][1:]!=u[order][:-1])|(w[order][1:]!=w[order][:-1]))):
        raise ValueError('Opposite directions disagree on physical endpoints')


def apply_edits(old, document):
    if document.get('schema_version')!=1 or set(document)-{'schema_version','dataset','nodes','roads'}:
        raise ValueError('Road edits require schema_version=1 and nodes/roads lists')
    nodes=old.nodes.copy();ids=list(old.ids);by_id={pid:p for p,pid in enumerate(ids)}
    roads={};arcs={};seen=set()
    for edit in document.get('nodes',[]):
        if set(edit)!={'index','xy'}:raise ValueError('Node edits require index and xy')
        index=edit['index'];xy=np.asarray(edit['xy'],dtype='<f8')
        if type(index) is not int or index<0 or index>len(nodes) or index in seen or xy.shape!=(2,) or not np.isfinite(xy).all():
            raise ValueError('Node indices must be unique, existing identities or consecutive appended identities')
        seen.add(index)
        if index==len(nodes):nodes=np.vstack((nodes,xy))
        else:nodes[index]=xy
    seen=set()
    for edit in document.get('roads',[]):
        if set(edit)-{'physical_id','action','from_node','to_node','points','forward','reverse'}:
            raise ValueError('Unknown road edit parameter')
        pid=edit.get('physical_id');action=edit.get('action','upsert')
        if not isinstance(pid,str) or not pid or pid in seen:raise ValueError('Road physical_id must be a unique nonempty string')
        seen.add(pid);existing=pid in by_id
        if action=='remove':
            if not existing or set(edit)-{'physical_id','action'}:raise ValueError('Removal requires an existing physical_id only')
            p=by_id[pid];roads[p]=np.empty((0,2),'<f8');arcs[p]=np.empty(0,ARC);continue
        if action!='upsert':raise ValueError('Road action must be upsert or remove')
        if not existing:
            by_id[pid]=len(ids);ids.append(pid)
        p=by_id[pid];previous=old.arcs[old.arcs['p']==p] if existing else np.empty(0,ARC)
        if len(previous):
            ref=previous[0];u=int(ref['u'] if ref['forward'] else ref['v']);w=int(ref['v'] if ref['forward'] else ref['u'])
        else:u=w=None
        u=edit.get('from_node',u);w=edit.get('to_node',w)
        if type(u) is not int or type(w) is not int or min(u,w)<0 or max(u,w)>=len(nodes):
            raise ValueError('Road endpoints require native node indices')
        xy=np.asarray(edit.get('points',old.road(p) if existing else []),dtype='<f8')
        if xy.ndim!=2 or xy.shape[1:]!=(2,) or len(xy)<2 or not np.isfinite(xy).all() or np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()<=0:
            raise ValueError('Road points require a finite nonzero metric polyline')
        if not np.allclose(xy[0],nodes[u],rtol=0,atol=1e-5) or not np.allclose(xy[-1],nodes[w],rtol=0,atol=1e-5):
            raise ValueError('Edited polyline endpoints must match their node identities')
        rows=[]
        for name,forward in (('forward',1),('reverse',0)):
            default=previous[previous['forward']==forward]
            value=edit.get(name,dict(move_s=float(default[0]['move']),delay_s=float(default[0]['delay'])) if len(default) else None)
            if value is None:continue
            if not isinstance(value,dict) or set(value)-{'move_s','delay_s'} or 'move_s' not in value:
                raise ValueError('Direction requires move_s and optional delay_s, or null to disable it')
            rows.append((u if forward else w,w if forward else u,p,forward,value['move_s'],value.get('delay_s',0)))
        if not rows:raise ValueError('Use remove to disable both road directions')
        roads[p]=xy;arcs[p]=np.asarray(rows,dtype=ARC)
    changed_nodes=np.flatnonzero(np.any(nodes[:len(old.nodes)]!=old.nodes,axis=1))
    incident=np.unique(old.arcs['p'][np.isin(old.arcs['u'],changed_nodes)|np.isin(old.arcs['v'],changed_nodes)])
    if any(int(p) not in roads for p in incident):raise ValueError('Moving a node requires edits for every incident road geometry')
    counts=np.array([len(roads[p]) if p in roads else len(old.road(p)) for p in range(len(ids))],dtype='<u8')
    offsets=np.r_[np.uint64(0),np.cumsum(counts,dtype='<u8')]
    points=np.empty((int(offsets[-1]),2),'<f8')
    for p in range(len(ids)):points[int(offsets[p]):int(offsets[p+1])]=roads[p] if p in roads else old.road(p)
    kept=old.arcs[~np.isin(old.arcs['p'],list(arcs))]
    new=Vector(nodes,np.concatenate([kept,*arcs.values()]),offsets,points,ids)
    validate_vector(new);return new


def filter_components(v, policy):
    from ..network_cleaning import short_components
    active=np.unique(v.arcs['p']);rows=[]
    lookup=np.full(len(v.ids),-1,dtype=int);lookup[v.arcs['p']]=np.arange(len(v.arcs))
    for p in active:
        a=v.arcs[lookup[p]];length=float(np.linalg.norm(np.diff(v.road(p),axis=0),axis=1).sum())
        rows.append((v.ids[p],int(a['u']),int(a['v']),length))
    groups=short_components(rows,policy['component_max_m'])
    if policy['population']=='largest':
        for i,row in enumerate(groups):row['excluded']=i>0
    excluded={p for row in groups if row['excluded'] for p in row['physical_ids']}
    if excluded:
        bad=np.array([pid in excluded for pid in v.ids]);counts=np.diff(v.offsets).copy();counts[bad]=0
        offsets=np.r_[np.uint64(0),np.cumsum(counts,dtype='<u8')]
        points=v.points[np.repeat(~bad,np.diff(v.offsets).astype(int))]
        v=Vector(v.nodes,v.arcs[~bad[v.arcs['p']]],offsets,points,v.ids)
    validate_vector(v);return v,sorted(excluded)


def differences(old,new):
    changed=[];geometry=[];tails=set();old_arcs={};new_arcs={}
    for a in old.arcs:old_arcs[(int(a['p']),int(a['forward']))]=a
    for a in new.arcs:new_arcs[(int(a['p']),int(a['forward']))]=a
    for p in range(len(new.ids)):
        geom=p>=len(old.ids) or not np.array_equal(old.road(p),new.road(p))
        different=geom
        for fw in (0,1):
            a=old_arcs.get((p,fw));b=new_arcs.get((p,fw))
            if a is None and b is None:continue
            if a is None or b is None or a.tobytes()!=b.tobytes():
                different=True
                if a is not None:tails.add(int(a['u']))
                if b is not None:tails.add(int(b['u']))
        if different:changed.append(p)
        if geom:geometry.append(p)
    old_edges={(int(a['u']),int(a['v'])) for a in old.arcs}
    additions=any((int(a['u']),int(a['v'])) not in old_edges for a in new.arcs)
    return dict(changed=changed,geometry=geometry,tails=sorted(tails),reachability_may_expand=additions)


def read_cells(path):
    path=Path(path)
    with path.open('rb') as f:
        n,o,v=struct.unpack('<3Q',f.read(24))
        centres=np.fromfile(f,'<f8',n*2).reshape(n,2);offsets=np.fromfile(f,'<u8',o);visits=np.fromfile(f,VISIT,v)
    if len(offsets)!=o or len(visits)!=v or not o or offsets[0]!=0 or offsets[-1]!=v or np.any(offsets[1:]<offsets[:-1]) or (v and np.max(visits['cell'])>=n):
        raise ValueError('Invalid road-cell inventory')
    return centres,offsets,visits


def update_cells(old_path,new,geometry,mask,output):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if not geometry:
        shutil.copyfile(old_path,output)
        # Cost-only edits and isolated appended tombstones do not change the road count.
        return dict(rasterized_roads=0,reused_roads=len(new.ids))
    delta=output.parent/'_cell_delta';delta.mkdir(exist_ok=True)
    active=set(map(int,new.arcs['p']));paint=sorted(active.intersection(geometry))
    if paint:
        new.write(delta/'graph.bin',paint)
        subprocess.run([str(build('directional_coverage')),'prepare',str(delta/'graph.bin'),str(mask),str(delta/'cells.bin'),str(delta/'origins.bin')],check=True)
        dc,do,dv=read_cells(delta/'cells.bin')
    else:dc=np.empty((0,2));do=np.zeros(len(new.ids)+1,dtype='<u8');dv=np.empty(0,VISIT)
    centres,offsets,visits=read_cells(old_path)
    keys=lambda xy:np.ascontiguousarray(np.floor(xy/10).astype('<i4')).view(np.dtype([('x','<i4'),('y','<i4')])).ravel()
    oldkeys=keys(centres);order=np.argsort(oldkeys);dk=keys(dc);pos=np.searchsorted(oldkeys[order],dk)
    hit=pos<len(order);hit[hit]=oldkeys[order[pos[hit]]]==dk[hit]
    mapping=np.empty(len(dc),'<u4');mapping[hit]=order[pos[hit]];mapping[~hit]=np.arange(len(centres),len(centres)+np.count_nonzero(~hit),dtype='<u4')
    centres=np.vstack((centres,dc[~hit]));dv['cell']=mapping[dv['cell']]
    counts=np.zeros(len(new.ids),'<u8');counts[:len(offsets)-1]=np.diff(offsets)
    counts[geometry]=np.diff(do)[geometry];merged_offsets=np.r_[np.uint64(0),np.cumsum(counts,dtype='<u8')]
    pending=output.with_suffix('.pending');changes=set(geometry)
    with pending.open('wb') as f:
        f.write(struct.pack('<3Q',len(centres),len(merged_offsets),int(merged_offsets[-1])));centres.tofile(f);merged_offsets.tofile(f)
        for p in range(len(new.ids)):
            if p in changes:dv[int(do[p]):int(do[p+1])].tofile(f)
            elif p+1<len(offsets):visits[int(offsets[p]):int(offsets[p+1])].tofile(f)
    pending.replace(output)
    return dict(rasterized_roads=len(paint),reused_roads=len(new.ids)-len(geometry),appended_cells=int(np.count_nonzero(~hit)),stable_cell_ids=True)


def export_gpkg(v,path,crs):
    """Portable native vector view with an RTree, independent of acquisition tables."""
    from pyproj import CRS
    from shapely.geometry import LineString
    path=Path(path);pending=path.with_suffix('.pending')
    if pending.exists():pending.unlink()
    epsg=CRS.from_user_input(crs).to_epsg()
    if epsg is None:raise ValueError('Vector export requires a registered EPSG CRS')
    with closing(sqlite3.connect(pending)) as db,db:
        db.executescript('''PRAGMA application_id=1196444487; PRAGMA user_version=10300;
CREATE TABLE gpkg_spatial_ref_sys(srs_name TEXT NOT NULL,srs_id INTEGER PRIMARY KEY,organization TEXT NOT NULL,organization_coordsys_id INTEGER NOT NULL,definition TEXT NOT NULL,description TEXT);
CREATE TABLE gpkg_contents(table_name TEXT PRIMARY KEY,data_type TEXT NOT NULL,identifier TEXT UNIQUE,description TEXT DEFAULT '',last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),min_x DOUBLE,min_y DOUBLE,max_x DOUBLE,max_y DOUBLE,srs_id INTEGER);
CREATE TABLE gpkg_geometry_columns(table_name TEXT NOT NULL,column_name TEXT NOT NULL,geometry_type_name TEXT NOT NULL,srs_id INTEGER NOT NULL,z INTEGER NOT NULL,m INTEGER NOT NULL,PRIMARY KEY(table_name,column_name));
CREATE TABLE gpkg_extensions(table_name TEXT,column_name TEXT,extension_name TEXT NOT NULL,definition TEXT NOT NULL,scope TEXT NOT NULL,UNIQUE(table_name,column_name,extension_name));
CREATE TABLE roads(fid INTEGER PRIMARY KEY,physical_index INTEGER UNIQUE NOT NULL,physical_id TEXT UNIQUE NOT NULL,from_node INTEGER,to_node INTEGER,forward_move_s DOUBLE,forward_delay_s DOUBLE,reverse_move_s DOUBLE,reverse_delay_s DOUBLE,geom BLOB NOT NULL);
CREATE VIRTUAL TABLE rtree_roads_geom USING rtree(id,minx,maxx,miny,maxy);''')
        for name,sid,org,definition in [('Undefined Cartesian',-1,'NONE','undefined'),('Undefined geographic',0,'NONE','undefined'),('WGS 84',4326,'EPSG',CRS.from_epsg(4326).to_wkt()),(crs,epsg,'EPSG',CRS.from_user_input(crs).to_wkt())]:
            if not db.execute('SELECT 1 FROM gpkg_spatial_ref_sys WHERE srs_id=?',(sid,)).fetchone():db.execute('INSERT INTO gpkg_spatial_ref_sys VALUES(?,?,?,?,?,NULL)',(name,sid,org,sid,definition))
        extent=[float(v.points[:,0].min()),float(v.points[:,1].min()),float(v.points[:,0].max()),float(v.points[:,1].max())]
        db.execute('INSERT INTO gpkg_contents(table_name,data_type,identifier,min_x,min_y,max_x,max_y,srs_id) VALUES(?,?,?,?,?,?,?,?)',('roads','features','roads',*extent,epsg))
        db.execute('INSERT INTO gpkg_geometry_columns VALUES(?,?,?,?,0,0)',('roads','geom','LINESTRING',epsg))
        db.execute('INSERT INTO gpkg_extensions VALUES(?,?,?,?,?)',('roads','geom','gpkg_rtree_index','http://www.geopackage.org/spec/#extension_rtree','write-only'))
        by_p={}
        for a in v.arcs:by_p.setdefault(int(a['p']),{})[int(a['forward'])]=a
        for p,directions in by_p.items():
            line=LineString(v.road(p));x0,y0,x1,y1=line.bounds
            a=next(iter(directions.values()));u=int(a['u'] if a['forward'] else a['v']);w=int(a['v'] if a['forward'] else a['u'])
            costs=[]
            for fw in (1,0):costs.extend((float(directions[fw]['move']),float(directions[fw]['delay'])) if fw in directions else (None,None))
            geom=b'GP'+bytes([0,3])+struct.pack('<i4d',epsg,x0,x1,y0,y1)+line.wkb
            db.execute('INSERT INTO roads VALUES(?,?,?,?,?,?,?,?,?,?)',(p+1,p,v.ids[p],u,w,*costs,geom))
            db.execute('INSERT INTO rtree_roads_geom VALUES(?,?,?,?,?)',(p+1,x0,x1,y0,y1))
    pending.replace(path)


def write_release(new,old_folder,output,boundary,report,excluded,changes,edit_path,crs):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);new.write(output/'graph.bin')
    atomic_json(output/'physical_ids.json',new.ids)
    boundary=Path(boundary)
    # Boundary bytes and access rules retain explicit provenance; no access rules are inferred.
    target=output/('boundary'+boundary.suffix)
    if boundary.resolve()!=target.resolve():shutil.copyfile(boundary,target)
    rule=Path(old_folder)/'access-rules.json'
    if rule.exists():shutil.copyfile(rule,output/'access-rules.json')
    export_gpkg(new,output/'roads.gpkg',crs)
    info={**report,'method':'incremental-native-vector-v1','boundary':str(target.resolve()),'crs':crs,
          'excluded_physical_ids':excluded,'sources':[stamp(edit_path),stamp(output/'graph.bin'),stamp(target)],
          'base_vector':str(Path(old_folder).resolve()),'changes':changes,
          'note':'Edited native node/physical identities; fitted analyses require a matching release.'}
    # Acquisition source guards belong to the old release, not this edited graph.
    for key in ('source_network','source_geometry','source_metric','canonical_source'):info.pop(key,None)
    if (output/'access-rules.json').exists():info['sources'].append(stamp(output/'access-rules.json'))
    atomic_json(output/'filter.json',info);atomic_json(output/'manifest.json',dict(status='complete',dataset=report['dataset'],changes=changes))
    return target

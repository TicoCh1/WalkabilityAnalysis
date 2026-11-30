"""Build auditable exclusion lists and a binary graph with stable physical IDs."""
import argparse,csv,json,sqlite3,sys,struct
from pathlib import Path
import numpy as np
from ..runtime import ROOT as BASE
from walkability.network_cleaning import short_components

ARC=np.dtype([('u','<u4'),('v','<u4'),('p','<u4'),('forward','<u4'),('move','<f8'),('delay','<f8')])

def main(city,threshold,output_root=None,population='all'):
    cfg=next(c for c in json.loads((BASE/'config/research-datasets.json').read_text(encoding='utf-8'))['datasets'] if c['id']==city)
    network=BASE/cfg['metric']/'network.sqlite';out=Path(output_root) if output_root else BASE/'outputs/network-cleaning'/city;out.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(network) as db:
        roads=db.execute('SELECT physical_id,from_id,to_id,length_m FROM edges WHERE allowed=1 GROUP BY physical_id ORDER BY physical_id').fetchall()
    components=short_components(roads,threshold)
    if population=='largest':
        for i,row in enumerate(components):row['excluded']=i>0
    elif population!='all':raise ValueError('Unknown network population')
    excluded=sorted(pid for row in components if row['excluded'] for pid in row['physical_ids'])
    stamp=lambda p:{'path':str(p.resolve()),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
    report={'method':'whole-weak-components-v1','dataset':city,'maximum_component_length_m':threshold,'population':population,
        'source_network':stamp(network),'source_geometry':stamp(BASE/cfg['geometry']),
        'source_metric':stamp(network.with_name('manifest.json')),
        'physical_roads_before':len(roads),'physical_roads_after':len(roads)-len(excluded),
        'components_before':len(components),'components_removed':sum(r['excluded'] for r in components),
        'removed_length_m':sum(r['total_length_m'] for r in components if r['excluded']),
        'excluded_physical_ids':excluded,
        'rule':'Exclude whole eligible weak components of total physical length <= threshold; retain largest component. Exact node identity, full routing buffer, no planarization, no largest-only filtering.'}
    (out/'filter.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (out/'components.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['component_id','physical_roads','nodes','total_length_m','excluded']);writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in components)
    with (out/'removed_roads.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['physical_id','component_id','component_length_m'])
        for row in components:
            if row['excluded']:
                writer.writerows((pid,row['component_id'],row['total_length_m']) for pid in row['physical_ids'])
    physical=[r[0] for r in roads] # preserve SQL/native ordering
    excluded_set=set(excluded)
    bad=np.array([pid in excluded_set for pid in physical],dtype=bool)
    from .ingestion import snapshot_graph
    source=snapshot_graph(network,BASE/cfg['geometry'],out/'_source/graph.bin')
    with source.open('rb') as f:
        header=list(struct.unpack('<8I',f.read(32)));magic,nn,np_,na,nv,*_=header
        assert magic==0x57435031 and np_==len(physical)
        nodes=np.fromfile(f,dtype='<f8',count=nn*2)
        arcs=np.fromfile(f,dtype=ARC,count=na)
        offsets=np.fromfile(f,dtype='<u8',count=np_+1)
        points=np.fromfile(f,dtype='<f8',count=nv*2).reshape(-1,2)
        old_origins=f.read()
    # Keep p indices stable to reuse the old road/pixel intersection cache and
    # exactly unchanged origin results. Removed p have no arcs and no vertices.
    kept_arcs=arcs[~bad[arcs['p']]]
    lengths=np.diff(offsets);lengths[bad]=0
    new_offsets=np.r_[np.uint64(0),np.cumsum(lengths,dtype=np.uint64)]
    keep_vertices=np.repeat(~bad,np.diff(offsets).astype(np.int64))
    header[3]=len(kept_arcs);header[4]=int(new_offsets[-1])
    with (out/'graph.bin').open('wb') as f:
        f.write(struct.pack('<8I',*header));nodes.tofile(f);kept_arcs.tofile(f);new_offsets.tofile(f);points[keep_vertices].tofile(f);f.write(old_origins)
    np.save(out/'excluded_physical_indices.npy',np.flatnonzero(bad).astype('<u4'))
    (out/'physical_ids.json').write_text(json.dumps(physical),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='excluded_physical_ids'}),flush=True)

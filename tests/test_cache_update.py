"""Incremental releases must reproduce a cold build on the edited native graph.

Run with the project's numerical environment:
    python -m unittest discover -s tests -p test_cache_update.py -v
"""
import gc
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import numpy as np
from pyproj import Transformer
from shapely.geometry import box,mapping
from shapely.ops import transform
from walkability.runtime import ROOT
from walkability.engine.configuration import load,atomic_json,stamp
from walkability.engine.vector_update import Vector,read_vector,read_cells,apply_edits
from walkability.engine.timefields import ARC,Archive
from walkability.engine.cache import prepare_build
from walkability.engine.cache_update import update,reverse_distances,source_distances
from walkability.engine.ingestion import prepare_mask
from walkability.engine.native import build
from walkability.unified import cache_input,run_stage


class IncrementalCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/'outputs').mkdir(exist_ok=True)
        cls.temp=tempfile.TemporaryDirectory(prefix='incremental-validation-',dir=ROOT/'outputs')
        cls.root=Path(cls.temp.name);vector=cls.root/'base-vector';vector.mkdir()
        nodes=[];roads=[];arcs=[];ids=[]
        def node(x,y):nodes.append([530000+x,180000+y]);return len(nodes)-1
        def road(u,v,move=None,reverse=True):
            p=len(roads);roads.append(np.asarray([nodes[u],nodes[v]],'<f8'));ids.append(f'road-{p}')
            t=float(np.linalg.norm(roads[-1][1]-roads[-1][0])/1.4 if move is None else move)
            arcs.append((u,v,p,1,t,0.))
            if reverse:arcs.append((v,u,p,0,t,0.))
            return p
        grid=[[node(x*600,y*600) for x in range(13)] for y in range(3)]
        for y in range(3):
            for x in range(13):
                if x<12:road(grid[y][x],grid[y][x+1])
                if y<2:road(grid[y][x],grid[y+1][x])
        island=[node(7300+x*100,200) for x in range(4)]
        cls.connector=road(island[0],grid[0][0],move=9000.,reverse=False)
        for u,v in zip(island,island[1:]):road(u,v)
        road(island[-1],island[0])
        # A remote independent grid proves that metadata edits do not move unrelated anchors.
        distant=[[node(22000+x*600,y*600) for x in range(3)] for y in range(3)]
        for y in range(3):
            for x in range(3):
                if x<2:road(distant[y][x],distant[y][x+1])
                if y<2:road(distant[y][x],distant[y+1][x])
        offsets=np.r_[np.uint64(0),np.cumsum([len(x) for x in roads],dtype='<u8')]
        cls.vector=Vector(np.asarray(nodes,'<f8'),np.asarray(arcs,ARC),offsets,np.vstack(roads),ids)
        cls.vector.write(vector/'graph.bin');atomic_json(vector/'physical_ids.json',ids)
        boundary=vector/'boundary.geojson'
        ll=Transformer.from_crs(27700,4326,always_xy=True)
        atomic_json(boundary,mapping(transform(ll.transform,box(529000,179000,554000,183000))))
        atomic_json(vector/'filter.json',dict(dataset='london',maximum_component_length_m=50,population='all',boundary=str(boundary),sources=[stamp(vector/'graph.bin'),stamp(boundary)]))
        cls.config=load(overrides=['execution.threads=4'])
        cls.config['cache']['boundary']=str(boundary);cls.config['cache']['path']=str(cls.root/'base-cache')
        mask=prepare_mask(boundary,'EPSG:27700',vector/'mask/mask.bin')
        subprocess.run([str(build('directional_coverage')),'prepare',str(vector/'graph.bin'),str(mask),str(vector/'cells.bin'),str(vector/'origins.bin')],check=True)
        cls.base=cls.root/'base-cache';prepare_build(cls.config,cls.base,vector/'graph.bin',vector/'cells.bin')

    @classmethod
    def tearDownClass(cls):
        gc.collect();cls.temp.cleanup()

    def edited(self,name,roads,nodes=None,base=None):
        path=self.root/(name+'.json');atomic_json(path,dict(schema_version=1,dataset='london',roads=roads,nodes=nodes or []))
        job=self.root/name;result=update(self.config,job,base or self.base,path)
        self.assertEqual(result['status'],'complete');return job,result,path

    def compare_cold(self,job,base=None):
        graph=job/'graphs/london/graph.bin';cold=job/'cold';config=json.loads(json.dumps(self.config));config['cache']['boundary']=str(job/'graphs/london/boundary.geojson')
        config['cache']['codec_seed']=str(base or self.base)
        reference=ROOT/json.loads(((base or self.base)/'preparation.json').read_text())['graph']
        fresh=job/'full-raster';fresh.mkdir()
        subprocess.run([str(build('directional_coverage')),'prepare',str(graph),str(graph.parent/'_mask/mask.bin'),str(fresh/'cells.bin'),str(fresh/'origins.bin')],check=True)
        ac,ao,av=read_cells(graph.with_name('cells.bin'));bc,bo,bv=read_cells(fresh/'cells.bin')
        for p in range(len(ao)-1):
            def normalized(c,o,v):
                visits=v[int(o[p]):int(o[p+1])]
                rows=np.column_stack((c[visits['cell']],visits['first'],visits['last']))
                return rows[np.lexsort(tuple(rows[:,k] for k in (3,2,1,0)))]
            self.assertTrue(np.array_equal(normalized(ac,ao,av),normalized(bc,bo,bv)),f'road-cell visits {p}')
        prepare_build(config,cold,graph,fresh/'cells.bin',reference_graph=reference,reference_cache=base or self.base)
        with Archive(job/'cache') as actual,Archive(cold) as expected:
            self.assertTrue(np.array_equal(actual.d['anchors'],expected.d['anchors']))
            self.assertTrue(np.array_equal(actual.d['origins'],expected.d['origins']))
            for i in range(len(actual.fields)):
                self.assertTrue(np.array_equal(actual.anchor(i),expected.anchor(i)),f'anchor {i}')
            for i in np.linspace(0,len(actual.d['origins'])-1,min(64,len(actual.d['origins'])),dtype=int):
                a=actual.query(int(i));b=expected.query(int(i))
                for x,y in zip(a,b):self.assertTrue(np.array_equal(x,y),f'query {i}')

    def test_noop_reuses_all_and_downstream_accepts_release(self):
        job,result,path=self.edited('noop',[])
        self.assertEqual(result['fields']['rebuilt_fields'],0)
        self.assertGreater(result['fields']['reused_fields'],0)
        self.assertEqual(cache_input(self.config,job),job/'cache')
        run_stage('coverage',self.config,job,[0,5])
        self.assertEqual(update(self.config,job,self.base,path)['status'],'complete')
        self.compare_cold(job)

    def test_cost_change_is_local_and_chainable(self):
        a=self.vector.arcs[self.vector.arcs['p']==0][0]
        job,result,_=self.edited('cost',[dict(physical_id='road-0',forward=dict(move_s=float(a['move'])*2,delay_s=25))])
        self.assertEqual(result['cell_update']['rasterized_roads'],0)
        self.assertGreater(result['fields']['reused_fields'],0);self.assertGreater(result['fields']['rebuilt_fields'],0)
        self.compare_cold(job)
        nextjob,_,_=self.edited('chained',[dict(physical_id='road-1',reverse=dict(move_s=800,delay_s=10))],base=job/'cache')
        self.compare_cold(nextjob,job/'cache')

    def test_geometry_change_preserves_remote_anchors_and_cell_ids(self):
        xy=self.vector.road(0);points=[xy[0].tolist(),((xy[0]+xy[-1])/2+[0,35]).tolist(),xy[-1].tolist()]
        job,result,_=self.edited('geometry',[dict(physical_id='road-0',points=points)])
        self.assertEqual(result['cell_update']['rasterized_roads'],1)
        self.assertGreater(result['fields']['reused_fields'],0)
        old,_,_=read_cells(self.base/'road-cells-10m.bin');new,_,_=read_cells(job/'graphs/london/cells.bin')
        self.assertTrue(np.array_equal(old,new[:len(old)]))
        self.compare_cold(job)
        chained,second,_=self.edited('geometry-noop',[],base=job/'cache')
        self.assertEqual(second['fields']['rebuilt_fields'],0)
        self.compare_cold(chained,job/'cache')

    def test_deletion_drops_orphan_road_slots(self):
        job,result,_=self.edited('remove',[dict(physical_id='road-0',action='remove')])
        self.assertEqual(result['cell_update']['rasterized_roads'],0)
        self.assertGreater(result['fields']['reused_fields'],0)
        self.compare_cold(job)

    def test_new_direction_updates_remote_unreachable_targets(self):
        job,result,_=self.edited('direction',[dict(physical_id=f'road-{self.connector}',reverse=dict(move_s=9000))])
        self.assertEqual(result['cell_update']['rasterized_roads'],0)
        self.assertGreater(result['fields']['reasons']['newly_reachable_targets'],0)
        self.compare_cold(job)

    def test_new_road_and_dry_run_resume(self):
        v=self.vector;p=next(a for a in v.arcs if a['p']==0);u=int(p['u']);w=int(p['v'])+1
        path=self.root/'add.json';atomic_json(path,dict(schema_version=1,roads=[dict(physical_id='new-shortcut',from_node=u,to_node=w,points=[v.nodes[u].tolist(),v.nodes[w].tolist()],forward=dict(move_s=20),reverse=dict(move_s=20))]))
        job=self.root/'addition';plan=update(self.config,job,self.base,path,dry_run=True)
        self.assertEqual(plan['status'],'planned');self.assertFalse((job/'cache/fields.pack').exists())
        result=update(self.config,job,self.base,path)
        self.assertEqual(result['cell_update']['rasterized_roads'],1);self.assertGreater(result['fields']['reused_fields'],0)
        self.compare_cold(job)

    def test_appended_node_and_new_branch(self):
        u=int(self.vector.arcs[0]['u']);index=len(self.vector.nodes);xy=self.vector.nodes[u]+[80,80]
        job,result,_=self.edited('appended-node',[dict(physical_id='new-branch',from_node=u,to_node=index,points=[self.vector.nodes[u].tolist(),xy.tolist()],forward=dict(move_s=90),reverse=dict(move_s=90))],nodes=[dict(index=index,xy=xy.tolist())])
        graph=read_vector(job/'graphs/london/graph.bin')
        self.assertTrue(np.array_equal(graph.nodes[:index],self.vector.nodes));self.assertGreater(result['fields']['reused_fields'],0)
        self.compare_cold(job)

    def test_legacy_cache_needs_no_citywide_routing_index(self):
        legacy=self.root/'legacy';shutil.copytree(self.base,legacy)
        # Absence is the original release format, rather than a corrupt bound index.
        (legacy/'field-max-times.npy').unlink()
        job,result,_=self.edited('legacy-update',[dict(physical_id='road-0',forward=dict(move_s=1000))],base=legacy)
        self.assertGreater(result['fields']['legacy_fields_decoded'],0);self.assertGreater(result['fields']['reused_fields'],0)
        self.compare_cold(job,legacy)

    def test_detour_invalidation_is_not_a_geographic_buffer(self):
        from walkability.engine.anchors import ORIGIN
        nodes=np.array([[0,0],[0,5000],[100,5000],[100,0]],'<f8')
        arcs=np.array([(0,1,0,1,5000,0),(1,0,0,0,5000,0),(1,2,1,1,100,0),(2,1,1,0,100,0),(2,3,2,1,5000,0),(3,2,2,0,5000,0)],ARC)
        v=Vector(nodes,arcs,np.array([0,2,4,6],'<u8'),nodes[[0,1,1,2,2,3]],['a','b','c'])
        origin=np.array([(0,0,0.,0.,0.,0,0)],ORIGIN)
        distance=source_distances(v,origin,reverse_distances(v,[2]))[0]
        self.assertEqual(distance,5100.);self.assertGreater(np.linalg.norm(nodes[2]),5000)
        self.assertLess(distance,10100.) # Old time to the local target exceeds the remote edit prefix.

    def test_input_guards(self):
        job,_,path=self.edited('guarded',[])
        atomic_json(path,dict(schema_version=1,roads=[dict(physical_id='road-0',forward=dict(move_s=100))]))
        with self.assertRaisesRegex(ValueError,'inputs changed'):update(self.config,job,self.base,path)
        with self.assertRaisesRegex(ValueError,'Node indices'):apply_edits(self.vector,dict(schema_version=1,nodes=[dict(index=999999,xy=[0,0])]))

    def test_interrupted_batch_and_uncommitted_tail_resume(self):
        from unittest.mock import patch
        from walkability.engine import cache_build
        path=self.root/'interrupted.json';atomic_json(path,dict(schema_version=1,roads=[dict(physical_id='road-0',forward=dict(move_s=1000))]))
        job=self.root/'interrupted';headers=0;original=cache_build.read_exact
        def interrupted(stream,n):
            nonlocal headers
            if n==28:
                headers+=1
                if headers==65:raise RuntimeError('Simulated native interruption')
            return original(stream,n)
        with patch.object(cache_build,'read_exact',interrupted):
            with self.assertRaisesRegex(RuntimeError,'Simulated native interruption'):update(self.config,job,self.base,path)
        checkpoint=json.loads((job/'cache/checkpoint.json').read_text())
        with (job/'cache/fields.pack').open('ab') as f:f.write(b'uncommitted tail')
        index=np.load(job/'cache/fields.npy',mmap_mode='r+');missing=np.flatnonzero(index['chunk']<0)
        index[missing[0]]=(checkpoint['chunks'],0);index.flush();del index
        result=update(self.config,job,self.base,path)
        self.assertEqual(result['status'],'complete');self.compare_cold(job)


if __name__=='__main__':unittest.main()

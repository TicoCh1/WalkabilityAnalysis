"""Single entrypoint for graph, compressed fields, analyses and presentation."""
from pathlib import Path
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from .runtime import ROOT
from .engine.configuration import load,dataset,own,atomic_json,stamp

STAGES=('osm','graph','cache','coverage','features','fit','maps','terrain','geotiff')

def validate_graph_sources(config,report):
    if 'source_network' in report:
        cfg=dataset(config['dataset'])
        protected=[(report['source_network'],ROOT/cfg['metric']/'network.sqlite'),(report['source_geometry'],ROOT/cfg['geometry'])]
        metric=report.get('source_metric')
        if metric is None:
            metric=json.loads((ROOT/'config/registered-snapshots.json').read_text())['metric_manifests'][config['dataset']]
        protected.append((metric,ROOT/cfg['metric']/'manifest.json'))
    else:protected=[(s,ROOT/s['path']) for s in report.get('sources',[])]
    for expected,path in protected:
        current=path.stat()
        if (ROOT/expected['path']).resolve()!=path.resolve() or current.st_size!=expected.get('bytes',expected.get('size')) or current.st_mtime_ns!=expected['mtime_ns']:
            raise ValueError('Graph source snapshot changed; rebuild in a new job directory: '+str(path))

def graph_inputs(config,output,require_mask=False):
    city=config['dataset'];cfg=dataset(city);rebuilt=output/'graphs'/city
    base=ROOT/cfg.get('native_graph_dir','outputs/network-cleaning/'+city)
    selected=rebuilt if (rebuilt/'graph.bin').exists() else base
    report=json.loads((selected/'filter.json').read_text())
    validate_graph_sources(config,report)
    if report['maximum_component_length_m']!=config['graph']['component_max_m'] or report.get('population','all')!=config['graph']['population']:
        raise ValueError('Selected graph policy differs; run the graph stage for this configuration')
    mask=selected/'mask.bin' if (selected/'mask.bin').exists() else output/'_inputs'/city/'mask'/'mask.bin'
    if require_mask and not mask.exists():
        from .engine.ingestion import prepare_mask
        boundary=ROOT/(report.get('boundary') or cfg['boundary'])
        prepare_mask(boundary,cfg['crs'],mask)
    cells=selected/'cells.bin'
    if not cells.exists() and selected==base and cfg.get('native_cells'):
        cells=ROOT/cfg['native_cells']
    if require_mask and not cells.exists():
        from .engine.native import build
        cells=output/'_inputs'/city/'cells.bin'
        cells.parent.mkdir(parents=True,exist_ok=True)
        own(cells.parent/'cells-contract',config['graph'],[selected/'graph.bin',mask])
        if not cells.exists():subprocess.run([str(build('directional_coverage')),'prepare',str(selected/'graph.bin'),str(mask),str(cells),str(cells.with_name('road-origins.bin'))],check=True)
    elif not cells.exists() and not cfg.get('native_graph_dir'):cells=base/'cells.bin'
    return selected/'graph.bin',cells,mask,selected/'filter.json'

def cache_input(config,output):
    rebuilt=output/'cache';candidate=rebuilt if (rebuilt/'manifest.json').exists() else ROOT/config['cache']['path']
    info=json.loads((candidate/'preparation.json').read_text())
    status=json.loads((candidate/'manifest.json').read_text())
    if status.get('status')!='complete' or status.get('verification')!='passed':raise ValueError('Cache is incomplete or unverified')
    if info['dataset']!=config['dataset']:raise ValueError('Cache dataset mismatch; build the selected city cache first')
    if info['spacing_m']!=config['cache']['anchor_spacing_m']:raise ValueError('Anchor spacing changed; build a new cache')
    graph=ROOT/info['graph'];report=json.loads(graph.with_name('filter.json').read_text())
    validate_graph_sources(config,report)
    selected=output/'graphs'/config['dataset']/'graph.bin'
    if selected.exists() and selected.resolve()!=graph.resolve():raise ValueError('Cache belongs to another graph release; rebuild it')
    for source in info['sources']:
        path=ROOT/source['path'];current=path.stat()
        if current.st_size!=source['bytes'] or current.st_mtime_ns!=source['mtime_ns']:raise ValueError('Cache source changed: '+str(path))
    if config['cache']['boundary']:
        requested=(ROOT/config['cache']['boundary']).resolve()
        accepted=[(ROOT/info.get('boundary','')).resolve()]
        if info.get('incremental_base_boundary'):accepted.append((ROOT/info['incremental_base_boundary']).resolve())
        if requested not in accepted:raise ValueError('Cache origin boundary changed; rebuild it')
    if report['maximum_component_length_m']!=config['graph']['component_max_m'] or report.get('population','all')!=config['graph']['population']:
        raise ValueError('Cached fields use a different network filter; build a new cache before reusing it')
    return candidate

def run_stage(name,config,output,indices=None):
    started=time.perf_counter();result=None
    if name=='graph':
        from .engine.network import main
        cfg=dataset(config['dataset']);folder=output/'graphs'/config['dataset']
        if (output/'osm/dataset.json').exists():
            from .engine.ingestion import graph as ingest_graph
            source=json.loads((output/'osm/ingestion.json').read_text())
            ingest_graph(output/'osm',source['boundary'],folder,config['dataset'],config['graph'])
            result=dict(graph=str(folder/'graph.bin'),source='canonical-osm')
        else:
            try:
                graph,*_=graph_inputs(config,output)
                reused=True
            except (FileNotFoundError,ValueError):
                own(folder,config['graph'],[ROOT/cfg['metric']/'network.sqlite',ROOT/cfg['geometry'],ROOT/cfg['metric']/'manifest.json'])
                if not (folder/'graph.bin').exists():main(config['dataset'],config['graph']['component_max_m'],folder,config['graph']['population'])
                validate_graph_sources(config,json.loads((folder/'filter.json').read_text()))
                graph=folder/'graph.bin'
                reused=False
            result=dict(graph=str(graph),source='registered metric/geometry snapshot',reused=reused)
    elif name=='cache':
        from .engine.cache import prepare_build
        from .engine.native import build
        if not config['cache']['rebuild']:
            try:
                selected=cache_input(config,output)
                result=dict(cache=str(selected),reused=True)
            except (FileNotFoundError,ValueError):pass
        graph,cells,mask,_=graph_inputs(config,output)
        # Cell geometry must match a changed filter, so materialize it once alongside the new graph.
        local=graph.parent/'cells.bin'
        if result is None and not local.exists():
            _,local,mask,_=graph_inputs(config,output,require_mask=True)
        if result is None:
            from copy import deepcopy
            effective=deepcopy(config);report=json.loads(graph.with_name('filter.json').read_text())
            if not effective['cache']['boundary'] and report.get('boundary'):effective['cache']['boundary']=report['boundary']
            result=prepare_build(effective,output/'cache',graph,local)
    elif name=='coverage':
        from .engine.coverage import run_cached,run_exact
        if config['coverage']['backend']=='cache':result=run_cached(config,output/'coverage',indices,cache_input(config,output))
        else:
            graph,cells,mask,_=graph_inputs(config,output,require_mask=True)
            result=run_exact(config,output/'coverage',graph,cells,mask,indices)
    elif name=='features':
        from .engine.features import run
        selected=cache_input(config,output);baseline=load()
        if not (output/'features/dataset.json').exists() and indices is None and not config['features']['rebuild'] and config['dataset']=='london' and config['features']==baseline['features'] and config['graph']==baseline['graph'] and selected.resolve()==(ROOT/baseline['cache']['path']).resolve():
            from .engine.manifold.common import validate_dataset
            source=ROOT/'outputs/runpod-ulez-pca512-20261001/input'
            if (source/'dataset.json').exists():
                metadata=validate_dataset(source)
                own(output/'feature-reference',dict(features=config['features'],graph=config['graph']),[source/n for n in ('dataset.json','features.npy','origins.npz')])
                result=dict(reused=True,dataset=str(source),points=metadata['points'],dimensions=metadata['dimensions'])
        if result is None:result=run(config,output/'features',selected,indices)
    elif name=='fit':
        from .engine.fitting import run
        source=output/'features'
        if not (source/'dataset.json').exists():
            default=load()
            if config['features']!=default['features'] or config['graph']!=default['graph'] or config['dataset']!='london':
                raise ValueError('Changed feature/network policy requires the features stage first')
            if cache_input(config,output).resolve()!=(ROOT/default['cache']['path']).resolve():
                raise ValueError('Changed timefield release requires the features stage first')
            source=ROOT/'outputs/runpod-ulez-pca512-20261001/input'
            if (output/'feature-reference/owner.json').exists():
                own(output/'feature-reference',dict(features=config['features'],graph=config['graph']),[source/n for n in ('dataset.json','features.npy','origins.npz')])
        result=run(config,source,output/'fits')
    elif name=='maps':
        from .engine.manifold.analysis import render
        from .engine.manifold.options import DEFAULTS
        fits=output/'fits';info=json.loads((fits/'manifest.json').read_text())
        if info.get('status')!='complete':raise ValueError('Maps require a completed fit')
        if info.get('cpu_fallback'):fits=Path(info['cpu_fallback'])
        source=Path(info['source_dataset']);policy={**DEFAULTS,**info['fit'],**info['fit']['options']}
        policy['epsg']=int(dataset(config['dataset'])['crs'].split(':')[-1])
        own(fits/'map-contract',dict(fit=config['fit'],epsg=policy['epsg']),[source/'dataset.json',source/'origins.npz',fits/'pca-model.npz'])
        render(source,fits,policy)
        result=json.loads((fits/'maps.json').read_text())
    elif name=='terrain':
        from .engine.terrain import run
        from copy import deepcopy
        effective=deepcopy(config)
        if not effective['terrain']['boundary']:
            graph,*_=graph_inputs(config,output)
            effective['terrain']['boundary']=json.loads(graph.with_name('filter.json').read_text()).get('boundary')
        result=run(effective,output/'coverage',output/'terrain')
    elif name=='geotiff':
        env={**os.environ,'PYTHONPATH':str(ROOT/'src')+os.pathsep+os.environ.get('PYTHONPATH','')}
        subprocess.run([r'C:/Program Files/QGIS 3.40.11/bin/python-qgis-ltr.bat',str(ROOT/'src/walkability/engine/gdal_worker.py'),'terrain',
            str(output/'terrain'),str(output/'geotiff')],env=env,check=True)
        result=dict(files=[str(output/'geotiff'/n) for n in ('height.tif','normals.tif','validity.tif')])
    elif name=='osm':
        raise ValueError('Use the osm command with --source and --boundary to ingest a new snapshot')
    record=dict(stage=name,status='complete',seconds=time.perf_counter()-started,result=result)
    atomic_json(output/'stages'/(name+'.json'),record);return record

def doctor(config):
    cfg=dataset(config['dataset']);native_only=bool(cfg.get('native_graph_dir'))
    if native_only:
        vector=ROOT/cfg['native_graph_dir'];cache=ROOT/config['cache']['path']
        paths=[vector/'graph.bin',vector/'filter.json',ROOT/cfg['boundary']]
        paths.append(ROOT/cfg['native_cells'] if cfg.get('native_cells') else vector/'cells.bin')
        paths.extend(cache/name for name in ('manifest.json','preparation.json','lookup.npz','codec.json','model.u16.zst',
            'mask.bin.gz','fields.npy','chunks.npy','fields.pack'))
    else:
        paths=[ROOT/cfg[k] for k in ('geometry','boundary')]
        paths.extend([ROOT/cfg['metric']/'network.sqlite',ROOT/config['cache']['codec_seed']/'codec.json',ROOT/config['cache']['codec_seed']/'model.u16.zst'])
    missing=[str(p) for p in paths if not p.is_file()]
    result=dict(ready=not missing,missing=missing,python=sys.executable,root=str(ROOT),
        preserved_codec='10m/3km format-2 signed254 residual + independent rANS + uint32 overflow + aliases',
        routing='C++ production; Python independent reference',coverage=config['coverage'],
        backend_note='CPU is available independently of CUDA; auto dispatch checks job size and GPU memory, and allocation failures can fall back to CPU')
    if native_only:
        if (cache/'manifest.json').is_file():
            try:
                manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
                result.update(cache_status=manifest.get('status'),cache_verification=manifest.get('verification'))
                result['ready']=result['ready'] and manifest.get('status')=='complete' and manifest.get('verification')=='passed'
            except (ValueError,OSError) as exc:
                result.update(ready=False,cache_manifest_error=str(exc))
    return result

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=(*STAGES,'plan','doctor','build-native','serve','run','update-cache'))
    parser.add_argument('--config',type=Path);parser.add_argument('--profile',default='atlas')
    parser.add_argument('--set',action='append',default=[],metavar='SECTION.KEY=JSON')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/pipeline/london/default')
    parser.add_argument('--indices',help='Comma-separated archive origin indices; omit for full population')
    parser.add_argument('--stages',default='graph,cache,coverage,features,fit,maps,terrain,geotiff')
    parser.add_argument('--port',type=int,default=8780)
    parser.add_argument('--source',type=Path);parser.add_argument('--boundary',type=Path)
    parser.add_argument('--base-cache',type=Path,help='Verified format-2 release to update; defaults to cache.path')
    parser.add_argument('--road-edits',type=Path,help='Stable-ID metric road edit JSON for update-cache')
    parser.add_argument('--dry-run',action='store_true',help='Prepare vector/cell indices and report affected fields without routing them')
    args=parser.parse_args(argv)
    try:
        config=load(args.config,args.profile,args.set);output=args.output.resolve()
        os.environ['WALKABILITY_ROUTING_BACKEND']=config['execution']['router']
        indices=[int(v) for v in args.indices.split(',')] if args.indices else None
        if args.command=='update-cache':
            if not args.road_edits:raise ValueError('update-cache requires --road-edits FILE')
            if indices is not None:raise ValueError('An incremental release must cover every affected field; --indices is not supported')
            from .engine.cache_update import update
            result=update(config,output,args.base_cache or ROOT/config['cache']['path'],args.road_edits,args.dry_run)
            print(json.dumps(result,indent=2));return 0
        if args.dry_run or args.road_edits or args.base_cache:raise ValueError('--dry-run/--road-edits/--base-cache require update-cache')
        if args.command=='plan':
            print(json.dumps(dict(pipeline='unified-walkability-v1',configuration=config,output=str(output),
                stages=args.stages.split(','),indices=indices,
                cache_coverage_note='Road origins only. Quantization and missing strips remain explicit; use exact/snap for independent land origins.'),indent=2));return 0
        if args.command=='doctor':
            result=doctor(config);print(json.dumps(result,indent=2));return 0 if result['ready'] else 2
        if args.command=='build-native':
            from .engine.native import build
            print(json.dumps({name:str(build(name)) for name in ('context_rans','route','directional_coverage','context_fields','polar_border_truth')},indent=2));return 0
        if args.command=='serve':
            # The selected saved Atlas fits have immutable identities. Other fitted populations
            # must explicitly register a new presentation release rather than borrowing its maps.
            baseline=load()
            if config['features']!=baseline['features'] or config['graph']!=baseline['graph'] or config['dataset']!='london' or config['cache']['path']!=baseline['cache']['path'] or config['cache']['anchor_spacing_m']!=baseline['cache']['anchor_spacing_m']:
                raise ValueError('The saved Atlas requires its registered feature/population contract')
            from .engine.atlas import main as serve
            sys.argv=[sys.argv[0],'--port',str(args.port)];serve();return 0
        if args.command=='osm':
            if output==ROOT or not output.is_relative_to(ROOT):raise ValueError('Job output must be a separate directory inside the workspace')
            if not args.source or not args.boundary:raise ValueError('OSM ingestion requires --source and --boundary')
            from .osm import build_osm
            from .study_service import read_boundary
            from pyproj import Transformer
            from shapely.geometry import Point
            cfg=dataset(config['dataset']);boundary=read_boundary(args.boundary,cfg['crs'])
            project=Transformer.from_crs(4326,cfg['crs'],always_xy=True)
            result=build_osm(args.source,output/'osm',project.transform,lambda x,y:boundary.covers(Point(x,y)),city_id=config['dataset'],crs=cfg['crs'],boundary_name=config['dataset'])
            atomic_json(output/'osm/ingestion.json',dict(source=str(args.source.resolve()),boundary=str(args.boundary.resolve()),dataset=config['dataset']))
            print(json.dumps(result,indent=2));return 0
        stages=args.stages.split(',') if args.command=='run' else [args.command]
        if set(stages)-set(STAGES):raise ValueError('Unknown stage')
        if any(not p for p in stages):raise ValueError('Empty stage list')
        if output==ROOT or not output.is_relative_to(ROOT):raise ValueError('Job output must be a separate directory inside the workspace')
        if not config['execution']['resume'] and (output/'owner.json').exists():raise ValueError('Resume is disabled; choose a new output directory')
        own(output,dict(config=config,indices=indices),[])
        from .engine.manifold.common import writer_lock
        with writer_lock(output/'pipeline.lock'):
            for name in stages:
                record=run_stage(name,config,output,indices)
                print(json.dumps({k:record[k] for k in ('stage','status','seconds')})+' -> '+str(output/'stages'/(name+'.json')),flush=True)
        return 0
    except (ValueError,FileNotFoundError,RuntimeError,subprocess.CalledProcessError) as exc:
        print(str(exc),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())

"""Explicit, validated policies and exact parameter ownership; no implicit latest files."""
from copy import deepcopy
import json
import math
from pathlib import Path
from ..runtime import ROOT

def merge(target,source):
    for key,value in source.items():
        if isinstance(value,dict) and isinstance(target.get(key),dict):merge(target[key],value)
        else:target[key]=deepcopy(value)
    return target

def load(path=None,profile='atlas',overrides=()):
    template=json.loads((ROOT/'config/pipeline.json').read_text(encoding='utf-8'))
    profiles=template.pop('profiles');config=deepcopy(template)
    if path:
        supplied=json.loads(Path(path).read_text(encoding='utf-8'))
        unknown=set(supplied)-set(config)
        if unknown:raise ValueError('Unknown sections: '+str(sorted(unknown)))
        merge(config,supplied)
    if profile not in profiles:raise ValueError('Unknown profile: '+profile)
    merge(config,profiles[profile])
    for item in overrides:
        key,separator,raw=item.partition('=')
        if not separator:raise ValueError('Use --set section.parameter=value')
        keys=key.split('.');node=config
        for part in keys[:-1]:
            if part not in node or not isinstance(node[part],dict):raise ValueError('Unknown parameter: '+key)
            node=node[part]
        if keys[-1] not in node and not (len(keys)>2 and keys[1]=='options'):raise ValueError('Unknown parameter: '+key)
        try:value=json.loads(raw)
        except json.JSONDecodeError:value=raw
        node[keys[-1]]=value
    for section,value in config.items():
        if isinstance(value,dict) and section!='profiles':
            unknown=set(value)-set(template[section])
            if unknown:raise ValueError('Unknown '+section+' parameters: '+str(sorted(unknown)))
    validate(config)
    return config

def validate(c):
    def choice(section,key,values):
        if c[section][key] not in values:raise ValueError(section+'.'+key+' must be one of '+str(values))
    def positive(section,key,zero=False):
        v=c[section][key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or (v<0 if zero else v<=0):
            raise ValueError(section+'.'+key+' must be finite and '+('nonnegative' if zero else 'positive'))
    if c['schema_version']!=1:raise ValueError('Unsupported pipeline schema')
    dataset(c['dataset'])
    positive('graph','component_max_m',True);choice('graph','population',('all','largest'))
    if c['cache']['pixel_m']!=10 or c['cache']['window_m']!=3000:
        raise ValueError('The preserved format-2 codec requires 10 m / 3000 m; build a distinct codec version to change this contract')
    for key in ('anchor_spacing_m','limit_bytes'):positive('cache',key)
    choice('coverage','backend',('cache','exact'));choice('coverage','origins',('road10','snap'))
    for key in ('snap_m','horizon_s','radius_m'):positive('coverage',key)
    if c['coverage']['radius_m']>1490 and c['coverage']['backend']=='cache':
        raise ValueError('Coverage circle exceeds the nominal cached time window')
    if c['coverage']['backend']=='cache' and c['coverage']['origins']!='road10':
        raise ValueError('The existing cache has road10 origins; use exact for independent snapped land cells')
    choice('features','descriptor',('fourier-magnitude','fourier-complex','polar','cartesian-time','cartesian-affinity'))
    choice('features','population',('atlas','all','boundary'));choice('features','border',('exact','retained'))
    for key in ('radius_m','rings','sectors','quadrature_m','decay_s'):positive('features',key)
    for key in ('rings','sectors'):
        if int(c['features'][key])!=c['features'][key]:raise ValueError('Integer '+key+' required')
    if c['features']['sectors']<4 or c['features']['radius_m']>1500 or c['features']['radius_m']%10:
        raise ValueError('Feature radius must fit 3 km and use whole 10 m cells; at least four sectors required')
    q=c['features']['quadrature_m']
    if int(10/q)!=10/q:raise ValueError('quadrature_m must divide a 10 m cell')
    if not c['features']['channels'] or set(c['features']['channels'])-{'affinity','density'}:raise ValueError('Invalid feature channels')
    choice('execution','router',('cpp','reference'))
    choice('fit','backend',('cpu','gpu','auto'));choice('fit','normalization',('row-l2','raw'))
    choice('fit','knn_backend',('auto','numpy','cupy','faiss-cpu','faiss-gpu','faiss-hnsw','cuvs'))
    if c['fit']['backend']=='cpu' and c['fit']['knn_backend'] in ('cupy','faiss-gpu','cuvs'):
        raise ValueError('Pure CPU requires auto/numpy/faiss-cpu/faiss-hnsw neighbors')
    if set(c['fit']['methods'])-{'pca','tsne','phate','localmap','pacmap','diffusion','kmeans','isomap','lle','umap','mds'}:
        raise ValueError('Unknown manifold method')
    for key in ('pca_dimensions','pca_batch','neighbors','perplexity','tsne_iterations','landmarks','clusters'):positive('fit',key)
    for key in ('threads','feature_workers','coverage_workers','batch'):positive('execution',key)
    if 'tsne' in c['fit']['methods'] and c['fit']['tsne_iterations']<251:raise ValueError('t-SNE requires iterations beyond its 250-step warmup')
    if c['execution']['threads']>16:raise ValueError('Native kernels currently support at most 16 threads')
    choice('terrain','fade_domain',('boundary','samples'))
    choice('terrain','frame',('data','explicit'))
    bounds=c['terrain']['bounds']
    if c['terrain']['frame']=='explicit':
        if not isinstance(bounds,list) or len(bounds)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) or v%10 for v in bounds):
            raise ValueError('Explicit terrain bounds require four finite 10 m-aligned coordinates')
        if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:raise ValueError('Terrain bounds must have positive area')
    elif bounds is not None:raise ValueError('Use terrain.frame=explicit with terrain.bounds')
    choice('terrain','transform',('sqrt','linear','log'));choice('terrain','fill',('strict','harmonic','integrated','edited'))
    choice('terrain','normal',('unit-vector','normal2d','height-gradient'))
    choice('terrain','integration_rule',('uniform-direction','weighted-normal'))
    positive('terrain','integration_smooth');positive('terrain','integration_slope_scale')
    for key in ('maximum_percent','integration_screen','integration_tolerance','integration_iterations'):positive('terrain',key)
    positive('terrain','fade_m',True)
    if c['terrain']['fill']=='edited' and not c['terrain']['edited_height']:raise ValueError('Edited terrain requires edited_height')
    for section,keys in {
        'cache':['anchor_spacing_m','limit_bytes'], 'fit':['pca_dimensions','pca_batch','neighbors','tsne_iterations','landmarks','clusters','seed'],
        'execution':['threads','feature_workers','coverage_workers','batch'], 'terrain':['integration_iterations']}.items():
        for key in keys:
            if type(c[section][key]) is not int:raise ValueError(section+'.'+key+' must be an integer')
    for section,keys in {'cache':['rebuild'],'execution':['resume'],'features':['main_component_only','area_weights','hermitian_weights','rebuild'],'fit':['whiten','cpu_fallback']}.items():
        for key in keys:
            if type(c[section][key]) is not bool:raise ValueError(section+'.'+key+' must be boolean')
    if type(c['fit']['cpu_below_points']) is not int or c['fit']['cpu_below_points']<0:raise ValueError('Invalid CPU population threshold')
    if not 0<c['fit']['gpu_memory_fraction']<=1:raise ValueError('GPU memory fraction must be in (0,1]')
    positive('fit','gpu_scratch_bytes',True)
    if not isinstance(c['fit']['options'],dict):raise ValueError('fit.options must be an object')
    from .manifold.options import DEFAULTS
    unknown=set(c['fit']['options'])-set(DEFAULTS)
    if unknown:raise ValueError('Unknown fit options: '+str(sorted(unknown)))
    duplicated=set(c['fit']['options']) & (set(c['fit']) | {'threads'})
    if duplicated:raise ValueError('Set top-level fit/execution parameters directly, not in fit.options: '+str(sorted(duplicated)))
    options={**DEFAULTS,**c['fit'],**c['fit']['options']}
    for key in ('localmap_resample_every','localmap_attempts','localmap_pca_dimensions','optimizer_checkpoint_iterations','pair_batch','gradient_pair_batch','hnsw_m','hnsw_construction','hnsw_search','hnsw_build_threads'):
        if type(options[key]) is not int or options[key]<1:raise ValueError('Invalid fit option: '+key)
    for key in ('learning_rate','localmap_threshold','localmap_coefficient','mid_neighbor_ratio','far_pair_ratio'):
        if not isinstance(options[key],(int,float)) or not math.isfinite(options[key]) or options[key]<=0:raise ValueError('Invalid fit option: '+key)
    if len(options['pacmap_iterations'])!=3 or any(type(x) is not int or x<1 for x in options['pacmap_iterations']):raise ValueError('Three positive integer PaCMAP phases required')
    if not 0<options['hnsw_min_recall']<=1:raise ValueError('HNSW minimum recall must be in (0,1]')

def dataset(city):
    rows=json.loads((ROOT/'config/research-datasets.json').read_text(encoding='utf-8'))['datasets']
    selected=next((x for x in rows if x['id']==city),None)
    if selected is None:raise ValueError('Unregistered dataset: '+str(city))
    return deepcopy(selected)

def stamp(path):
    path=Path(path).resolve();st=path.stat()
    return dict(path=str(path),bytes=st.st_size,mtime_ns=st.st_mtime_ns)

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');pending.replace(path)

def own(folder,parameters,sources):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    record=dict(parameters=parameters,sources={str(p):stamp(p) for p in sources})
    path=folder/'owner.json'
    if path.exists() and json.loads(path.read_text())!=record:raise ValueError('Parameters or inputs changed; use a NEW output directory: '+str(folder))
    atomic_json(path,record)
    return record

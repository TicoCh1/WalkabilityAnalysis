"""Parameterized preparation/build/validation preserving the verified format-2 codec."""
from pathlib import Path
import json
import time
import struct
import subprocess
import numpy as np
from .configuration import own,atomic_json,dataset
from .timefields import Archive
from .native import build
from ..runtime import ROOT

def prepare_build(config,output,graph,cells,prepare_only=False,field_ids=None,sample_indices=None,reference_graph=None,reference_cache=None):
    from . import cache_prepare as prep,cache_build as worker
    output=Path(output);cfg=dataset(config['dataset']);seed=ROOT/config['cache']['codec_seed']
    boundary=ROOT/(config['cache']['boundary'] or cfg['boundary'])
    reference_cumulative=Path(reference_cache)/'geometry-cumulative.npy' if reference_cache else None
    if reference_cumulative is not None and not reference_cumulative.exists():reference_cumulative=None
    own(output,dict(cache=config['cache'],graph=config['graph'],dataset=config['dataset']),
        [graph,cells,boundary,seed/'codec.json',seed/'model.u16.zst',*([reference_graph] if reference_graph else []),*([reference_cumulative] if reference_cumulative else [])])
    prep.OUT=output;prep.CAP=config['cache']['limit_bytes'];prep.GRAPH=Path(graph);prep.CELLS=Path(cells)
    prep.CITY=config['dataset'];prep.CRS=cfg['crs'];prep.BOUNDARY=boundary;prep.SPACING=config['cache']['anchor_spacing_m']
    prep.REFERENCE_GRAPH=reference_graph
    prep.REFERENCE_CUMULATIVE=reference_cumulative
    prep.main()
    if prepare_only:return json.loads((output/'preparation.json').read_text())
    worker.OUT=output;worker.CAP=prep.CAP;worker.GRAPH=Path(graph);worker.CODEC_SEED=seed
    worker.WORKER=build('context_fields');worker.THREADS=config['execution']['threads'];worker.main()
    info=json.loads((output/'manifest.json').read_text())
    if info['status']=='validating':return validate(output,field_ids,sample_indices)
    return info

def validate(folder,field_ids=None,sample_indices=None):
    """Full storage roundtrip; sample numerical replay against original source is separate."""
    folder=Path(folder);started=time.perf_counter();fields=streams=0
    with Archive(folder,allow_building=True) as a:
        expected=len(a.fields)-len(a.aliases)
        present=a.fields['chunk']>=0
        if np.count_nonzero(present)!=expected or any(not present[i] and i not in a.aliases for i in range(len(present))):
            raise ValueError('Missing non-alias field')
        selected=range(len(a.fields)) if field_ids is None else sorted(set(map(int,field_ids)))
        for aid in selected:
            entry=a.fields[aid]
            if entry['chunk']<0:
                if aid not in a.aliases:raise ValueError('Missing non-alias field')
                continue
            stored,left,bottom,n,nf,extra,stream=a.chunk(int(entry['chunk']))[int(entry['record'])]
            if stored!=aid:raise ValueError('Anchor ID mismatch')
            lens=np.array([n],dtype='<u4');raw=a.native.decode(a.model,stream,lens)
            if a.native.encode(a.model,bytes(raw),lens)!=stream:raise ValueError('rANS roundtrip mismatch')
            grid=a.full_anchor(aid)
            if np.isfinite(grid).sum()!=nf:raise ValueError('Finite count mismatch')
            fields+=1;streams+=len(stream)
        if field_ids is None and fields!=expected:raise ValueError('Field count mismatch')
        # Fresh exact fields include one-way/interior costs; compare only retained support.
        from .polar_baseline import read_exact
        ids=np.linspace(0,len(a.d['origins'])-1,min(32,len(a.d['origins'])),dtype=int)
        if sample_indices is not None:ids=np.unique(np.r_[ids,np.asarray(sample_indices,dtype=int)])
        proc=subprocess.Popen([str(build('polar_border_truth')),str(a.d['graph']),str(a.d['cells']),'300','10','time','300'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        try:
            proc.stdin.write(struct.pack('<I',len(ids)));proc.stdin.write(a.d['origins'][ids].tobytes())
            proc.stdin.write(np.zeros((len(ids),4),dtype='<i4').tobytes());proc.stdin.close()
            levels=np.asarray(a.cfg['levels_s']);edges=np.asarray(a.cfg['edges_s'])
            bound=max(float(np.max(np.abs(levels-edges[:-1]))),float(np.max(np.abs(levels-edges[1:]))),.5)+1e-5
            absolute_sum=0.;pixels=0;maximum=0.
            for i in ids:
                truth=np.frombuffer(read_exact(proc.stdout,300*300*8),'<f8').reshape(300,300)
                grid,lo,hi,requested=a.query(int(i))
                if np.any(hi<=lo):
                    if grid.shape!=(0,0):raise ValueError('Invalid empty window intersection')
                    continue
                if grid.shape!=tuple((hi-lo)[::-1]) or np.isnan(grid).any() or (grid[np.isfinite(grid)]<0).any():
                    raise ValueError('Invalid reconstructed timefield')
                exact=truth[lo[1]-requested[1]:hi[1]-requested[1],lo[0]-requested[0]:hi[0]-requested[0]]
                if not np.array_equal(np.isfinite(exact),np.isfinite(grid)):raise ValueError('Exact reachable support mismatch')
                error=np.abs(exact[np.isfinite(exact)]-grid[np.isfinite(grid)])
                if error.size:
                    maximum=max(maximum,float(error.max()));absolute_sum+=float(error.sum());pixels+=len(error)
                    if error.max()>bound:raise ValueError('Residual quantization bound exceeded')
            read_exact(proc.stdout,36)
            if proc.wait()!=0:raise RuntimeError('Exact validation worker failed')
        finally:
            if proc.poll() is None:proc.kill()
            proc.wait()
            for stream_handle in (proc.stdin,proc.stdout):
                if stream_handle and not stream_handle.closed:stream_handle.close()
        manifest=dict(a.manifest)
    record=dict(passed=True,fields=fields,ans_bytes=streams,all_ans_streams_reencoded_identically=True,
        inherited_verified_fields=expected-fields if field_ids is not None else 0,
        query_samples=len(ids),exact_reachable_pixels=pixels,mae_s=absolute_sum/max(pixels,1),max_error_s=maximum,
        theoretical_codebook_bound_s=bound,seconds=time.perf_counter()-started,
        scope=('Exhaustive storage' if field_ids is None else 'Changed-field storage; unchanged streams inherited from verified base')+' and fresh sampled exact routing; not a citywide error guarantee')
    atomic_json(folder/'storage-validation.json',record)
    manifest.update(status='complete',verification='passed',storage_validation=record)
    atomic_json(folder/'manifest.json',manifest);return manifest

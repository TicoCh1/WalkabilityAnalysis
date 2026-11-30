"""Resumable London exact-routing compact-residual rANS cache, hard 10 GB guard."""
import gc
import gzip
import json
import struct
import subprocess
import time
import numpy as np
import zstandard as zstd
from .cache_prepare import OUT,CAP,ROOT,GRAPH,SizeLimit,usage,write_checked,write_json
CODEC_SEED=ROOT/'outputs/anchor-cache/london/10m-200m-residual254-rans-20260929'
from .timefields import CHUNK,FIELD,load_prepared

RESERVE=20_000_000
from ..runtime import BUILD
WORKER=BUILD/'context_fields.exe'
THREADS=4

def read_exact(stream,n):
    parts=[]
    while n:
        block=stream.read(n)
        if not block:raise RuntimeError('Native stream truncated')
        parts.append(block);n-=len(block)
    return b''.join(parts)

def configure():
    if (OUT/'native-codec.bin').exists():return
    cfg=json.loads((CODEC_SEED/'codec.json').read_text())
    model=(CODEC_SEED/'model.u16.zst').read_bytes()
    freq=zstd.ZstdDecompressor().decompress(model);c=cfg['curve']
    raw=struct.pack('<II',0x31464352,len(c['r_m']))+np.array(c['r_m'],'<f8').tobytes()+np.array(c['values'],'<f8').tobytes()+np.array(cfg['edges_s'],'<f8').tobytes()+freq
    write_json(OUT/'codec.json',cfg);write_checked(OUT/'model.u16.zst',model);write_checked(OUT/'native-codec.bin',raw)

def mask_and_loss(d,aliases):
    if (OUT/'coverage.json').exists():return json.loads((OUT/'coverage.json').read_text())
    origins,anchors=d['origins'],d['anchors']
    windows=np.floor(np.column_stack((anchors['x'],anchors['y']))/10).astype(int)-150
    ow=np.floor(np.column_stack((origins['x'],origins['y']))/10).astype(int)-150
    lo=np.minimum(windows.min(axis=0),ow.min(axis=0));hi=np.maximum(windows.max(axis=0),ow.max(axis=0))+300
    # Incremental cell inventories can retain unused cell IDs. Only visits are road slots.
    mask=np.zeros((hi[1]-lo[1],hi[0]-lo[0]),'u1');xy=d['cellxy'][np.unique(d['visits']['cell'])];hit=np.all((xy>=lo)&(xy<hi),axis=1);xy=xy[hit]-lo;mask[xy[:,1],xy[:,0]]=1
    raw=struct.pack('<4i',*lo,mask.shape[1],mask.shape[0])+np.packbits(mask,bitorder='little').tobytes()
    write_checked(OUT/'mask.bin.gz',gzip.compress(raw,compresslevel=3,mtime=0))
    integral=np.zeros((mask.shape[0]+1,mask.shape[1]+1),'u4')
    np.cumsum(mask,axis=0,dtype='u4',out=integral[1:,1:]);np.cumsum(integral[1:,1:],axis=1,dtype='u4',out=integral[1:,1:])
    def counts(a,b):
        b=np.maximum(b,a);a=a-lo;b=b-lo
        return integral[b[:,1],b[:,0]].astype('i8')+integral[a[:,1],a[:,0]].astype('i8')-integral[a[:,1],b[:,0]].astype('i8')-integral[b[:,1],a[:,0]].astype('i8')
    al=windows.copy();ah=al+300
    for aid,a in aliases.items():al[aid]=np.maximum(al[aid],windows[a['root']]);ah[aid]=np.minimum(ah[aid],windows[a['root']]+300)
    ra,rb=d['refs'].T;cl=np.maximum(np.maximum(al[ra],al[rb]),ow);ch=np.minimum(np.minimum(ah[ra],ah[rb]),ow+300)
    full=counts(ow,ow+300);common=counts(cl,ch);loss=(full-common)/np.maximum(full,1)
    result=dict(weighted=float(1-common.sum()/full.sum()),mean=float(loss.mean()),p95=float(np.percentile(loss,95)),max=float(loss.max()))
    write_json(OUT/'coverage.json',result);return result

def make_container(records):
    side=b''.join(h for h,extra,ans in records)+b''.join(extra for h,extra,ans in records)
    side=zstd.ZstdCompressor(level=9).compress(side)
    stream=b''.join(struct.pack('<I',len(ans))+ans for h,extra,ans in records)
    return struct.pack('<4sIII',b'RO01',len(records),len(side),len(stream))+side+stream

def main():
    started=time.perf_counter();configure()
    if (OUT/'manifest.json').exists() and json.loads((OUT/'manifest.json').read_text()).get('status')=='complete':
        print('Verified cache already complete.');return
    d,paths,aliases,info=load_prepared(OUT);coverage=mask_and_loss(d,aliases)
    anchors=d['anchors'];full=np.array([i for i in range(len(anchors)) if i not in aliases],dtype=np.int64)
    n=len(full);na=len(anchors);nchunks=(n+63)//64
    if not (OUT/'fields.npy').exists():
        if usage()+na*FIELD.itemsize+nchunks*CHUNK.itemsize+RESERVE>CAP:raise SizeLimit('Index budget')
        index=np.lib.format.open_memmap(OUT/'fields.npy',mode='w+',dtype=FIELD,shape=(na,));index['chunk']=-1;index['record']=-1;index.flush()
        chunks=np.lib.format.open_memmap(OUT/'chunks.npy',mode='w+',dtype=CHUNK,shape=(nchunks,));chunks[:]=0;chunks.flush()
    else:
        index=np.load(OUT/'fields.npy',mmap_mode='r+');chunks=np.load(OUT/'chunks.npy',mmap_mode='r+')
    checkpoint=json.loads((OUT/'checkpoint.json').read_text()) if (OUT/'checkpoint.json').exists() else dict(done=0,chunks=0,pack_bytes=0)
    done=int(checkpoint['done']);nc=int(checkpoint['chunks']);saved_bytes=int(checkpoint['pack_bytes'])
    # Index writes can precede the checkpoint on interruption. Discard that uncommitted tail.
    index[index['chunk']>=nc]=(-1,-1);chunks[nc:]=0;index.flush();chunks.flush()
    if np.count_nonzero(index['chunk'][full]>=0)!=done:raise ValueError('Checkpoint field count mismatch')
    boundpath=OUT/'field-max-times.npy'
    if not boundpath.exists():
        if usage()+na*8+RESERVE>CAP:raise SizeLimit('Field bound index budget')
        maxima=np.lib.format.open_memmap(boundpath,mode='w+',dtype='<f8',shape=(na,));maxima[:]=np.nan
    else:maxima=np.load(boundpath,mmap_mode='r+')
    if maxima.shape!=(na,):raise ValueError('Field bound index shape mismatch')
    maxima[index['chunk']<0]=np.nan;maxima.flush()
    # Roll back only an uncommitted tail in this explicitly owned cache pack.
    packpath=OUT/'fields.pack'
    if packpath.exists():
        assert packpath.stat().st_size>=saved_bytes
        with packpath.open('r+b') as f:f.truncate(saved_bytes)
    else:packpath.touch()
    query_ids=full[index['chunk'][full]<0]
    queries=anchors[query_ids].copy();queries['pad']=query_ids.astype('u4')
    manifest={**info,'status':'building','verification':'pending','codec':'compact signed254 residual + independent-origin rANS',
              'field_bound_index':'field-max-times.npy',
              'time_horizon_s':None,'overflow':'uint32 rounded absolute seconds when residual exceeds +/-3600 seconds',
              'window_policy':'Intersection of origin, bounding-anchor and dead-end-root windows',
              'road_slot_loss':coverage,'probability_training_origins':600,'limit_bytes':CAP}
    write_json(OUT/'manifest.json',manifest)
    del d,paths;gc.collect()
    if len(queries)==0:
        manifest.update(status='validating',fields_saved=done,pack_bytes=saved_bytes,
                        build_wall_s=time.perf_counter()-started,session_start_field=done,session_fields=0)
        write_json(OUT/'manifest.json',manifest);print('All fields saved; validation required.');return
    log=(OUT/'worker.log').open('wb')
    proc=subprocess.Popen([str(WORKER),str(GRAPH),str(OUT/info['cells_file']),'300','10','time',str(OUT/'native-codec.bin'),str(THREADS),'bounds'],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
    pack=packpath.open('r+b');pack.seek(saved_bytes);pending=[];pending_ids=[];session_start=done
    def flush():
        nonlocal done,nc,pending,pending_ids
        if not pending:return
        blob=make_container(pending)
        if usage()+len(blob)+RESERVE>CAP:raise SizeLimit('Next complete data block would exceed 10 GB budget')
        offset=pack.tell();pack.write(blob);pack.flush()
        # Read back the exact bytes just written before committing the checkpoint.
        pack.seek(offset);assert pack.read(len(blob))==blob;pack.seek(offset+len(blob))
        chunks[nc]=(offset,len(blob),len(pending))
        for j,aid in enumerate(pending_ids):index[aid]=(nc,j)
        index.flush();chunks.flush();maxima.flush();done+=len(pending);nc+=1
        write_json(OUT/'checkpoint.json',dict(done=done,chunks=nc,pack_bytes=pack.tell()))
        if done%4096==0 or done==n:
            elapsed=time.perf_counter()-started;rate=(done-session_start)/max(elapsed,.001)
            progress=dict(stage='building',done=done,total=n,cache_bytes=usage(),elapsed_s=elapsed,eta_s=(n-done)/max(rate,.001),limit_bytes=CAP)
            write_json(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
        pending=[];pending_ids=[]
    try:
        proc.stdin.write(struct.pack('<I',len(queries)));proc.stdin.write(queries.tobytes());proc.stdin.close()
        for qi in range(len(queries)):
            header=read_exact(proc.stdout,28);aid,left,bottom,nslots,nfinite,ne,ans_size=struct.unpack('<IiiIIII',header)
            assert aid==int(query_ids[qi]) and 0<=nfinite<=nslots<=90000 and ne<=nfinite
            assert left==int(anchors[aid]['x']//10)-150 and bottom==int(anchors[aid]['y']//10)-150
            extra=read_exact(proc.stdout,ne*4);ans=read_exact(proc.stdout,ans_size)
            maxima[aid]=struct.unpack('<d',read_exact(proc.stdout,8))[0]
            pending.append((header[:24],extra,ans));pending_ids.append(aid)
            if len(pending)==64:flush()
        flush();routing_s,settled,overflow,max_time,components=struct.unpack('<dQQdI',read_exact(proc.stdout,36))
        assert proc.wait()==0 and overflow==0
        log.flush()
        phases={}
        for line in (OUT/'worker.log').read_text(encoding='utf-8',errors='replace').splitlines():
            if line.startswith('Context metrics '):phases=json.loads(line[len('Context metrics '):])
        manifest.update(status='validating',native_routing_and_encoding_s=routing_s,max_time_s=max_time,fields_saved=done,
                        pack_bytes=pack.tell(),build_wall_s=time.perf_counter()-started,
                        native_phase_metrics=phases,session_start_field=session_start,session_fields=done-session_start,
                        native_metrics_scope='Current invocation; phase values sum elapsed durations across worker threads, not CPU utilization or cumulative resumed work')
        write_json(OUT/'manifest.json',manifest);write_json(OUT/'progress.json',dict(stage='validating',done=done,total=n,cache_bytes=usage()))
        print(json.dumps(dict(stage='fields_complete',fields=done,bytes=usage())),flush=True)
    except SizeLimit as exc:
        manifest.update(status='paused_size_limit',fields_saved=done,reason=str(exc),cache_bytes=usage())
        # Reserved control space ensures the pause/checkpoint can always be saved.
        (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
        (OUT/'progress.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
    finally:
        pack.close()
        if proc.poll() is None:proc.kill();proc.wait()
        for handle in (proc.stdin,proc.stdout):
            if handle and not handle.closed:handle.close()
        log.close()

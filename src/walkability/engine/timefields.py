"""Format-2 compact residual reader and directed chain reconstruction.

The residual curve, 254 representatives, rANS contexts, escapes, local corrections
and window intersections are preserved from the verified September release.
"""
import ctypes as ct
import gzip
import json
import math
import struct
import mmap
import threading
from collections import OrderedDict
from pathlib import Path
import numpy as np
import zstandard as zstd
from ..runtime import ROOT, BUILD

DLL=BUILD/'context_rans.dll'
SIDE=300
ARC=np.dtype([('u','<u4'),('v','<u4'),('p','<u4'),('forward','<u4'),('move','<f8'),('delay','<f8')])
VISIT=np.dtype([('cell','<u4'),('pad','<u4'),('first','<f8'),('last','<f8')])
CHUNK=np.dtype([('offset','<u8'),('size','<u4'),('count','<u4')])
FIELD=np.dtype([('chunk','<i4'),('record','<i4')])
HEAD=np.dtype([('start','<i8'),('end','<i8'),('length','<f8'),('offset','<u8'),('count','<u4')])
PART=np.dtype([('physical','<u4'),('forward','u1'),('start','<f8')])
ALIAS=np.dtype([('anchor','<u4'),('root','<u4'),('path','<u4'),('position','<f8'),('offset','<f8')])

class Native:
    def __init__(self):
        from .native import build
        build('context_rans')
        self.dll=ct.CDLL(str(DLL))
        self.dll.context_create.argtypes=[ct.c_void_p];self.dll.context_create.restype=ct.c_void_p
        self.dll.context_destroy.argtypes=[ct.c_void_p]
        args=[ct.c_void_p,ct.c_void_p,ct.c_uint64,ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.c_uint64]
        for name in ['context_encode','context_decode']:
            fn=getattr(self.dll,name);fn.argtypes=args;fn.restype=ct.c_int64
    def model(self,freq):
        ptr=self.dll.context_create(freq.ctypes.data)
        assert ptr,'Invalid model';return ptr
    def encode(self,model,raw,lens):
        dst=bytearray(len(raw)*2+16);buf=(ct.c_uint8*len(dst)).from_buffer(dst)
        size=self.dll.context_encode(model,ct.c_char_p(raw),len(raw),lens.ctypes.data,len(lens),buf,len(dst))
        assert size>=0,size
        return bytes(dst[:size])
    def decode(self,model,raw,lens):
        n=int(lens.sum());dst=bytearray(n);buf=(ct.c_uint8*n).from_buffer(dst)
        size=self.dll.context_decode(model,ct.c_char_p(raw),len(raw),lens.ctypes.data,len(lens),buf,n)
        if size!=n:raise ValueError(f'Invalid ANS stream: {size}')
        return dst
    def destroy(self,model):self.dll.context_destroy(model)


def predict(model,r):
    if model['kind']=='linear':return np.maximum(0,model['coefficients'][0]*(r/1000))
    if model['kind']=='quadratic':
        a,b=model['coefficients'];return np.maximum(0,a*(r/1000)+b*(r/1000)**2)
    return np.interp(r,model['r_m'],model['values'])


def pack_paths(paths):
    heads = np.zeros(len(paths),dtype=HEAD); parts=[]
    for i,path in enumerate(paths):
        heads[i] = (path.get('start',-1),path.get('end',-1),path['length'],len(parts),len(path['parts']))
        parts.extend((p,fw,s) for p,fw,s in path['parts'])
    return heads,np.array(parts,dtype=PART)

class Paths:
    def __init__(self, heads, parts): self.heads,self.parts=heads,parts
    def __len__(self): return len(self.heads)
    def __getitem__(self,i):
        h=self.heads[i]; offset=int(h['offset']); count=int(h['count'])
        return {'start':int(h['start']),'end':int(h['end']),'length':float(h['length']),
                'parts':[(int(p['physical']),bool(p['forward']),float(p['start'])) for p in self.parts[offset:offset+count]]}


def path_pieces(d, path, position, direction, stop=None):
    """Directed travel from a source: entry delay is waived only inside an edge."""
    stop = path['length'] if stop is None and direction == 1 else 0 if stop is None else stop
    elapsed = 0.
    parts = path['parts'] if direction == 1 else reversed(path['parts'])
    for p, forward, start in parts:
        length = float(d['lengths'][p]); end = start + length
        lo, hi = (max(position, start), min(stop, end)) if direction == 1 else (max(stop, start), min(position, end))
        if hi - lo <= 1e-9:
            continue
        physical_forward = forward if direction == 1 else not forward
        aid = int(d['physical'][p, 0 if physical_forward else 1])
        if aid < 0:
            yield None
            return
        arc = d['arcs'][aid]; rate = float(arc['move']) / length
        begins_inside = start + 1e-9 < position < end - 1e-9
        entry = elapsed + (0. if begins_inside else float(arc['delay']))
        yield p, forward, start, lo, hi, entry, rate
        elapsed = entry + (hi - lo) * rate

def local_values(d, path, position, lower=0., upper=None):
    """Sparse exact arrival minima on this path, using existing road/cell visits."""
    cells, times = [], []
    for direction in (1, -1):
        for piece in path_pieces(d, path, position, direction, upper if direction == 1 else lower):
            if piece is None:
                break
            p, forward, start, lo, hi, entry, rate = piece
            visits = d['visits'][d['voff'][p]:d['voff'][p+1]]
            length = float(d['lengths'][p])
            q0 = start + (visits['first'] if forward else 1-visits['last']) * length
            q1 = start + (visits['last'] if forward else 1-visits['first']) * length
            hit = (q0 <= hi + 1e-9) & (q1 >= lo - 1e-9)
            delta = np.maximum(q0[hit]-lo, 0) if direction == 1 else np.maximum(hi-q1[hit], 0)
            cells.append(visits['cell'][hit]); times.append(entry + delta * rate)
    if not cells:
        return np.empty(0, dtype=int), np.empty(0)
    cells, times = np.concatenate(cells), np.concatenate(times)
    unique, inverse = np.unique(cells, return_inverse=True)
    values = np.full(len(unique), np.inf); np.minimum.at(values, inverse, times)
    return unique, values

def cost_to_exit(d,path,position,exit_position):
    cost=0.
    for piece in path_pieces(d,path,position,1,exit_position):
        if piece is None:return math.inf
        _,_,_,lo,hi,entry,rate=piece;cost=entry+(hi-lo)*rate
    return cost

def materialize(d, aid, fields, windows, paths, aliases, correction, side=None):
    side = SIDE if side is None else side
    alias = aliases[aid]; root = alias['root']; wa, wr = windows[aid], windows[root]
    low = np.maximum(wa, wr); high = np.minimum(wa+side, wr+side)
    out = np.full((side, side), np.inf)
    if np.all(high > low):
        root_field = fields[root].astype(float).copy()
        if fields[root].dtype==np.dtype('uint16'):root_field[root_field == 65535] = np.inf
        out[low[1]-wa[1]:high[1]-wa[1], low[0]-wa[0]:high[0]-wa[0]] = (
            root_field[low[1]-wr[1]:high[1]-wr[1], low[0]-wr[0]:high[0]-wr[0]] + alias['offset'])
    if aid not in correction:
        correction[aid] = local_values(d, paths[alias['path']], alias['position'])
    cells, values = correction[aid]; xy = d['cellxy'][cells] - wa
    inside = np.all((xy >= 0) & (xy < side), axis=1); xy = xy[inside]
    np.minimum.at(out, (xy[:, 1], xy[:, 0]), values[inside])
    return out


def along_cost(d, chain, position, target):
    if abs(position-target) <= 1e-9: return 0.
    cost = 0.
    for piece in path_pieces(d, chain, position, 1 if target > position else -1, target):
        if piece is None: return math.inf
        _, _, _, lo, hi, entry, rate = piece
        cost = entry+(hi-lo)*rate
    return cost

def reconstruct(d, i, fields, windows, side):
    ia, ib = d['refs'][i]; wa, wb = windows[ia], windows[ib]
    o = d['origins'][i]; pixel=d.get('pixel_m',10)
    wp = np.array([int(o['x']//pixel),int(o['y']//pixel)])-side//2
    low = np.maximum(np.maximum(wa,wb),wp); high = np.minimum(np.minimum(wa+side,wb+side),wp+side)
    def crop(grid,w):
        a = grid[low[1]-w[1]:high[1]-w[1],low[0]-w[0]:high[0]-w[0]].astype(float)
        if grid.dtype==np.dtype('uint16'):a[a == 65535] = np.inf
        return a
    chain = d['chains'][int(d['origin_chains'][i])]
    s = d['positions'][i]; begin,end = d['intervals'][i]
    da = along_cost(d,chain,s,begin); db = along_cost(d,chain,s,end)
    combined = np.minimum(crop(fields[ia],wa)+da,crop(fields[ib],wb)+db)
    cells,values = local_values(d,chain,s,lower=begin,upper=end)
    xy = d['cellxy'][cells]; hit = np.all((xy>=low)&(xy<high),axis=1); xy = xy[hit]-low
    np.minimum.at(combined,(xy[:,1],xy[:,0]),values[hit])
    return combined,low,high,wp


def load_prepared(folder):
    folder=Path(folder);info=json.loads((folder/'preparation.json').read_text());s=np.load(folder/'lookup.npz',allow_pickle=False)
    d={k:s[k] for k in ('origins','anchors','refs','fractions','positions','origin_chains','intervals','lengths','physical','u','v')}
    graph=ROOT/info['graph'];cells=folder/info['cells_file']
    with graph.open('rb') as f:_,nn,nr,na,nv,*_=struct.unpack('<8I',f.read(32))
    d.update(nn=nn,nr=nr,na=na,nv=nv,graph=graph,cells=cells,pixel_m=10)
    d['arcs']=np.memmap(graph,mode='r',dtype=ARC,offset=32+nn*16,shape=(na,))
    with cells.open('rb') as f:cn,co,cv=struct.unpack('<3Q',f.read(24))
    d['centres']=np.memmap(cells,mode='r',dtype='<f8',offset=24,shape=(cn,2))
    d['voff']=np.memmap(cells,mode='r',dtype='<u8',offset=24+cn*16,shape=(co,))
    d['visits']=np.memmap(cells,mode='r',dtype=VISIT,offset=24+cn*16+co*8,shape=(cv,))
    d['cellxy']=np.floor(d['centres']/10).astype(np.int32)
    d['chains']=Paths(s['chain_headers'],s['chain_parts']);paths=Paths(s['alias_headers'],s['alias_parts'])
    aliases={int(a['anchor']):dict(root=int(a['root']),path=int(a['path']),position=float(a['position']),offset=float(a['offset'])) for a in s['aliases']}
    s.close();return d,paths,aliases,info

class Archive:
    def __init__(self,folder,allow_building=False):
        self.folder=Path(folder);self.manifest=json.loads((self.folder/'manifest.json').read_text())
        assert self.manifest['format']==2 and (allow_building or self.manifest['status']=='complete')
        self.d,self.paths,self.aliases,self.info=load_prepared(self.folder)
        for s in self.info['sources']:
            p=ROOT/s['path'];st=p.stat();assert (st.st_size,st.st_mtime_ns)==(s['bytes'],s['mtime_ns'])
        self.cfg=json.loads((self.folder/'codec.json').read_text());self.levels=np.array(self.cfg['levels_s'])
        raw=gzip.decompress((self.folder/'mask.bin.gz').read_bytes());lx,ly,w,h=struct.unpack_from('<4i',raw)
        self.lo=np.array([lx,ly]);self.mask=np.unpackbits(np.frombuffer(raw,'u1',offset=16),count=w*h,bitorder='little').reshape(h,w).astype(bool)
        self.native=Native();freq=np.frombuffer(zstd.ZstdDecompressor().decompress((self.folder/'model.u16.zst').read_bytes()),'<u2')
        self.model=self.native.model(freq);self.fields=np.load(self.folder/'fields.npy',mmap_mode='r');self.chunks=np.load(self.folder/'chunks.npy',mmap_mode='r')
        self.windows=np.floor(np.column_stack((self.d['anchors']['x'],self.d['anchors']['y']))/10).astype(int)-150
        self.correction={};self.chunk_cache=OrderedDict();self.anchor_cache=OrderedDict()
        self.layout_cache=OrderedDict()
        self._pack_file=(self.folder/'fields.pack').open('rb')
        self._pack=mmap.mmap(self._pack_file.fileno(),0,access=mmap.ACCESS_READ)
        self._lock=threading.RLock()
    def close(self):
        if self.model:self.native.destroy(self.model);self.model=None
        if getattr(self,'_pack',None) is not None:self._pack.close();self._pack=None
        if getattr(self,'_pack_file',None) is not None:self._pack_file.close();self._pack_file=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def chunk(self,k):
        if k in self.chunk_cache:self.chunk_cache.move_to_end(k);return self.chunk_cache[k]
        c=self.chunks[k]
        offset=int(c['offset']);blob=self._pack[offset:offset+int(c['size'])]
        magic,count,ns,nb=struct.unpack_from('<4sIII',blob);assert magic==b'RO01' and count==c['count'] and 16+ns+nb==len(blob)
        side=zstd.ZstdDecompressor().decompress(blob[16:16+ns]);stream=blob[16+ns:];records=[];p=0;ep=count*24
        for j in range(count):
            aid,left,bottom,n,nf,ne=struct.unpack_from('<IiiIII',side,j*24)
            size=struct.unpack_from('<I',stream,p)[0];p+=4
            records.append((aid,left,bottom,n,nf,side[ep:ep+ne*4],stream[p:p+size]));p+=size;ep+=ne*4
        assert ep==len(side) and p==len(stream)
        self.chunk_cache[k]=records
        if len(self.chunk_cache)>8:self.chunk_cache.popitem(last=False)
        return records
    def full_anchor(self,aid):
        entry=self.fields[aid];assert entry['chunk']>=0
        stored,left,bottom,n,nf,extra,stream=self.chunk(int(entry['chunk']))[int(entry['record'])];assert stored==aid
        code_ordered=np.frombuffer(self.native.decode(self.model,stream,np.array([n],'<u4')),'u1')
        layout_key=(left,bottom)
        if layout_key in self.layout_cache:
            self.layout_cache.move_to_end(layout_key);m,flat,perm=self.layout_cache[layout_key]
        else:
            x,y=np.array([left,bottom])-self.lo;m=self.mask[y:y+SIDE,x:x+SIDE];flat=np.flatnonzero(m)
            bid=(flat//SIDE//16)*19+flat%SIDE//16;perm=np.argsort(bid,kind='stable')
            self.layout_cache[layout_key]=(m,flat,perm)
            if len(self.layout_cache)>64:self.layout_cache.popitem(last=False)
        assert len(flat)==n
        code=np.empty(n,'u1');code[perm]=code_ordered
        normal=code<254;escaped=code==254;assert normal.sum()+escaped.sum()==nf
        origin=self.d['anchors'][aid];r=np.hypot((flat%SIDE+left+.5)*10-origin['x'],(flat//SIDE+bottom+.5)*10-origin['y'])
        values=np.full(n,np.inf);values[normal]=np.maximum(0,predict(self.cfg['curve'],r[normal])+self.levels[code[normal]])
        values[escaped]=np.frombuffer(extra,'<u4');grid=np.full((SIDE,SIDE),np.inf);grid[m]=values
        return grid
    def anchor(self,aid):
        aid=int(aid)
        if aid in self.anchor_cache:self.anchor_cache.move_to_end(aid);return self.anchor_cache[aid]
        if aid in self.aliases:
            root=self.aliases[aid]['root'];result=materialize(self.d,aid,{root:self.anchor(root)},self.windows,self.paths,self.aliases,self.correction,side=SIDE)
        else:result=self.full_anchor(aid)
        self.anchor_cache[aid]=result
        if len(self.anchor_cache)>32:self.anchor_cache.popitem(last=False)
        if len(self.correction)>64:self.correction.clear()
        return result
    def query(self,origin_index):
        with self._lock:
            return self._query(origin_index)
    def _query(self,origin_index):
        if self.model is None:raise RuntimeError('Archive has been closed')
        if not 0<=int(origin_index)<len(self.d['origins']):raise IndexError(origin_index)
        i=int(origin_index);ids=self.d['refs'][i];fields={int(a):self.anchor(int(a)) for a in ids}
        pred,low,high,wp=reconstruct(self.d,i,fields,self.windows,SIDE);lo,hi=low.copy(),high.copy()
        for aid in ids:
            if int(aid) in self.aliases:
                w=self.windows[self.aliases[int(aid)]['root']];lo=np.maximum(lo,w);hi=np.minimum(hi,w+SIDE)
        if np.any(hi<=lo):return np.empty((0,0)),lo,hi,wp
        return pred[lo[1]-low[1]:hi[1]-low[1],lo[0]-low[0]:hi[0]-low[0]],lo,hi,wp

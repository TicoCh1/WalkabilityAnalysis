"""Inner ULEZ atlas: immutable research fits, 10m cache and on-demand vectors."""
import argparse
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import io
import json
import math
import struct
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
from PIL import Image
from scipy import sparse
from shapely.geometry import Point, mapping
from shapely.ops import transform
from pyproj import Transformer

from .atlas_base import MapData, make_handler
from .polar_baseline import crop, polar, coefficients, start_router, read_exact, CROP, OFFSET
from walkability.study_service import read_boundary
from walkability.range_service import RangeService
from walkability.models import Origin, ValidationError

from ..runtime import ROOT
REGISTRY = json.loads((ROOT/'config/inner-ulez-research.json').read_text(encoding='utf-8'))
BASE, INPUT, FIT, LOCAL, CACHE = [ROOT/REGISTRY['paths'][key] for key in ('base','input','pca_fit','local_fit','cache')]
METHODS = [(key, next(m['label'] for m in REGISTRY['methods'] if m['id']==key)) for key in REGISTRY['display_methods']]


def encoded(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode('ascii')


def coverage_mipmap(image):
    """Average premultiplied RGBA coverage, including thin occupied cells."""
    height,width=image.shape[:2]
    padded=np.zeros((height+height%2,width+width%2,4),dtype='u1')
    padded[:height,:width]=image
    result=np.zeros((padded.shape[0]//2,padded.shape[1]//2,4),dtype='u1')
    for start in range(0,len(result),128):
        block=padded[start*2:(start+128)*2].astype('u4');count=len(block)//2
        alpha=block[:,:,3];weights=alpha.reshape(count,2,result.shape[1],2).sum(axis=(1,3))
        colors=(block[:,:,:3]*alpha[:,:,None]).reshape(count,2,result.shape[1],2,3).sum(axis=(1,3))
        rgb=np.divide(colors,weights[:,:,None],out=np.zeros(colors.shape),where=weights[:,:,None]>0)
        result[start:start+count,:,:3]=np.rint(rgb).astype('u1')
        result[start:start+count,:,3]=np.rint(weights/4).astype('u1')
    return result


class AtlasRangeService(RangeService):
    """Preserve the archive's edge identity at bridges and coincident roads."""
    def snap(self, graph, geometry, point):
        physical_id, fraction = self.archive_road
        if physical_id not in geometry:
            raise ValidationError('Cached origin road is absent from the routing context')
        start, _, line = geometry[physical_id]
        allowed = [e for e in graph.physical.get(physical_id, []) if e.allowed]
        if not allowed:
            raise ValidationError('Cached origin road is not walkable in this snapshot')
        edge = allowed[0]
        snapped = line.interpolate(fraction, normalized=True)
        return Origin('archive-origin',edge_id=edge.edge_id,
                      fraction=fraction if edge.from_node==start else 1-fraction), snapped, snapped.distance(point)


class AtlasData(MapData):
    def __init__(self):
        super().__init__(CACHE)
        self.boundary = read_boundary(INPUT/'boundary.geojson', 'EPSG:27700')
        with np.load(INPUT/'origins.npz') as source:
            self.ids = source['archive_indices'].copy()
            self.cols, self.rows = source['cols'].copy(), source['rows'].copy()
        self.population_row = np.full(len(self.origins), -1, dtype='i4')
        self.population_row[self.ids] = np.arange(len(self.ids))
        # Restrict snapping as well as pointer validation to the exact research population.
        self.lookup.fill(-1)
        self.lookup[self.rows-self.bottom, self.cols-self.left] = self.ids
        self.embeddings = {key: np.load((LOCAL if key=='localmap3' else FIT)/(key+'.npy'), mmap_mode='r') for key,_ in METHODS}
        assert all(a.shape == (len(self.ids),3) for a in self.embeddings.values())
        self.features = np.load(INPUT/'features.npy', mmap_mode='r')
        self.operator = sparse.load_npz(ROOT/REGISTRY['paths']['polar_operator'])
        self.exact_lock = threading.Lock()
        self.polar_lock = threading.Lock()
        self.polar_cache, self.tile_cache, self.images = OrderedDict(), OrderedDict(), OrderedDict()
        self.tile_cache_bytes = 0
        self.tile_geometry, self.tile_pending = OrderedDict(), {}
        self.tile_geometry_bytes = 0
        self.vector_cache = OrderedDict()
        self.preview_cache = OrderedDict()
        # Coarse preview bins use 10 m cell centres, without border routing or
        # the full-fit 1 m quadrature operator. Build this geometry only once.
        coords=(np.arange(CROP)+.5-CROP/2)*self.pixel
        xx,yy=np.meshgrid(coords,coords);radius=np.hypot(xx,yy)
        self.preview_disk=radius<1200
        ring=np.floor(radius[self.preview_disk]/300).astype(int)
        sector=np.floor(np.mod(np.arctan2(yy[self.preview_disk],xx[self.preview_disk])+np.pi/12,2*np.pi)*12/(2*np.pi)).astype(int)%12
        self.preview_bins=ring*12+sector
        self.preview_bin_area=np.bincount(self.preview_bins,minlength=48)
        self.preview_lock = threading.Lock()
        self.tile_lock = threading.Lock()
        self.vector_service = None
        self.web_to_bng = Transformer.from_crs(3857,27700,always_xy=True)
        self.grid = json.loads((BASE/'results/maps.json').read_text(encoding='utf-8'))
        self.sample_rows = np.random.default_rng(REGISTRY['display_sample_seed']).choice(
            len(self.ids), size=REGISTRY['display_sample_count'], replace=False)
        self.sample_payload = None
        self.sample_lock = threading.Lock()
        quality = json.loads((BASE/'viewer-10k/localmap-fit/quality.json').read_text(encoding='utf-8'))
        local_quality = json.loads((ROOT/'outputs/runpod-ulez-localmap-pca128-20261001/display-sample-quality.json').read_text(encoding='utf-8'))
        self.config.update(boundary=mapping(transform(self.to_ll.transform,self.boundary)),
            scope='Official 2021 Inner ULEZ; largest physical road component; outside-boundary context retained.',
            population=len(self.ids), methods=[dict(id=k,label=n,dimensions=3,input_dimensions=128 if k=='localmap3' else 512,
                quality=local_quality['quality'] if k=='localmap3' else quality['results'][k]) for k,n in METHODS],
            metric_scope='Historical quality evaluation: original 10,000 rows; PCA512 reference; 1,000 queries / 100,000 pairs. Not recomputed on the new 20,000 display sample. LocalMAP uses PCA128 input.',
            display_sample_count=len(self.sample_rows),display_sample_seed=REGISTRY['display_sample_seed'],
            preview_accuracy='Archive-wide validation: MAE 15.13 s; P95 32.35 s. Approximate retained window; no routing on hover.',
            vector_minutes=15, types_available=False)
        # PROJ transformers keep per-thread pipelines. HTTP creates new threads;
        # reusing one worker avoids reloading the OSTN15 grid on every preview.
        self.preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='atlas-preview')
        self.preview_executor.submit(self.warm_preview_worker).result()
        self.tile_executor = ThreadPoolExecutor(max_workers=2,thread_name_prefix='atlas-tiles')

    def warm_preview_worker(self):
        o=self.origins[int(self.ids[0])];x,y=float(o['x']),float(o['y'])
        lon,lat=self.to_ll.transform(x,y)
        self.to_bng.transform(lon,lat);self.to_web.transform(x,y)

    def select(self, lon, lat, previous=-1):
        if previous >= 0 and (previous >= len(self.population_row) or self.population_row[previous] < 0):
            previous = -1
        return super().select(lon,lat,previous)

    def require_origin(self, i):
        if not 0 <= i < len(self.population_row) or self.population_row[i] < 0:
            raise ValueError('Origin is outside the Inner ULEZ research population')
        return int(self.population_row[i])

    def render_origin(self, i, start=None, *, binary=False):
        row = self.require_origin(i)
        with self.preview_lock:
            if i in self.preview_cache:
                self.preview_cache.move_to_end(i)
                result=dict(self.preview_cache[i], decode_ms=0, preview_cache_hit=True)
            else:
                result = super().render_origin(i,start,binary=True)
                result.update(population_row=row, embeddings={key:a[row].tolist() for key,a in self.embeddings.items()}, preview_cache_hit=False)
                result['preview_projection']=self.preview_projection(i,result)
                result['decode_ms']=round(result['decode_ms']+result['preview_projection']['compute_ms'],2)
                self.preview_cache[i] = result
                if len(self.preview_cache)>32:self.preview_cache.popitem(last=False)
            if binary:return result
            result=dict(result);result['times_f32']=base64.b64encode(result.pop('time_bytes')).decode('ascii')
            return result

    def preview_projection(self,i,preview):
        """Project the already decoded field; never query or route again."""
        started=time.perf_counter();o=self.origins[i]
        cl=np.floor([o['x']/self.pixel,o['y']/self.pixel]).astype(int)-CROP//2
        lo,hi=np.array(preview['low']),np.array(preview['high'])
        ll,hh=np.maximum(lo,cl),np.minimum(hi,cl+CROP)
        values=np.full((CROP,CROP),-1,dtype='f4');observed=np.zeros((CROP,CROP),bool)
        if np.all(hh>ll):
            dst=(slice(ll[1]-cl[1],hh[1]-cl[1]),slice(ll[0]-cl[0],hh[0]-cl[0]))
            src=(slice(ll[1]-lo[1],hh[1]-lo[1]),slice(ll[0]-lo[0],hh[0]-lo[0]))
            values[dst]=np.frombuffer(preview['time_bytes'],'<f4').reshape(preview['shape'])[src]
            observed[dst]=True
        x,y=cl-self.archive.lo;roads=self.archive.mask[y:y+CROP,x:x+CROP]
        valid=(roads&observed)[self.preview_disk];times=values[self.preview_disk]
        count=np.bincount(self.preview_bins,weights=valid,minlength=48)
        observed_area=np.bincount(self.preview_bins,weights=observed[self.preview_disk],minlength=48)
        affinity=np.zeros(len(times));finite=valid&(times>=0)
        affinity[finite]=np.exp(-np.maximum(times[finite],0).astype(float)/600)
        strength=np.divide(np.bincount(self.preview_bins,weights=affinity,minlength=48),count,out=np.zeros(48),where=count>0)
        density=np.divide(count,observed_area,out=np.zeros(48),where=observed_area>0)
        p=np.stack([strength.reshape(4,12),density.reshape(4,12)])
        result=dict(origin=i,approximate=True,rings=4,sectors=12,radius_m=1200,ring_m=300,sector_degrees=30,
            channels=['Walking affinity exp(-t / 600 s)','Road area fraction'],polar=p.tolist(),
            spectrum=np.abs(np.fft.rfft(p,axis=-1)/12).tolist(),modes=list(range(7)),
            coverage=float(observed_area.sum()/self.preview_bin_area.sum()),
            sector_coverage=(observed_area/self.preview_bin_area).reshape(4,12).tolist(),
            routing_calls=0,semantics='Approximate 10 m cell-centre projection of the retained cache only; missing border cells are excluded from both channel denominators. No border routing; full 1 m quadrature replaces this result after release.')
        result['compute_ms']=round((time.perf_counter()-started)*1000,3)
        return result

    def query(self, lon, lat, previous=-1, *, binary=False):
        started=time.perf_counter();i=self.select(lon,lat,previous)
        if i is None:return dict(found=False,message='Choose a road within 100 m inside Inner ULEZ.')
        return self.render_origin(i,started,binary=binary)

    def sample(self):
        # One stable, uniform population sample connects all four manifolds.
        # Coordinates and colors come directly from the saved full fits/maps.
        with self.sample_lock:
            if self.sample_payload is not None:return self.sample_payload
            rows = self.sample_rows
            px=self.cols[rows]-int(self.grid['left']/10)
            py=int(self.grid['top']/10)-1-self.rows[rows]
            colors={}
            for key,_ in METHODS:
                image=np.asarray(Image.open((LOCAL if key=='localmap3' else BASE/'results')/(key+'-rgb.png')).convert('RGBA'))
                pixels=image[py,px]
                assert np.all(pixels[:,3]==255), 'Display sample is absent from the saved map'
                colors[key]=encoded(pixels[:,:3])
            self.sample_payload=dict(points=len(rows),seed=REGISTRY['display_sample_seed'],
                sampling='Uniform without replacement from the full Inner ULEZ population; shared across all views.',
                population_rows=rows.tolist(),archive_ids=self.ids[rows].tolist(),rgb=colors['pca3'],colors=colors,
                views={key:encoded(a[rows].astype('<f4')) for key,a in self.embeddings.items()})
            return self.sample_payload

    def vectors(self, i):
        self.require_origin(i)
        o = self.origins[i]
        lon,lat = self.to_ll.transform(float(o['x']),float(o['y']))
        with self.exact_lock:
            if i in self.vector_cache:
                self.vector_cache.move_to_end(i)
                return self.vector_cache[i]
            if self.vector_service is None:
                cfg = next(x for x in json.loads((ROOT/'config/research-datasets.json').read_text(encoding='utf-8'))['datasets'] if x['id']=='london')
                self.vector_service = AtlasRangeService(ROOT/cfg['topology'], ROOT/cfg['metric'], ROOT/cfg['geometry'], network_filter=ROOT/cfg['network_filter'])
                self.physical_ids = json.loads((ROOT/REGISTRY['paths']['physical_ids']).read_text(encoding='utf-8'))
            physical_id = self.physical_ids[int(o['physical'])]
            self.vector_service.archive_road = (physical_id,float(o['fraction']))
            # Base query cache keys use coordinates; overlapping roads can share coordinates.
            self.vector_service.cache.clear()
            result = self.vector_service.query(lat=lat,lon=lon,include_pixel_coverage=False)
            value = dict(origin=i,geojson=result['continuous'],bands=result['bands'],snapped=result['origin'],
                    physical_edge_id=physical_id,physical_fraction=float(o['fraction']),
                    request_ms=result['request_ms'],minutes=15,algorithm=result['algorithm'],
                    semantics='Exact 15-minute reachable road intervals from the cached snapped road point; context outside ULEZ retained.')
            self.vector_cache[i] = value
            if len(self.vector_cache)>12:self.vector_cache.popitem(last=False)
            return value

    def projection(self, i):
        row = self.require_origin(i)
        with self.polar_lock:
            if i in self.polar_cache:
                self.polar_cache.move_to_end(i)
                return self.polar_cache[i]
            with self.lock:values,roads,observed = crop(self.archive,i)
            border_cells = int((~observed & roads).sum())
            if not observed.all():
                with self.lock:_,lo,hi,wp = self.archive.query(i)
                relative = np.r_[lo-wp,hi-wp]
                log_path = ROOT/'outputs/inner-ulez-atlas/polar-router.log'
                log_path.parent.mkdir(parents=True,exist_ok=True)
                with log_path.open('ab') as log:
                    proc = start_router(self.archive,np.array([i]),np.array([relative]),log)
                    try:
                        values[~observed] = np.frombuffer(read_exact(proc.stdout,int((~observed).sum())*8),'<f8')
                        read_exact(proc.stdout,36)
                        if proc.wait(timeout=30) != 0: raise RuntimeError('Polar border router failed')
                    finally:
                        if proc.poll() is None: proc.kill();proc.wait()
            p = polar(values,roads,self.operator)
            spectrum = np.abs(np.fft.rfft(p,axis=-1)/72)
            weighted = np.abs(coefficients(p)).reshape(-1)
            error = float(np.max(np.abs(weighted-self.features[row])))
            result = dict(origin=i,rings=24,sectors=72,radius_m=1200,ring_m=50,sector_degrees=5,
                channels=['Walking affinity exp(-t / 600 s)','Road area fraction'],
                polar=p.tolist(),spectrum=spectrum.tolist(),modes=list(range(37)),
                saved_feature_max_error=error,exact_border_road_cells=border_cells,
                semantics='1 m quadrature of 10 m road cells; polar centre is the original BNG grid corner; sector 0 points east, angles increase anticlockwise. Spectrum is abs(rFFT)/72; saved model features additionally use annulus/Hermitian weights.')
            self.polar_cache[i] = result
            if len(self.polar_cache)>24:self.polar_cache.popitem(last=False)
            return result

    def tile(self, method, z, x, y):
        if method not in self.embeddings or not 0<=z<=19 or not 0<=x<2**z or not 0<=y<2**z:
            raise ValueError('Invalid map tile')
        key = (method,z,x,y)
        with self.tile_lock:
            if key in self.tile_cache:
                self.tile_cache.move_to_end(key);return self.tile_cache[key]
            task=self.tile_pending.get(key)
            if task is None:
                task=self.tile_executor.submit(self.render_tile,method,z,x,y)
                self.tile_pending[key]=task
        return task.result()

    def render_tile(self,method,z,x,y):
        key=(method,z,x,y)
        try:return self._render_tile(method,z,x,y,key)
        finally:
            with self.tile_lock:self.tile_pending.pop(key,None)

    def _render_tile(self,method,z,x,y,key):
        size = 40075016.68557849/2**z
        resolution=1024 if z<=13 else 512 if z<=16 else 256
        mercator_y=20037508.342789244-(y+.5)*size
        metres_per_pixel=size/resolution/math.cosh(mercator_y/6378137)
        level=min(5,max(0,int(math.floor(math.log2(max(1,metres_per_pixel/10))))))
        with self.tile_lock:
            if method not in self.images:
                self.images[method] = [np.asarray(Image.open((LOCAL if method=='localmap3' else BASE/'results')/(method+'-rgb.png')).convert('RGBA'))]
                if len(self.images)>2:self.images.popitem(last=False)
            levels = self.images[method];self.images.move_to_end(method)
            # Four physical pixels per CSS pixel at overview scales, two at
            # intermediate scales. Distant mip levels preserve subpixel road
            # coverage instead of dropping roads through point sampling.
            while len(levels)<=level:levels.append(coverage_mipmap(levels[-1]))
            image=levels[level];pixel=10*2**level
            geometry_key=(z,x,y,resolution,level,image.shape[:2])
            lookup=self.tile_geometry.get(geometry_key)
            if lookup is not None:self.tile_geometry.move_to_end(geometry_key)
        if lookup is None:
            xx = -20037508.342789244+(x+(np.arange(resolution)+.5)/resolution)*size
            yy = 20037508.342789244-(y+(np.arange(resolution)+.5)/resolution)*size
            lookup=np.full((resolution,resolution),-1,dtype='i4')
            for start in range(0,resolution,128):
                bx,by = self.web_to_bng.transform(*np.meshgrid(xx,yy[start:start+128]))
                col = np.floor((bx-self.grid['left'])/pixel).astype(int)
                row = np.floor((self.grid['top']-by)/pixel).astype(int)
                valid = (row>=0)&(row<image.shape[0])&(col>=0)&(col<image.shape[1])
                lookup[start:start+128][valid]=row[valid]*image.shape[1]+col[valid]
            with self.tile_lock:
                if geometry_key not in self.tile_geometry:
                    self.tile_geometry[geometry_key]=lookup;self.tile_geometry_bytes+=lookup.nbytes
                    while self.tile_geometry_bytes>32*1024*1024:
                        _,evicted=self.tile_geometry.popitem(last=False);self.tile_geometry_bytes-=evicted.nbytes
        rgba=np.zeros((resolution,resolution,4),dtype='u1');valid=lookup>=0
        rgba[valid]=image.reshape(-1,4)[lookup[valid]]
        buf = io.BytesIO();Image.fromarray(rgba).save(buf,format='PNG',compress_level=3);body=buf.getvalue()
        with self.tile_lock:
            self.tile_cache[key]=body
            self.tile_cache_bytes+=len(body)
            while len(self.tile_cache)>256 or self.tile_cache_bytes>64*1024*1024:
                _,evicted=self.tile_cache.popitem(last=False);self.tile_cache_bytes-=len(evicted)
            return body


def handler(data):
    parent = make_handler(data)
    class Handler(parent):
        def send_tile(self,body):
            # PNG is already compressed. Versioned immutable tiles can stay
            # in the browser cache instead of returning through Python again.
            self.send_response(200);self.send_header('Content-Type','image/png')
            self.send_header('Cache-Control','private, max-age=86400, immutable')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            try:
                url=urlsplit(self.path);q=parse_qs(url.query);path=unquote(url.path)
                if path=='/api/config':return self.json(data.config)
                if path=='/api/sample':return self.json(data.sample())
                if path in ['/api/preview','/api/preview.bin']:
                    binary=path.endswith('.bin')
                    if 'id' in q:task=data.preview_executor.submit(data.render_origin,int(q['id'][0]),binary=binary)
                    else:task=data.preview_executor.submit(data.query,float(q['lon'][0]),float(q['lat'][0]),int(q.get('previous',['-1'])[0]),binary=binary)
                    value=task.result()
                    if not binary:return self.json(value)
                    metadata=dict(value);raw=metadata.pop('time_bytes',b'')
                    header=json.dumps(metadata,allow_nan=False,separators=(',',':')).encode('utf-8')
                    padding=b'\0'*((-len(header))%4)
                    return self.send_body(struct.pack('<4sI',b'WKP1',len(header))+header+padding+raw,'application/vnd.walkability.preview')
                if path in ['/api/vectors','/api/projection']:
                    return self.json((data.vectors if path.endswith('vectors') else data.projection)(int(q['id'][0])))
                if path.startswith('/tiles/'):
                    _,_,method,z,x,y=path.split('/')
                    return self.send_tile(data.tile(method,int(z),int(x),int(y.removesuffix('.png'))))
                if path=='/health':return self.json(dict(ready=True,population=len(data.ids),pixel_m=10,methods=[k for k,_ in METHODS]))
                if path.startswith('/shared/'):return super().do_GET()
                if path.startswith('/api/'):return self.json({'error':'Not found'},404)
                base=ROOT/'web/inner-ulez'
                target=(base/(path.lstrip('/') or 'index.html')).resolve()
                if not target.is_relative_to(base.resolve()) or not target.is_file():return self.json({'error':'Not found'},404)
                import mimetypes
                return self.send_body(target.read_bytes(),mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
            except (ValueError,KeyError,OverflowError) as exc:return self.json({'error':str(exc)},400)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
            except Exception:
                import traceback;traceback.print_exc()
                self.json({'error':'Atlas request failed; see server log'},500)
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8780);args=p.parse_args()
    data=AtlasData()
    with ThreadingHTTPServer(('127.0.0.1',args.port),handler(data)) as server:
        server.daemon_threads=True
        print(f'Inner ULEZ atlas ready: http://127.0.0.1:{args.port}/ | {len(data.ids):,} origins',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:data.preview_executor.shutdown(wait=True,cancel_futures=True);data.tile_executor.shutdown(wait=True,cancel_futures=True);data.archive.close()

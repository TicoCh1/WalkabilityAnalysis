"""Common map presentation and HTTP transport for the production Atlas."""
import base64
import gzip
import json
import math
import mimetypes
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, unquote, urlsplit
from pathlib import Path
import numpy as np
from pyproj import Transformer, datadir
from shapely.geometry import Point, mapping
from shapely.ops import transform
from ..study_service import read_boundary
from ..runtime import ROOT
from .timefields import Archive, SIDE
PIXEL=10

class MapData:
    def __init__(self, folder):
        datadir.append_data_dir(str(ROOT / 'data/proj'))
        manifest=json.loads((folder/'manifest.json').read_text())
        if manifest.get('format')==2:
            from .timefields import Archive as ContextArchive
            self.archive=ContextArchive(folder)
        else:
            raise ValueError('Production pipeline requires a verified format-2 archive')
        self.pixel=int(manifest.get('pixel_m',PIXEL))
        self.side=int(manifest.get('side',SIDE))
        self.type_lookup=None
        self.types_available=False
        self.lock = threading.Lock()  # Archive's decompression and correction LRUs are shared.
        self.to_bng = Transformer.from_crs(4326, 27700, always_xy=True)
        self.to_ll = Transformer.from_crs(27700, 4326, always_xy=True)
        self.to_web = Transformer.from_crs(27700, 3857, always_xy=True)
        self.origins = self.archive.d['origins']
        cols, rows = self.origins['col'], self.origins['row']
        self.left, self.bottom = int(cols.min()), int(rows.min())
        self.lookup = np.full((int(rows.max())-self.bottom+1, int(cols.max())-self.left+1), -1, dtype=np.int32)
        self.lookup[rows-self.bottom, cols-self.left] = np.arange(len(cols))
        self.boundary = read_boundary(ROOT / 'data/london/source/greater_london.gpkg', 'EPSG:27700')
        self.config = {
            'cache': folder.name,
            'manifest': self.archive.manifest,
            'boundary': mapping(transform(self.to_ll.transform, self.boundary.simplify(40))),
            'max_snap_m': 100,
            'pixel_m':self.pixel,'types_available':self.types_available,
            'type_lookup_matches_archive':self.type_lookup is not None,
        }

    def select(self, lon, lat, previous=-1):
        if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError('Invalid coordinates')
        x, y = self.to_bng.transform(lon, lat)
        if not (math.isfinite(x) and math.isfinite(y)) or not self.boundary.covers(Point(x, y)):
            return None
        # Keep the selected cell through a 3 m boundary band to avoid pointer jitter.
        if 0 <= previous < len(self.origins):
            old = self.origins[previous]
            if old['col']*self.pixel-3 <= x <= (old['col']+1)*self.pixel+3 and old['row']*self.pixel-3 <= y <= (old['row']+1)*self.pixel+3:
                return previous
        col, row = math.floor(x/self.pixel)-self.left, math.floor(y/self.pixel)-self.bottom
        h, w = self.lookup.shape
        if 0 <= col < w and 0 <= row < h and self.lookup[row, col] >= 0:
            return int(self.lookup[row, col])
        # In an empty land cell, select the nearest cached road origin within 100 m.
        search=math.ceil(100/self.pixel)
        patch = self.lookup[max(0,row-search):min(h,row+search+1), max(0,col-search):min(w,col+search+1)]
        candidates = patch[patch >= 0]
        if not len(candidates):
            return None
        roads = self.origins[candidates]
        distances = (roads['x']-x)**2 + (roads['y']-y)**2
        best = int(np.argmin(distances))
        return int(candidates[best]) if distances[best] <= 100**2 else None

    def query(self, lon, lat, previous=-1):
        start = time.perf_counter()
        i = self.select(lon, lat, previous)
        if i is None:
            return {'found': False, 'message': 'No cached road origin within 100 m inside Greater London.'}
        return self.render_origin(i, start)

    def render_origin(self, i, start=None, *, binary=False):
        start = time.perf_counter() if start is None else start
        with self.lock:
            values, low, high, requested = self.archive.query(i)
        origin = self.origins[i]
        lng, latitude = self.to_ll.transform(float(origin['x']), float(origin['y']))
        finite = np.isfinite(values)
        packed = np.where(finite, values, -1).astype('<f4')
        # A projected 8 x 8 mesh warps ONE raster texture, with no polygon seams.
        nx, ny = np.meshgrid(np.linspace(low[0], high[0], 9)*self.pixel, np.linspace(low[1], high[1], 9)*self.pixel)
        mx, my = self.to_web.transform(nx, ny)
        world = np.stack(((mx+20037508.342789244)/40075016.68557849*256,
                          (20037508.342789244-my)/40075016.68557849*256), axis=-1)
        def outline(lo, hi):
            xx = np.array([lo[0],hi[0],hi[0],lo[0],lo[0]])*self.pixel
            yy = np.array([lo[1],lo[1],hi[1],hi[1],lo[1]])*self.pixel
            a, b = self.to_ll.transform(xx, yy)
            return np.column_stack((b,a)).tolist()
        return {
            'found': True, 'origin': i, 'cell': [int(origin['col']),int(origin['row'])],
            'snapped': [latitude,lng], 'shape': list(values.shape),
            'low': low.tolist(), 'high': high.tolist(),
            **({'time_bytes': packed.tobytes()} if binary else {'times_f32': base64.b64encode(packed.tobytes()).decode()}),
            'mesh': world.reshape(-1,2).tolist(), 'mesh_side': 8,
            'nominal_outline': outline(requested, requested+self.side),
            'retained_outline': outline(low,high),
            'reachable': int(finite.sum()), 'max_seconds': float(values[finite].max()) if finite.any() else 0,
            'decode_ms': round((time.perf_counter()-start)*1000,2), 'routing_calls': 0,
            'spatial_type':int(self.type_lookup[i]) if self.type_lookup is not None else None,
        }

def make_handler(data):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args)>1 else '').startswith('5'):
                super().log_message(fmt, *args)

        def send_body(self, body, kind, status=200):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store' if kind.startswith('application/json') else 'no-cache')
            if len(body)>1024 and 'gzip' in self.headers.get('Accept-Encoding',''):
                body = gzip.compress(body, compresslevel=3)
                self.send_header('Content-Encoding','gzip')
                self.send_header('Vary','Accept-Encoding')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, value, status=200):
            self.send_body(json.dumps(value, allow_nan=False, separators=(',',':')).encode(), 'application/json',status)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                if url.path == '/api/config':
                    return self.json(data.config)
                if url.path == '/api/query':
                    q = parse_qs(url.query)
                    return self.json(data.query(float(q['lon'][0]),float(q['lat'][0]),int(q.get('previous',['-1'])[0])))
                if url.path == '/health':
                    return self.json({'ready':True,'cache':data.config['cache'],'origins':len(data.origins)})
                path = unquote(url.path)
                base = ROOT/'web/inner-ulez'
                if path.startswith('/shared/'):
                    base = ROOT/'web/shared'
                    relative = path[len('/shared/'):]
                    if not (relative.startswith('vendor/') or relative == 'magma.js'):
                        return self.json({'error':'Not found'},404)
                else:
                    relative = path.lstrip('/') or 'index.html'
                target = (base/relative).resolve()
                if not target.is_relative_to(base.resolve()) or not target.is_file():
                    return self.json({'error':'Not found'},404)
                body=target.read_bytes()
                self.send_body(body, mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
            except (KeyError, ValueError, OverflowError):
                self.json({'error':'Invalid request parameters'},400)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                print(f'Query failed: {exc}',file=sys.stderr,flush=True)
                self.json({'error':'Cache read failed; see server log'},500)
    return Handler

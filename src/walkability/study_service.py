"""Dataset-configured study masks over the existing London range engine."""
import json, math, sqlite3
from pathlib import Path
from shapely import from_wkb
from shapely.geometry import shape, mapping, Point
from shapely.ops import transform, unary_union
from pyproj import Transformer
from .range_service import RangeService
from .models import ValidationError
from .direction_color import direction_rgb

def decode(blob):
    envelope=(blob[3]>>1)&7
    return from_wkb(blob[8+{0:0,1:32,2:48,3:48,4:64}[envelope]:])

def read_boundary(path, target_crs):
    from pyproj import datadir
    from .runtime import ROOT
    datadir.append_data_dir(str(ROOT/'data/proj'))
    path=Path(path)
    if path.suffix.lower() in {'.geojson','.json'}:
        data=json.loads(path.read_text(encoding='utf-8'))
        geoms=[shape(f['geometry']) for f in data['features']] if data['type']=='FeatureCollection' else [shape(data.get('geometry',data))]
        crs='EPSG:4326'
    else:
        with sqlite3.connect(path) as db:
            table,column,srid=db.execute('SELECT table_name,column_name,srs_id FROM gpkg_geometry_columns').fetchone()
            geoms=[decode(row[0]) for row in db.execute(f'SELECT "{column}" FROM "{table}"')]
        crs=f'EPSG:{srid}'
    return transform(Transformer.from_crs(crs,target_crs,always_xy=True).transform,unary_union(geoms))

class StudyRangeService(RangeService):
    def __init__(self,root,config):
        self.config=config
        path=lambda key:root/config[key] if config.get(key) else None
        super().__init__(path('topology'),path('metric'),path('geometry'),path('crossings'),path('street_coverage'),path('network_filter'))
        self.mask=read_boundary(path('boundary'),config['crs'])
        self.boundary_geojson={'type':'FeatureCollection','features':[{'type':'Feature','properties':{'dataset':config['id']},'geometry':mapping(transform(self.unproject.transform,self.mask))}]}
        self.review_cache={}
        manifest=root/config['coverage_display_metadata'] if config.get('coverage_display_metadata') else None
        self.color_encoding=json.loads(manifest.read_text(encoding='utf-8')).get('color_encoding') if manifest and manifest.exists() else None

    def query(self,lat=None,lon=None,preset=None,include_band_geometry=False,scenario='baseline'):
        if preset:
            if preset!=self.preset['id']:raise ValidationError('Unknown dataset preset')
            lat,lon=self.preset['lat'],self.preset['lon']
        if lat is None or lon is None or not all(math.isfinite(v) for v in [lat,lon]):raise ValidationError('Supply finite coordinates')
        if not self.mask.covers(Point(*self.project.transform(lon,lat))):raise ValidationError('Choose a road inside this dataset study boundary.')
        raw=dict(super().query(lat,lon,preset,include_band_geometry,scenario),dataset_id=self.config['id'])
        if self.color_encoding:
            pc=dict(raw['pixel_coverage']);d=dict(pc['direction'])
            d['rgb']=direction_rgb(d['east_bias'],d['north_bias'],pc['percent'],self.color_encoding['shared_max_percent']).tolist()
            pc.update(direction=d,color_encoding=self.color_encoding);raw['pixel_coverage']=pc
        if not self.config.get('clip_results'):return raw
        key=(lat,lon,preset,include_band_geometry,scenario)
        if key in self.review_cache:return dict(self.review_cache[key],cache_hit=raw['cache_hit'],request_ms=raw['request_ms'])
        features=[]
        for f in raw['continuous']['features']:
            line=transform(self.project.transform,shape(f['geometry']));clip=line.intersection(self.mask)
            parts=[clip] if clip.geom_type=='LineString' else list(getattr(clip,'geoms',[]))
            prop=f['properties'];t0,t1=prop['time_start_s'],prop['time_end_s']
            for part in parts:
                if part.geom_type!='LineString' or part.length<1e-6:continue
                fractions=[line.project(Point(p))/line.length for p in part.coords];times=[t0+(t1-t0)*v for v in fractions]
                properties=dict(prop,reachable_length_m=part.length,time_start_s=times[0],time_end_s=times[-1],vertex_times_s=times,
                    start_fraction=prop['start_fraction']+(prop['end_fraction']-prop['start_fraction'])*fractions[0],
                    end_fraction=prop['start_fraction']+(prop['end_fraction']-prop['start_fraction'])*fractions[-1])
                features.append({'type':'Feature','properties':properties,'geometry':mapping(transform(self.unproject.transform,part))})
        bands=[]
        for threshold in [300,600,900]:
            length=0
            for f in features:
                p=f['properties'];a,b=sorted([p['time_start_s'],p['time_end_s']])
                fraction=float(threshold>=a) if abs(b-a)<1e-9 else max(0,min(1,(threshold-a)/(b-a)))
                length+=p['reachable_length_m']*fraction
            bands.append({'minutes':threshold//60,'network_length_m':round(length,3)})
        result=dict(raw,continuous={'type':'FeatureCollection','features':features},bands=bands,
            display_scope='Road intervals clipped to study polygon; pixel coverage uses the complete buffered circle.')
        self.review_cache[key]=result
        if len(self.review_cache)>12:self.review_cache.pop(next(iter(self.review_cache)))
        return result

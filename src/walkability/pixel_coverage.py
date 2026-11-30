"""Fixed-scale box occupancy of reachable roads within a theoretical walking disk.

This is a percentage at one scale, not a fitted fractal dimension. Grid cells are
closed 10 m boxes anchored at the projected CRS origin. A cell whose centre is
inside the disk counts once when any reachable road interval touches it.
"""
import math
import numpy as np
import shapely
from shapely.geometry import Point, mapping

PIXEL_M = 10.0
HORIZON_S = 900.0
REFERENCE_SPEED_MPS = 1.4


def road_pixel_coverage(lines, x, y, unproject, *, pixel_m=PIXEL_M,
                        radius_m=HORIZON_S * REFERENCE_SPEED_MPS, crs=None,
                        include_geometry=True):
    if not all(math.isfinite(v) for v in (x,y,pixel_m,radius_m)) or pixel_m<=0 or radius_m<=0:
        raise ValueError('Coverage needs finite metric coordinates and positive resolution/radius')
    # Inclusion of a boundary cell is determined by its centre, not by BBOX area.
    left=math.floor((x-radius_m)/pixel_m);bottom=math.floor((y-radius_m)/pixel_m)
    right=math.floor((x+radius_m)/pixel_m);top=math.floor((y+radius_m)/pixel_m)
    nx,ny=right-left+1,top-bottom+1
    if nx*ny>2_000_000:raise ValueError('Coverage grid exceeds the interactive cell limit')
    rows,cols=np.indices((ny,nx))
    xs=(cols+left+.5)*pixel_m;ys=(rows+bottom+.5)*pixel_m
    disk=((xs-x)**2+(ys-y)**2)<=radius_m**2+1e-8
    rr,cc=np.nonzero(disk)
    boxes=shapely.box((cc+left)*pixel_m,(rr+bottom)*pixel_m,
                      (cc+left+1)*pixel_m,(rr+bottom+1)*pixel_m)
    covered=np.zeros(disk.shape,dtype=bool)
    lines=list(lines)
    if lines:
        tree=shapely.STRtree(boxes)
        pairs=tree.query(lines,predicate='intersects')
        if pairs.size:
            indices=np.unique(pairs[1]);covered[rr[indices],cc[indices]]=True
    denominator=int(disk.sum());numerator=int(covered.sum())
    if not denominator:raise ValueError('No pixel centres in the theoretical disk')
    east=float(np.mean(xs[covered]-x)/radius_m) if numerator else 0.0
    north=float(np.mean(ys[covered]-y)/radius_m) if numerator else 0.0
    result={'method':'road-box-occupancy-v1','percent':100*numerator/denominator,
        'covered_pixels':numerator,'circle_pixels':denominator,'pixel_m':pixel_m,
        'radius_m':radius_m,'horizon_s':HORIZON_S,'reference_speed_mps':REFERENCE_SPEED_MPS,
        'covered_area_m2':numerator*pixel_m**2,'circle_pixel_area_m2':denominator*pixel_m**2,
        'theoretical_circle_area_m2':math.pi*radius_m**2,'crs':crs,
        'grid_origin_m':[0,0],'origin_projected':[float(x),float(y)],'grid_window':{'left_col':left,'bottom_row':bottom,'width':nx,'height':ny},
        'scope':'Full theoretical circle, including water and outside-study buffer; no land or study-mask clipping.',
        'cell_rule':'Centre inside circle; closed cell intersects a reachable road interval; count once. No road-width buffer or hull fill.',
        'runs':[]}
    result['direction']={'east_bias':east,'north_bias':north,'magnitude':math.hypot(east,north),
        'bearing_degrees':(math.degrees(math.atan2(east,north))+360)%360 if math.hypot(east,north)>1e-12 else None,
        'definition':'Centroid of covered pixel centres minus origin, divided by theoretical radius; projected grid east/north.',
        'unit_normal':[east,north,math.sqrt(max(0,1-east*east-north*north))]}
    runs=[]
    for row in range(ny):
        padded=np.r_[False,covered[row],False].astype(np.int8)
        starts=np.flatnonzero(np.diff(padded)==1);ends=np.flatnonzero(np.diff(padded)==-1)
        runs.extend([row,int(a),int(b-a)] for a,b in zip(starts,ends))
    result['runs']=runs
    if include_geometry:
        result['raster_geojson']=runs_geojson(result,unproject)
        theta=np.linspace(0,2*math.pi,257)
        lon,lat=unproject.transform(x+radius_m*np.cos(theta),y+radius_m*np.sin(theta))
        ring=[[float(a),float(b)] for a,b in zip(lon,lat)];ring[-1]=ring[0]
        result['circle_geojson']={'type':'Feature','properties':{'radius_m':radius_m},'geometry':{'type':'Polygon','coordinates':[ring]}}
    return result


def runs_geojson(result,unproject):
    window=result['grid_window'];pixel=result['pixel_m'];features=[]
    for row,col,count in result['runs']:
        x=(window['left_col']+col)*pixel;y=(window['bottom_row']+row)*pixel
        lon,lat=unproject.transform([x,x+count*pixel,x+count*pixel,x,x],[y,y,y+pixel,y+pixel,y])
        features.append({'type':'Feature','properties':{'pixels':count,'row':row,'col':col},
                         'geometry':{'type':'Polygon','coordinates':[[[a,b] for a,b in zip(lon,lat)]]}})
    return {'type':'FeatureCollection','features':features}

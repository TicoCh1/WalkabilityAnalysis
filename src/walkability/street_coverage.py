"""Geometry-only parallel interval mapping; never modifies the routing graph."""
from __future__ import annotations

from collections import defaultdict, OrderedDict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from .crossings import file_stamp
from .osm_policy import ROAD_CLASSES, grade
from .models import ValidationError

POLICY = {'version':'street-coverage-v1','piece_m':10.0,'angle_degrees':15.0,
          'major_offset_m':40.0,'minor_offset_m':25.0,'sidewalk_offset_m':15.0,
          'identity':'same normalized name or street:name; same grade and bridge/tunnel status',
          'unmatched':'retain original length','semantics':'coverage along at least one mapped line, not both sidewalks'}
PRIORITY = {'motorway':80,'trunk':70,'primary':60,'secondary':50,'tertiary':40,
            'residential':30,'unclassified':25,'living_street':20,'pedestrian':15}


def street_identity(tags):
    kind=tags.get('highway','')
    sidewalk=kind=='footway' and tags.get('footway')=='sidewalk'
    if not (kind in ROAD_CLASSES or kind=='pedestrian' or sidewalk):return None
    name=' '.join((tags.get('street:name') or tags.get('name') or '').casefold().split())
    if not name or name in {'yes','unknown','unnamed','no'}:return None
    level=grade(tags)
    structure=tuple(tags.get(k,'no') not in {'no','false','0',''} for k in ('bridge','tunnel','indoor'))
    return json.dumps((name,level,structure),separators=(',',':'))


def offset_limit(kind):
    kind=kind.removesuffix('_link')
    if kind in {'motorway','trunk','primary','secondary'}:return POLICY['major_offset_m']
    if kind in {'tertiary','residential','unclassified'}:return POLICY['minor_offset_m']
    return POLICY['sidewalk_offset_m']


def pieces(coordinates):
    """Straight pieces preserve vertices and absolute source chainage."""
    chain=0.0
    for a,b in zip(coordinates,coordinates[1:]):
        length=math.dist(a,b)
        if length<1e-10:continue
        count=max(1,math.ceil(length/POLICY['piece_m']))
        for i in range(count):
            p=(a[0]+(b[0]-a[0])*i/count,a[1]+(b[1]-a[1])*i/count)
            q=(a[0]+(b[0]-a[0])*(i+1)/count,a[1]+(b[1]-a[1])*(i+1)/count)
            yield p,q,chain+length*i/count,length/count
        chain+=length


def cell(point):return math.floor(point[0]/50),math.floor(point[1]/50)


class CorridorMatcher:
    """Greedy direct-to-retained-reference mapping, with no transitive collapse.

    One instance per street identity and grade. Only unmatched source portions
    become anchors; already mapped portions can never suppress another street.
    """
    def __init__(self):
        self.anchors=[];self.grid=defaultdict(list)

    def add_anchor(self,pid,p,q,chain,limit):
        length=math.dist(p,q)
        if length<1e-8:return
        item=(pid,p,(q[0]-p[0])/length,(q[1]-p[1])/length,length,chain,limit)
        idx=len(self.anchors);self.anchors.append(item)
        self.grid[cell(((p[0]+q[0])/2,(p[1]+q[1])/2))].append(idx)

    def map_line(self,pid,coordinates,kind):
        """Return changed [source metres, target metres] intervals only."""
        changes=[];limit=offset_limit(kind)
        for p,q,chain,length in pieces(coordinates):
            dx=(q[0]-p[0])/length;dy=(q[1]-p[1])/length
            cx,cy=cell(((p[0]+q[0])/2,(p[1]+q[1])/2));options=[]
            for gx in range(cx-1,cx+2):
                for gy in range(cy-1,cy+2):
                    for idx in self.grid.get((gx,gy),()):
                        target,origin,tx,ty,span,start,other_limit=self.anchors[idx]
                        if target==pid:continue
                        slope=dx*tx+dy*ty
                        if abs(slope)<math.cos(math.radians(POLICY['angle_degrees'])):continue
                        u=(p[0]-origin[0])*tx+(p[1]-origin[1])*ty
                        lo,hi=sorted((-u/slope,(span-u)/slope))
                        lo=max(0.0,lo);hi=min(length,hi)
                        if hi-lo<1e-7:continue
                        offset=min(limit,other_limit)
                        lateral=max(abs(-(p[0]+dx*s-origin[0])*ty+(p[1]+dy*s-origin[1])*tx) for s in (lo,hi))
                        if lateral>offset:continue
                        options.append((lo,hi,lateral,idx,u,slope,start,target))
            cuts=sorted({0.0,length,*(x for o in options for x in o[:2])})
            new_anchors=[]
            for lo,hi in zip(cuts,cuts[1:]):
                if hi-lo<1e-7:continue
                mid=(lo+hi)/2
                eligible=[o for o in options if o[0]-1e-8<=mid<=o[1]+1e-8]
                if eligible:
                    _,_,_,_,u,slope,start,target=min(eligible,key=lambda o:(o[2],o[3]))
                    changes.append((chain+lo,chain+hi,target,start+u+slope*lo,start+u+slope*hi))
                else:
                    new_anchors.append(((p[0]+dx*lo,p[1]+dy*lo),(p[0]+dx*hi,p[1]+dy*hi),chain+lo))
            for a,b,start in new_anchors:self.add_anchor(pid,a,b,start,limit)
        return changes


def projected_intervals(pid,a,b,mappings):
    """Map absolute source metres, retaining all unmatched pieces identically."""
    cursor=a
    for lo,hi,target,u,v in mappings:
        if hi<=a:continue
        if lo>=b:break
        left=max(a,lo);right=min(b,hi)
        if left>cursor+1e-8:yield pid,cursor,left
        if right>left:
            x=u+(v-u)*(left-lo)/(hi-lo);y=u+(v-u)*(right-lo)/(hi-lo)
            yield target,min(x,y),max(x,y)
            cursor=max(cursor,right)
    if b>cursor+1e-8:yield pid,cursor,b


def union_length(intervals):
    total=0.0
    for spans in intervals.values():
        end=-math.inf
        for a,b in sorted(spans):
            total+=max(0.0,b-max(a,end));end=max(end,b)
    return total


class StreetCoverage:
    def __init__(self,path,network,geometry):
        self.path=Path(path)
        with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            self.metadata=json.loads(db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])
        if self.metadata['status']!='ready' or self.metadata['policy']!=POLICY:raise ValidationError('Street coverage cache policy mismatch')
        for name,source in [('network',network),('geometry',geometry)]:
            if self.metadata['sources'][name]!=file_stamp(source):raise ValidationError('Street coverage source snapshot changed')
        self.cache=OrderedDict()

    def mappings(self,ids):
        ids=list(dict.fromkeys(ids));missing=[pid for pid in ids if pid not in self.cache]
        fresh={pid:[] for pid in missing}
        if missing:
            with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                for i in range(0,len(missing),400):
                    batch=missing[i:i+400]
                    for pid,a,b,target,u,v in db.execute('SELECT physical_id,a,b,target,u,v FROM mappings WHERE physical_id IN ('+','.join('?' for _ in batch)+') ORDER BY physical_id,a',batch):
                        fresh[pid].append((a,b,target,u,v))
        result={}
        for pid in ids:
            if pid in fresh:self.cache[pid]=fresh[pid]
            self.cache.move_to_end(pid);result[pid]=self.cache[pid]
        while len(self.cache)>60000:self.cache.popitem(last=False)
        return result

    def measure(self,intervals,geometry,thresholds):
        mappings=self.mappings(row[0] for row in intervals)
        buckets=[defaultdict(list) for _ in thresholds]
        matched=[0.0 for _ in thresholds]
        for pid,reference,a,b,ta,tb in intervals:
            for i,threshold in enumerate(thresholds):
                if min(ta,tb)>threshold:continue
                left,right=a,b
                if max(ta,tb)>threshold:
                    cut=a+(b-a)*(threshold-ta)/(tb-ta)
                    if ta<tb:right=cut
                    else:left=cut
                if reference.from_node!=geometry[pid][0]:left,right=1-right,1-left
                left*=reference.length_m;right*=reference.length_m
                for target,u,v in projected_intervals(pid,left,right,mappings[pid]):
                    buckets[i][target].append((u,v))
                for lo,hi,_,_,_ in mappings[pid]:matched[i]+=max(0,min(right,hi)-max(left,lo))
        return [{'street_coverage_m':round(union_length(spans),3),'mapped_parallel_length_m':round(matched[i],3)} for i,spans in enumerate(buckets)]

    def info(self):
        return {'cache_id':self.metadata['cache_id'],'method':POLICY['version'],
                'semantics':POLICY['semantics'],'unmatched':'Original line length retained; unnamed or ambiguous parallels may remain.',
                'routing_changed':False}

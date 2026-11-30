"""Experimental crossing wait, separate from the immutable baseline metric.

FHWA-RD-98-107 section 4.2: single-person gap acceptance and r^2/(2C).
Local defaults are scenarios, never calibrated observations. No preference cost.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
import json
import math
from pathlib import Path
import re
import sqlite3

from .osm_policy import ROAD_CLASSES, width_metres, walking_directions
from .models import Dataset, ValidationError
from .routing import PedestrianGraph


def positive(value, name, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValidationError(f"Invalid {name}")
    return value


def validate_config(config):
    for key in ('walking_speed_mps','lane_width_m','max_wait_s'):positive(config[key],key)
    positive(config['startup_s'],'startup_s',zero=True)
    for key in ('intercept_s', 'seconds_per_vph'):
        positive(config['zebra_regression'][key],key,zero=True)
    for values in config['road_defaults'].values():
        positive(values['lanes'],'lanes');positive(values['flow_vph'],'flow_vph',zero=True)
    for values in config['scenarios'].values():
        positive(values['flow_multiplier'],'flow_multiplier',zero=True)
        positive(values['cycle_s'],'cycle_s');positive(values['walk_s'],'walk_s',zero=True)
        if values['walk_s']>values['cycle_s']:raise ValidationError('WALK exceeds signal cycle')


def gap_wait(width_m, speed_mps, startup_s, flow_vph, cap_s):
    """Expected wait for a fixed acceptable gap in Poisson, non-yielding traffic.

    No transverse travel time is added here; it already exists in edge length.
    Return bounded wait, critical gap, and an explicit cap flag.
    """
    positive(width_m,'width');positive(speed_mps,'speed');positive(startup_s,'startup',True)
    positive(flow_vph,'flow',True);positive(cap_s,'cap')
    tau=width_m/speed_mps+startup_s
    q=flow_vph/3600
    if not q:return 0.0,tau,False
    x=q*tau
    # Test the cap without risking overflow at implausibly large q or width.
    if x>math.log1p(q*(cap_s+tau)):return cap_s,tau,True
    wait=q*tau*tau*(.5+x/6+x*x/24) if x<1e-5 else (math.expm1(x)-x)/q
    return min(wait,cap_s),tau,wait>cap_s


def classify_control(tags):
    if tags.get('crossing:signals')=='yes' or tags.get('crossing') in {'traffic_signals','pelican','toucan','puffin'} or tags.get('crossing_ref') in {'pelican','toucan','puffin'}:
        return 'signal'
    if tags.get('crossing:markings')=='zebra' or tags.get('crossing_ref')=='zebra' or tags.get('crossing')=='zebra':
        return 'zebra'
    if tags.get('crossing:signals')=='no' or tags.get('crossing') in {'uncontrolled','unmarked','marked'}:
        return 'gap'
    return 'unknown'


def road_inputs(tags, config):
    kind=tags.get('highway','').removesuffix('_link')
    defaults=config['road_defaults'].get(kind,config['road_defaults']['default'])
    width,source=width_metres(tags)
    if width and not .5<=float(width)<=100:width,source='',''
    if width:return float(width),'osm_'+source,defaults['flow_vph']
    lanes=tags.get('lanes','')
    if re.fullmatch(r'\d+(?:\.\d+)?',lanes) and 0<float(lanes)<=20:
        return float(lanes)*config['lane_width_m'],'osm_lanes_assumed_lane_width',defaults['flow_vph']
    count=1 if tags.get('oneway') in {'yes','1','-1','true'} else defaults['lanes']
    return count*config['lane_width_m'],'assumed_road_class_width',defaults['flow_vph']


def estimate(event, config, scenario):
    params=config['scenarios'][scenario]
    control=event['control']
    if control=='signal':
        wait=(params['cycle_s']-params['walk_s'])**2/(2*params['cycle_s'])
        return {'wait_s':min(wait,config['max_wait_s']),'capped':wait>config['max_wait_s'],
                'method':'uniform_signal_arrival','cycle_s':params['cycle_s'],'walk_s':params['walk_s']}
    if control=='zebra':
        flow=event['flow_vph']*params['flow_multiplier']
        regression=config['zebra_regression']
        wait=regression['intercept_s']+regression['seconds_per_vph']*flow
        return {'wait_s':min(wait,config['max_wait_s']),'capped':wait>config['max_wait_s'],
                'flow_vph':flow,'method':'goldschmidt_1977_eq12_unvalidated_transfer'}
    flow=event['flow_vph']*params['flow_multiplier']
    wait,tau,capped=gap_wait(event['width_m'],config['walking_speed_mps'],config['startup_s'],flow,config['max_wait_s'])
    return {'wait_s':wait,'capped':capped,'critical_gap_s':tau,'flow_vph':flow,
            'method':'poisson_gap' if control=='gap' else 'assumed_gap_unknown_control'}


def file_stamp(path):
    p=Path(path).resolve();s=p.stat()
    return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}


def build(osm_path, network_path, metric_manifest, config, output):
    """Associate explicit crossing paths via SHARED OSM nodes, never proximity.

    Charge one incoming crossing arc at each unambiguous road intersection.
    Require crossing approaches on both sides in the source way. Multi-road
    nodes, grade mismatches and multi-stage ways are excluded for review.
    """
    validate_config(config)
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    stamps=[file_stamp(p) for p in (osm_path,network_path,metric_manifest)]
    manifest=json.loads(Path(metric_manifest).read_text(encoding='utf-8'))
    counts=Counter();crossings={};refs_used=set();road_at=defaultdict(list)
    with closing(sqlite3.connect(Path(osm_path).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for wid,refs,tags in db.execute("SELECT id,refs,tags FROM ways WHERE json_extract(tags,'$.footway')='crossing' OR json_extract(tags,'$.path')='crossing'"):
            tags=json.loads(tags);refs=json.loads(refs)
            refs=[r for i,r in enumerate(refs) if i==0 or r!=refs[i-1]]
            counts['explicit_crossing_ways']+=1
            if not any(walking_directions(tags)[:2]):counts['not_walkable']+=1;continue
            if tags.get('bridge','no') not in {'no','false','0',''} or tags.get('tunnel','no') not in {'no','false','0',''}:
                counts['grade_separated_skipped']+=1;continue
            crossings[wid]=(refs,tags);refs_used.update(refs)
        for wid,packed,raw_tags in db.execute('SELECT id,refs,tags FROM ways'):
            tags=json.loads(raw_tags)
            if tags.get('highway') not in ROAD_CLASSES-{'motorway','motorway_link'}:continue
            # Several source ways may merely be split pieces of the same road.
            for ref in set(json.loads(packed)).intersection(refs_used):road_at[ref].append((wid,tags))
        controls={}
        for ref,raw_tags in db.execute("SELECT id,tags FROM nodes WHERE tags!='{}'"):
            if ref in refs_used:controls[ref]=json.loads(raw_tags)
    candidates={}
    for wid,(refs,tags) in crossings.items():
        contacts=[(i,ref) for i,ref in enumerate(refs) if ref in road_at]
        if len(contacts)!=1:
            counts['no_shared_road' if not contacts else 'multiple_contacts_skipped']+=1;continue
        i,ref=contacts[0]
        if i==0 or i==len(refs)-1:counts['half_crossing_skipped']+=1;continue
        roads=road_at[ref]
        signatures={(t.get('name',''),t.get('ref',''),t.get('highway',''),*road_inputs(t,config)) for _,t in roads}
        if len(signatures)!=1:counts['ambiguous_road_node_skipped']+=1;continue
        # Two unrelated unnamed roads of identical class cannot be distinguished.
        if len(roads)>1 and not roads[0][1].get('name') and not roads[0][1].get('ref'):
            counts['ambiguous_road_node_skipped']+=1;continue
        if any(t.get('layer','0')!=tags.get('layer','0') or t.get('level','0')!=tags.get('level','0') for _,t in roads):
            counts['grade_mismatch_skipped']+=1;continue
        node_tags=controls.get(ref,{})
        # Conflicting explicit controls need manual review, not silent precedence.
        ct,cn=classify_control(tags),classify_control(node_tags)
        if ct!='unknown' and cn!='unknown' and ct!=cn:counts['conflicting_control_skipped']+=1;continue
        width,source,flow=road_inputs(roads[0][1],config)
        candidates[wid]={'event_id':f'crossing_{wid}_{ref}','osm_way_id':wid,'osm_node_id':ref,
                         'road_way_ids':[w for w,_ in roads],'road_class':roads[0][1]['highway'],
                         'width_m':width,'width_source':source,'flow_vph':flow,'flow_source':'assumed_road_class',
                         'control':cn if cn!='unknown' else ct,'edge_ids':[],
                         'attachment':'incoming_crossing_arc_entry','status':'uncalibrated_scenario'}
    with closing(sqlite3.connect(Path(network_path).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for eid,physical,to_id in db.execute('SELECT edge_id,physical_id,to_id FROM edges WHERE allowed=1'):
            # Physical identifiers are generated by the OSM node-ID adapter.
            wid=int(physical.split('_',1)[0][3:])
            event=candidates.get(wid)
            if event and to_id==f"osm{event['osm_node_id']}":event['edge_ids'].append(eid)
    events=[]
    for event in candidates.values():
        if len(event['edge_ids'])!=2:
            counts['incomplete_or_restricted_approaches_skipped']+=1;continue
        event['estimates']={s:estimate(event,config,s) for s in config['scenarios']}
        events.append(event)
    counts['modelled_events']=len(events);counts['penalized_directed_arcs']=sum(len(e['edge_ids']) for e in events)
    if stamps!=[file_stamp(p) for p in (osm_path,network_path,metric_manifest)]:raise ValidationError('Source changed during build')
    artifact={'schema_version':1,'model_id':config['model_id'],'network_version':manifest['source']['network_version'],
              'metric_id':manifest['artifact_id'],'sources':stamps,'config':config,'counts':dict(counts),'events':events,
              'coverage':'Explicit two-sided crossing ways with one unambiguous shared road node only; road-centreline bypasses remain possible.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(artifact,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
    return artifact


class CrossingModel:
    def __init__(self,path,network,manifest):
        self.path=Path(path)
        self.data=json.loads(self.path.read_text(encoding='utf-8'))
        if self.data['schema_version']!=1 or self.data['metric_id']!=manifest['artifact_id'] or self.data['network_version']!=manifest['source']['network_version']:
            raise ValidationError('Crossing model snapshot mismatch')
        if self.data['sources'][1]!=file_stamp(network):raise ValidationError('Crossing model road snapshot changed')
        validate_config(self.data['config'])
        self.penalties={}
        for scenario in self.data['config']['scenarios']:
            values=defaultdict(float)
            for event in self.data['events']:
                wait=positive(event['estimates'][scenario]['wait_s'],'wait',True)
                for edge in event['edge_ids']:values[edge]+=wait
            self.penalties[scenario]=dict(values)

    def apply(self,graph,scenario):
        if scenario not in self.penalties:raise ValidationError('Unknown crossing scenario')
        penalties=self.penalties[scenario]
        edges={eid:replace(e,entry_delay_s=e.entry_delay_s+penalties[eid]) if eid in penalties else e
               for eid,e in graph.dataset.edges.items()}
        dataset=graph.dataset
        return PedestrianGraph(Dataset(dataset.manifest,dataset.nodes,edges,dataset.origins,dataset.pois,dataset.entrances),graph.profile)

    def info(self,scenario):
        return {'scenario':scenario,'model_id':self.data['model_id'],'status':'uncalibrated_scenario',
                'coverage':self.data['coverage'],'modelled_events':self.data['counts']['modelled_events'],
                'semantics':'Walking time plus scenario expected waits; not observed or real-time signal delay.'}

"""Reversible removal of whole, short weak components of a pedestrian graph."""
import math
from collections import defaultdict


def short_components(roads, maximum_length_m=50.0):
    """roads: unique (physical_id, from_node, to_node, length_m), eligible only.

    Connectivity uses node identity, never coordinate proximity. A whole component
    must fit the threshold, so short branches of retained networks survive.
    The largest component by length is always retained (also in small test graphs).
    """
    if not math.isfinite(maximum_length_m) or maximum_length_m<0:
        raise ValueError('Component length threshold must be finite and nonnegative')
    parent={};sizes={};seen=set();roads=list(roads)
    def find(node):
        if node not in parent:parent[node]=node;sizes[node]=1
        while parent[node]!=node:
            parent[node]=parent[parent[node]];node=parent[node]
        return node
    for pid,u,v,length in roads:
        if pid in seen:raise ValueError('Duplicate physical road: '+str(pid))
        if not math.isfinite(length) or length<0:raise ValueError('Invalid road length')
        seen.add(pid);a,b=find(u),find(v)
        if a!=b:
            if sizes[a]<sizes[b]:a,b=b,a
            parent[b]=a;sizes[a]+=sizes[b]
    groups=defaultdict(list)
    for road in roads:groups[find(road[1])].append(road)
    result=[]
    for root,members in groups.items():
        ids=sorted(r[0] for r in members)
        result.append({'component_id':ids[0],'physical_ids':ids,'physical_roads':len(ids),
            'nodes':sizes[root],'total_length_m':math.fsum(r[3] for r in members)})
    result.sort(key=lambda r:(-r['total_length_m'],r['component_id']))
    for i,row in enumerate(result):row['excluded']=i>0 and row['total_length_m']<=maximum_length_m
    return result

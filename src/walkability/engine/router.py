"""Native bounded routing with the same Label and interior-origin contract."""
import ctypes as ct
import weakref
import numpy as np
from ..models import finite
from ..routing import Label
from .native import build

EDGE=np.dtype([('u','<u4'),('v','<u4'),('id','<u4'),('pad','<u4'),('move','<f8'),('delay','<f8'),('length','<f8')])

class NativeRouter:
    name='cpp-bounded-dijkstra-v2'
    def __init__(self,graph):
        self.graph=weakref.proxy(graph);self.names=sorted(graph.dataset.nodes);self.nodes={n:i for i,n in enumerate(self.names)}
        self.edges=sorted(graph.dataset.edges);self.edge_ids={e:i for i,e in enumerate(self.edges)}
        rows=[]
        for name in self.names:
            for e in graph.outgoing[name]:
                rows.append((self.nodes[e.from_node],self.nodes[e.to_node],self.edge_ids[e.edge_id],0,
                    graph.movement[e.edge_id],graph.delays[e.edge_id],e.length_m))
        arcs=np.array(rows,dtype=EDGE)
        self.dll=ct.CDLL(str(build('route')))
        self.dll.route_create.argtypes=[ct.c_uint32,ct.c_uint32,ct.c_void_p];self.dll.route_create.restype=ct.c_void_p
        self.dll.route_destroy.argtypes=[ct.c_void_p]
        self.dll.route_search.argtypes=[ct.c_void_p,ct.c_uint32,*([ct.c_void_p]*4),ct.c_double,*([ct.c_void_p]*4)]
        self.dll.route_search.restype=ct.c_int
        self.model=self.dll.route_create(len(self.names),len(arcs),arcs.ctypes.data)
        if not self.model:raise ValueError('Invalid native graph')
    def close(self):
        if getattr(self,'model',None):self.dll.route_destroy(self.model);self.model=None
    def __del__(self):self.close()
    def search(self,origin,horizon_s):
        finite(horizon_s,'horizon_s',positive=True)
        seeds=self.graph.seeds(origin)
        n=np.array([self.nodes[k] for k in seeds],dtype='u4')
        t=np.array([v.time_s for v in seeds.values()],dtype='f8');d=np.array([v.network_distance_m for v in seeds.values()],dtype='f8')
        e=np.array([self.edge_ids.get(v.via_edge_id,-1) for v in seeds.values()],dtype='i4')
        times=np.empty(len(self.names),'f8');dist=np.empty_like(times);parent=np.empty(len(times),'i4');via=np.empty_like(parent)
        result=self.dll.route_search(self.model,len(n),n.ctypes.data,t.ctypes.data,d.ctypes.data,e.ctypes.data,horizon_s,
            times.ctypes.data,dist.ctypes.data,parent.ctypes.data,via.ctypes.data)
        if result:raise RuntimeError('Native search failed: '+str(result))
        return {self.names[i]:Label(float(times[i]),float(dist[i]),self.names[parent[i]] if parent[i]>=0 else None,
            self.edges[via[i]] if via[i]>=0 else None) for i in np.flatnonzero(np.isfinite(times))}

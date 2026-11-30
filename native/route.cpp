#include "routing_core.h"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
struct Edge{U u,v,id,pad;double move,delay,length;};
struct Model{U nodes;std::vector<Edge> edges;std::vector<U> offsets,ids;};
API void* route_create(U nodes,U count,const Edge* edges){try{
 auto m=new Model();m->nodes=nodes;m->edges.assign(edges,edges+count);m->offsets.assign(nodes+1,0);
 for(const auto& a:m->edges){if(a.u>=nodes||a.v>=nodes||!(a.move>0)||!(a.delay>=0)||!(a.length>=0)||!std::isfinite(a.move+a.delay)||!std::isfinite(a.length)){delete m;return nullptr;}m->offsets[a.u+1]++;}
 for(U i=1;i<=nodes;i++)m->offsets[i]+=m->offsets[i-1];auto next=m->offsets;m->ids.resize(count);
 for(U i=0;i<count;i++)m->ids[next[m->edges[i].u]++]=i;return m;
 }catch(...){return nullptr;}}
API void route_destroy(void* p){delete static_cast<Model*>(p);}
API int route_search(void* p,U seed_count,const U* seed_nodes,const double* seed_times,const double* seed_distances,
 const int32_t* seed_edges,double horizon,double* times,double* distances,int32_t* parent,int32_t* via){try{
 auto& m=*static_cast<Model*>(p);const double inf=std::numeric_limits<double>::infinity();
 std::fill(times,times+m.nodes,inf);std::fill(distances,distances+m.nodes,inf);std::fill(parent,parent+m.nodes,-1);std::fill(via,via+m.nodes,-1);
 using Item=std::tuple<double,double,U>;std::vector<Item> heap;std::greater<Item> cmp;
 auto push=[&](U n,double t,double d,int32_t from,int32_t edge){
  if(t<=horizon&&std::tie(t,d)<std::tie(times[n],distances[n])){times[n]=t;distances[n]=d;parent[n]=from;via[n]=edge;heap.emplace_back(t,d,n);std::push_heap(heap.begin(),heap.end(),cmp);}
 };
 for(U i=0;i<seed_count;i++){if(seed_nodes[i]>=m.nodes)return -1;push(seed_nodes[i],seed_times[i],seed_distances[i],-1,seed_edges[i]);}
 while(!heap.empty()){
  std::pop_heap(heap.begin(),heap.end(),cmp);auto [t,d,n]=heap.back();heap.pop_back();if(t!=times[n]||d!=distances[n])continue;
  for(U j=m.offsets[n];j<m.offsets[n+1];j++){const auto& a=m.edges[m.ids[j]];push(a.v,t+a.move+a.delay,d+a.length,n,a.id);}
 }
 return 0;
 }catch(...){return -2;}}

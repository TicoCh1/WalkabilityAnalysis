// Exact float64 cell minima for distance-prediction/residual experiments.
// Independent time and shortest-geometric-length modes; no value quantization.
#define main directional_coverage_main
#include "directional_coverage.cpp"
#undef main
#include <stdexcept>
#include <io.h>
#include <fcntl.h>
#include "context_field_pack.h"
#include <barrier>
#include <bit>
#include <numeric>
#include <exception>
#include <mutex>

template<class T> void receive(T* p,size_t n){if(!std::cin.read(reinterpret_cast<char*>(p),n*sizeof(T)))throw std::runtime_error("Truncated request");}
template<class T> void emit(const T* p,size_t n){std::cout.write(reinterpret_cast<const char*>(p),n*sizeof(T));}

// Exact monotone IEEE-754 keys: radix redistribution replaces comparison-heap work.
// Equal-time nodes retain the original ascending node-ID tie order.
struct ContextHeap {
 using Item=std::pair<uint64_t,U>;std::array<std::vector<Item>,65> buckets;
 std::vector<U> equal;uint64_t last=0,occupied=0;size_t size=0;
 explicit ContextHeap(U){}
 static U index(uint64_t key,uint64_t base){return U(64-std::countl_zero(key^base));}
 void clear(U){for(auto& b:buckets)b.clear();equal.clear();last=0;occupied=0;size=0;}
 bool empty()const{return size==0;}
 void place(Item item){U k=index(item.first,last);if(!k){equal.push_back(item.second);std::push_heap(equal.begin(),equal.end(),std::greater<U>());}
  else{buckets[k].push_back(item);occupied|=uint64_t(1)<<(k-1);}}
 void push(U node,double time){uint64_t key=std::bit_cast<uint64_t>(time);if(key<last)throw std::runtime_error("Non-monotone routing cost");place({key,node});++size;}
 std::pair<double,U> pop(){
  if(equal.empty()){
   U k=U(std::countr_zero(occupied)+1);auto& source=buckets[k];last=UINT64_MAX;
   for(auto item:source)last=std::min(last,item.first);occupied&=~(uint64_t(1)<<(k-1));
   for(auto item:source)place(item);source.clear();
  }
  std::pop_heap(equal.begin(),equal.end(),std::greater<U>());U node=equal.back();equal.pop_back();--size;
  return {std::bit_cast<double>(last),node};
 }
};
struct ContextRouteArc{U v;double delay,move;};
struct ContextCellRef{U physical;uint64_t visit;};
struct ContextCell{int x,y;};
struct ContextRow{int y;U begin,end;};

int main(int argc,char**argv){try{
 _setmode(_fileno(stdin), _O_BINARY);_setmode(_fileno(stdout), _O_BINARY);
 if(argc!=7&&argc!=8&&argc!=9)throw std::runtime_error("graph.bin cells.bin side_cells pixel_m time|distance codec [threads] [bounds] required");
 const bool emitBounds=argc==9;
 if(emitBounds&&std::string(argv[8])!="bounds")throw std::runtime_error("Unknown field metadata mode");
 const int side=argc>=4?std::stoi(argv[3]):100,half=side/2;
 const double pixel=std::stod(argv[4]);
 const std::string metric=argv[5];if(metric!="time"&&metric!="distance")throw std::runtime_error("Invalid metric");
 if(!(pixel>0))throw std::runtime_error("Invalid pixel size");
 if(side<2||side>400||side%2)throw std::runtime_error("Invalid window size");
 ContextFieldPacker packer(argv[6]); Graph g(argv[1]);
 if(metric=="distance"){
  std::vector<double> lengths(g.np);
  for(U p=0;p<g.np;p++)for(auto j=g.offsets[p]+1;j<g.offsets[p+1];j++)
   lengths[p]+=std::hypot(g.points[j].x-g.points[j-1].x,g.points[j].y-g.points[j-1].y);
  for(auto& a:g.arcs){a.move=lengths[a.p];a.delay=0.;}
 }
 // Routing fields need topology and road visits, not source polyline vertices.
 g.nodes.clear();g.nodes.shrink_to_fit();g.points.clear();g.points.shrink_to_fit();g.offsets.clear();g.offsets.shrink_to_fit();
 Cache c;std::ifstream cf(argv[2],std::ios::binary);uint64_t ch[3];read(cf,ch,3);
 if(ch[0]>UINT32_MAX||ch[1]!=uint64_t(g.np)+1)throw std::runtime_error("Invalid road-cell index dimensions");
 c.centres.resize(ch[0]);c.offsets.resize(ch[1]);c.visits.resize(ch[2]);
 read(cf,c.centres.data(),ch[0]);read(cf,c.offsets.data(),ch[1]);read(cf,c.visits.data(),ch[2]);
 U n;receive(&n,1);std::vector<Origin> origins(n);receive(origins.data(),n);
 std::vector<U> adj(g.nn+1),rev(g.nn+1),physical(g.np*2,UINT32_MAX);
 for(U i=0;i<g.na;i++){auto a=g.arcs[i];adj[a.u+1]++;rev[a.v+1]++;physical[a.p*2+(a.forward?0:1)]=i;}
 for(U i=1;i<=g.nn;i++){adj[i]+=adj[i-1];rev[i]+=rev[i-1];}
 auto next=adj,back=rev;std::vector<U> arcs(g.na),reverse(g.na);
 for(U i=0;i<g.na;i++){arcs[next[g.arcs[i].u]++]=i;reverse[back[g.arcs[i].v]++]=g.arcs[i].u;}
 // Exact directed reachability lets target-limited Dijkstra stop even when
 // some roads in the window are disconnected or one-way unreachable.
 std::vector<uint8_t> visited(g.nn);std::vector<U> order;order.reserve(g.nn);
 for(U root=0;root<g.nn;root++)if(!visited[root]){
  std::vector<std::pair<U,U>> stack{{root,adj[root]}};visited[root]=1;
  while(!stack.empty()){auto& [v,k]=stack.back();
   if(k==adj[v+1]){order.push_back(v);stack.pop_back();continue;}
   U w=g.arcs[arcs[k++]].v;if(!visited[w]){visited[w]=1;stack.emplace_back(w,adj[w]);}
  }
 }
 std::vector<U> component(g.nn,UINT32_MAX);U nc=0;
 for(auto it=order.rbegin();it!=order.rend();it++)if(component[*it]==UINT32_MAX){
  std::vector<U> stack{*it};component[*it]=nc;
  while(!stack.empty()){U v=stack.back();stack.pop_back();for(U k=rev[v];k<rev[v+1];k++){U w=reverse[k];if(component[w]==UINT32_MAX){component[w]=nc;stack.push_back(w);}}}nc++;
 }
 std::vector<std::vector<U>> dag(nc);
 for(auto a:g.arcs)if(component[a.u]!=component[a.v])dag[component[a.u]].push_back(component[a.v]);
 for(auto& v:dag){std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());}
 visited.clear();visited.shrink_to_fit();order.clear();order.shrink_to_fit();
 rev.clear();rev.shrink_to_fit();reverse.clear();reverse.shrink_to_fit();back.clear();back.shrink_to_fit();next.clear();next.shrink_to_fit();
 const U workers=argc>=8?std::stoul(argv[7]):4;constexpr U batch=64;
 if(workers<1||workers>16)throw std::runtime_error("Use 1 to 16 threads");
 if(side!=300||pixel!=10)throw std::runtime_error("Preserved codec requires 300 cells at 10 m");
 const auto indexStarted=std::chrono::steady_clock::now();
 // Sparse row index avoids a dense city bounding-box array and scans only road cells.
 std::vector<uint64_t> cellOffsets(c.centres.size()+1);
 for(auto v:c.visits){if(v.cell>=c.centres.size())throw std::runtime_error("Invalid road-cell reference");cellOffsets[v.cell+1]++;}
 for(size_t j=1;j<cellOffsets.size();++j)cellOffsets[j]+=cellOffsets[j-1];
 std::vector<ContextCell> xy(c.centres.size());std::vector<U> cellOrder;cellOrder.reserve(c.centres.size());
 for(U id=0;id<c.centres.size();++id){
  xy[id]={int(std::floor(c.centres[id].x/pixel)),int(std::floor(c.centres[id].y/pixel))};
  if(cellOffsets[id+1]!=cellOffsets[id])cellOrder.push_back(id);
 }
 // Stable integer radix ordering is equivalent to signed (row,column) sorting.
 std::vector<U> sortScratch(cellOrder.size());std::vector<uint64_t> cellKeys(xy.size());
 for(U id:cellOrder)cellKeys[id]=(uint64_t(uint32_t(xy[id].y)^0x80000000u)<<32)|(uint32_t(xy[id].x)^0x80000000u);
 for(U shift=0;shift<64;shift+=16){
  std::vector<U> buckets(65536);for(U id:cellOrder)++buckets[(cellKeys[id]>>shift)&65535];
  U total=0;for(auto& b:buckets){U old=b;b=total;total+=old;}
  for(U id:cellOrder)sortScratch[buckets[(cellKeys[id]>>shift)&65535]++]=id;cellOrder.swap(sortScratch);
 }
 sortScratch.clear();sortScratch.shrink_to_fit();cellKeys.clear();cellKeys.shrink_to_fit();
 std::vector<ContextRow> rows;
 for(U j=0;j<cellOrder.size();){U begin=j;int y=xy[cellOrder[j]].y;while(j<cellOrder.size()&&xy[cellOrder[j]].y==y)++j;rows.push_back({y,begin,j});}
 auto cellNext=cellOffsets;std::vector<ContextCellRef> cellRefs(c.visits.size());
 for(U p=0;p<g.np;++p)for(auto j=c.offsets[p];j<c.offsets[p+1];++j)cellRefs[cellNext[c.visits[j].cell]++]={p,j};
 cellNext.clear();cellNext.shrink_to_fit();
 c.centres.clear();c.centres.shrink_to_fit();
 std::vector<ContextRouteArc> routeArcs(g.na);
 for(U v=0;v<g.nn;++v)for(U j=adj[v];j<adj[v+1];++j){auto a=g.arcs[arcs[j]];routeArcs[j]={a.v,a.delay,a.move};}
 arcs.clear();arcs.shrink_to_fit();
 const double indexSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-indexStarted).count();
 std::cerr<<"Directed components "<<nc<<"; queries "<<n<<"\n";
 std::vector<std::vector<double>> dist(workers,std::vector<double>(g.nn));
 std::vector<std::vector<U>> seen(workers,std::vector<U>(g.nn)),target(workers,std::vector<U>(g.nn)),reached(workers,std::vector<U>(nc)),roadSeen(workers,std::vector<U>(g.np));
 std::vector<double> routeSeconds(workers),fieldSeconds(workers),encodeSeconds(workers);
 std::vector<uint64_t> roadwiseQueries(workers),cellwiseQueries(workers);
 double elapsed=0;uint64_t settledTotal=0,overflow=0;double maxTime=0;
 std::vector<std::vector<uint8_t>> encoded(batch);std::vector<uint64_t> settled(batch);std::vector<double> maxima(batch);
 U begin=0,count=0;std::atomic<U> jobs{0};bool stop=false;std::exception_ptr failure;std::mutex errorMutex;
 std::barrier gate(int(workers+1));std::vector<std::thread> pool;
 std::vector<ContextHeap> heaps;heaps.reserve(workers);for(U w=0;w<workers;++w)heaps.emplace_back(g.nn);
 for(U w=0;w<workers;++w)pool.emplace_back([&,w]{
  auto& heap=heaps[w];std::vector<U> reachStack,roads,slots,local;std::vector<double> values;ContextPackScratch scratch;
  for(;;){gate.arrive_and_wait();if(stop)break;
   try{for(;;){U job=jobs++;if(job>=count)break;U epoch=begin+job+1;auto o=origins[begin+job];
    const auto routeStart=std::chrono::steady_clock::now();
    int left=int(std::floor(o.x/pixel))-half,bottom=int(std::floor(o.y/pixel))-half;
    slots.clear();local.clear();roads.clear();reachStack.clear();heap.clear(epoch);
    auto row=std::lower_bound(rows.begin(),rows.end(),bottom,[](const auto& a,int y){return a.y<y;});
    for(;row!=rows.end()&&row->y<bottom+side;++row){
     auto it=std::lower_bound(cellOrder.begin()+row->begin,cellOrder.begin()+row->end,left,[&](U id,int x){return xy[id].x<x;});
     for(;it!=cellOrder.begin()+row->end&&xy[*it].x<left+side;++it){U id=*it;slots.push_back(id);local.push_back(U((xy[id].y-bottom)*side+xy[id].x-left));}
    }
    auto relax=[&](U v,double t){if(seen[w][v]!=epoch||t<dist[w][v]){seen[w][v]=epoch;dist[w][v]=t;heap.push(v,t);}};
    auto seed=[&](U v,double t){relax(v,t);U k=component[v];if(reached[w][k]!=epoch){reached[w][k]=epoch;reachStack.push_back(k);}};
    U ref=physical[2*o.physical];if(ref==UINT32_MAX)ref=physical[2*o.physical+1];auto ar=g.arcs[ref];
    U start=ar.forward?ar.u:ar.v,end=ar.forward?ar.v:ar.u;
    if(o.fraction<=1e-12)seed(start,0);else if(o.fraction>=1-1e-12)seed(end,0);else for(U s=0;s<2;++s){
     U id=physical[2*o.physical+s];if(id!=UINT32_MAX){auto a=g.arcs[id];seed(a.v,(a.forward?1-o.fraction:o.fraction)*a.move);}}
    while(!reachStack.empty()){U v=reachStack.back();reachStack.pop_back();for(U to:dag[v])if(reached[w][to]!=epoch){reached[w][to]=epoch;reachStack.push_back(to);}}
    U remaining=0;uint64_t windowVisits=0,roadVisits=0;
    for(U cell:slots)windowVisits+=cellOffsets[cell+1]-cellOffsets[cell];
    for(U cell:slots)for(auto j=cellOffsets[cell];j<cellOffsets[cell+1];++j){U p=cellRefs[j].physical;if(roadSeen[w][p]==epoch)continue;
     roadSeen[w][p]=epoch;roads.push_back(p);roadVisits+=c.offsets[p+1]-c.offsets[p];for(U s=0;s<2;++s){U id=physical[2*p+s];if(id==UINT32_MAX)continue;U v=g.arcs[id].u;
      if(reached[w][component[v]]==epoch&&target[w][v]!=epoch){target[w][v]=epoch;++remaining;}}
    }
    settled[job]=0;
    while(remaining&&!heap.empty()){
     auto[t,v]=heap.pop();if(t!=dist[w][v])continue;++settled[job];
     if(target[w][v]==epoch){target[w][v]=0;--remaining;}
     for(U k=adj[v];k<adj[v+1];++k){auto a=routeArcs[k];relax(a.v,t+a.delay+a.move);}
    }
    const auto fieldStart=std::chrono::steady_clock::now();routeSeconds[w]+=std::chrono::duration<double>(fieldStart-routeStart).count();
    values.assign(300*300,std::numeric_limits<double>::infinity());maxima[job]=0;
    // Prefer contiguous road visits; switch to in-window visits for unusually long roads.
    if(roadVisits<=windowVisits*2){
     ++roadwiseQueries[w];
     auto paint=[&](U p,double lo,double hi,double base,double anchor,double move,bool forward){
      for(auto j=c.offsets[p];j<c.offsets[p+1];++j){auto v=c.visits[j];if(v.first>hi+1e-12)break;if(v.last<lo-1e-12)continue;
       int x=xy[v.cell].x-left,y=xy[v.cell].y-bottom;if(x<0||x>=side||y<0||y>=side)continue;
       double f=forward?std::max(lo,v.first):std::min(hi,v.last),t=base+std::abs(f-anchor)*move;
       auto& value=values[y*side+x];value=std::min(value,t);
      }
     };
     for(U p:roads)for(U s=0;s<2;++s){U id=physical[2*p+s];if(id==UINT32_MAX)continue;auto a=g.arcs[id];
      if(reached[w][component[a.u]]==epoch&&seen[w][a.u]==epoch)paint(p,0,1,dist[w][a.u]+a.delay,a.forward?0:1,a.move,a.forward);
     }
     if(o.fraction>1e-12&&o.fraction<1-1e-12)for(U s=0;s<2;++s){U id=physical[2*o.physical+s];if(id==UINT32_MAX)continue;auto a=g.arcs[id];
      paint(a.p,a.forward?o.fraction:0,a.forward?1:o.fraction,0,o.fraction,a.move,a.forward);
     }
    }else{
     ++cellwiseQueries[w];
     for(size_t q=0;q<slots.size();++q){U cell=slots[q];double best=std::numeric_limits<double>::infinity();
     for(auto j=cellOffsets[cell];j<cellOffsets[cell+1];++j){auto r=cellRefs[j];auto v=c.visits[r.visit];
      for(U s=0;s<2;++s){U id=physical[2*r.physical+s];if(id==UINT32_MAX)continue;auto a=g.arcs[id];
       auto paint=[&](double lo,double hi,double base,double anchor){
        if(v.first>hi+1e-12||v.last<lo-1e-12)return;
        double f=a.forward?std::max(lo,v.first):std::min(hi,v.last);double t=base+std::abs(f-anchor)*a.move;best=std::min(best,t);
       };
       if(reached[w][component[a.u]]==epoch&&seen[w][a.u]==epoch)paint(0,1,dist[w][a.u]+a.delay,a.forward?0:1);
       if(r.physical==o.physical&&o.fraction>1e-12&&o.fraction<1-1e-12)paint(a.forward?o.fraction:0,a.forward?1:o.fraction,0,o.fraction);
      }
     }
      values[local[q]]=best;
     }
    }
    for(U pos:local)if(std::isfinite(values[pos]))maxima[job]=std::max(maxima[job],values[pos]);
    const auto encodeStart=std::chrono::steady_clock::now();fieldSeconds[w]+=std::chrono::duration<double>(encodeStart-fieldStart).count();
    encoded[job]=packer.pack(values,local,o,scratch);
    encodeSeconds[w]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-encodeStart).count();
   }}catch(...){std::lock_guard<std::mutex> lock(errorMutex);if(!failure)failure=std::current_exception();}
   gate.arrive_and_wait();
  }
 });
 auto shutdown=[&]{stop=true;gate.arrive_and_wait();for(auto& t:pool)t.join();};
 try{
  for(begin=0;begin<n;begin+=batch){
   count=std::min(batch,n-begin);jobs=0;auto started=std::chrono::steady_clock::now();
   gate.arrive_and_wait();gate.arrive_and_wait();elapsed+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
   if(failure)std::rethrow_exception(failure);
   for(U j=0;j<count;++j){emit(encoded[j].data(),encoded[j].size());if(emitBounds)emit(&maxima[j],1);settledTotal+=settled[j];maxTime=std::max(maxTime,maxima[j]);}
   if((begin/batch)%100==0)std::cerr<<"Queries "<<begin+count<<"/"<<n<<"; routing "<<elapsed<<" s\n";
  }
 }catch(...){shutdown();throw;}
 shutdown();
 auto sum=[](const auto& a){return std::accumulate(a.begin(),a.end(),0.);};
 std::cerr<<"Context metrics {\"index_s\":"<<indexSeconds<<",\"route_worker_elapsed_s\":"<<sum(routeSeconds)
          <<",\"field_worker_elapsed_s\":"<<sum(fieldSeconds)<<",\"encode_worker_elapsed_s\":"<<sum(encodeSeconds)
          <<",\"roadwise_queries\":"<<sum(roadwiseQueries)<<",\"cellwise_queries\":"<<sum(cellwiseQueries)<<"}\n";
 emit(&elapsed,1);emit(&settledTotal,1);emit(&overflow,1);emit(&maxTime,1);emit(&nc,1);
 return 0;
}catch(std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

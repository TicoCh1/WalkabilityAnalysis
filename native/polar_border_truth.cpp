// Exact float64 cell minima for distance-prediction/residual experiments.
// Independent time and shortest-geometric-length modes; no value quantization.
#define main directional_coverage_main
#include "directional_coverage.cpp"
#undef main
#include <stdexcept>
#include <array>
#include <io.h>
#include <fcntl.h>

template<class T> void receive(T* p,size_t n){if(!std::cin.read(reinterpret_cast<char*>(p),n*sizeof(T)))throw std::runtime_error("Truncated request");}
template<class T> void emit(const T* p,size_t n){std::cout.write(reinterpret_cast<const char*>(p),n*sizeof(T));}

int main(int argc,char**argv){try{
 _setmode(_fileno(stdin), _O_BINARY);_setmode(_fileno(stdout), _O_BINARY);
 if(argc!=7&&argc!=8)throw std::runtime_error("graph.bin cells.bin side_cells pixel_m time|distance required");
 const int side=argc>=4?std::stoi(argv[3]):100,half=side/2;
 const double pixel=std::stod(argv[4]);
 const std::string metric=argv[5];if(metric!="time"&&metric!="distance")throw std::runtime_error("Invalid metric");
 if(!(pixel>0))throw std::runtime_error("Invalid pixel size");
 if(side<2||side>400||side%2)throw std::runtime_error("Invalid window size");
 Graph g(argv[1]);
 if(metric=="distance"){
  std::vector<double> lengths(g.np);
  for(U p=0;p<g.np;p++)for(auto j=g.offsets[p]+1;j<g.offsets[p+1];j++)
   lengths[p]+=std::hypot(g.points[j].x-g.points[j-1].x,g.points[j].y-g.points[j-1].y);
  for(auto& a:g.arcs){a.move=lengths[a.p];a.delay=0.;}
 }
 Cache c;std::ifstream cf(argv[2],std::ios::binary);uint64_t ch[3];read(cf,ch,3);
 c.centres.resize(ch[0]);c.offsets.resize(ch[1]);c.visits.resize(ch[2]);
 read(cf,c.centres.data(),ch[0]);read(cf,c.offsets.data(),ch[1]);read(cf,c.visits.data(),ch[2]);
 U n;receive(&n,1);std::vector<Origin> origins(n);receive(origins.data(),n);
 std::vector<std::array<int32_t,4>> bounds(n);receive(bounds.data(),n);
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
 int xmin=INT32_MAX,ymin=INT32_MAX,xmax=INT32_MIN,ymax=INT32_MIN;
 for(auto o:origins){int x=int(std::floor(o.x/pixel)),y=int(std::floor(o.y/pixel));xmin=std::min(xmin,x-half);ymin=std::min(ymin,y-half);xmax=std::max(xmax,x+half);ymax=std::max(ymax,y+half);}
 int width=xmax-xmin,height=ymax-ymin;
 std::vector<std::vector<U>> cellRoads(size_t(width)*height);
 for(U p=0;p<g.np;p++)for(auto j=c.offsets[p];j<c.offsets[p+1];j++){
  auto xy=c.centres[c.visits[j].cell];int x=int(std::floor(xy.x/pixel))-xmin,y=int(std::floor(xy.y/pixel))-ymin;
  if(x>=0&&x<width&&y>=0&&y<height)cellRoads[size_t(y)*width+x].push_back(p);
 }
 std::cerr<<"Directed components "<<nc<<"; queries "<<n<<"\n";
 const U workers=argc==8?std::stoul(argv[7]):4;constexpr U batch=64;
 if(workers<1||workers>16)throw std::runtime_error("Use 1 to 16 threads");
 std::vector<std::vector<double>> dist(workers,std::vector<double>(g.nn));
 std::vector<std::vector<U>> seen(workers,std::vector<U>(g.nn)),target(workers,std::vector<U>(g.nn)),reached(workers,std::vector<U>(nc)),roadSeen(workers,std::vector<U>(g.np));
 double elapsed=0;uint64_t settledTotal=0,overflow=0;double maxTime=0;
 for(U begin=0;begin<n;begin+=batch){
  U count=std::min(batch,n-begin);std::vector<std::vector<double>> grids(count);std::vector<uint64_t> settled(count),over(count);std::vector<double> maxima(count);
  std::atomic<U> jobs{0};std::vector<std::thread> pool;auto started=std::chrono::steady_clock::now();
  for(U w=0;w<workers;w++)pool.emplace_back([&,w]{
   using Item=std::pair<double,U>;std::greater<Item> cmp;
   for(;;){U job=jobs++;if(job>=count)break;U epoch=begin+job+1;auto o=origins[begin+job];auto& grid=grids[job];grid.assign(side*side,std::numeric_limits<double>::infinity());
    int left=int(std::floor(o.x/pixel))-half,bottom=int(std::floor(o.y/pixel))-half;
    std::vector<Item> heap;std::vector<U> reachStack,roads;
    auto relax=[&](U v,double t){if(seen[w][v]!=epoch||t<dist[w][v]){seen[w][v]=epoch;dist[w][v]=t;heap.emplace_back(t,v);std::push_heap(heap.begin(),heap.end(),cmp);}};
    auto seed=[&](U v,double t){relax(v,t);U k=component[v];if(reached[w][k]!=epoch){reached[w][k]=epoch;reachStack.push_back(k);}};
    U ref=physical[2*o.physical];if(ref==UINT32_MAX)ref=physical[2*o.physical+1];auto ar=g.arcs[ref];
    U start=ar.forward?ar.u:ar.v,end=ar.forward?ar.v:ar.u;
    if(o.fraction<=1e-12)seed(start,0);else if(o.fraction>=1-1e-12)seed(end,0);else for(U s=0;s<2;s++){
     U id=physical[2*o.physical+s];if(id!=UINT32_MAX){auto a=g.arcs[id];seed(a.v,(a.forward?1-o.fraction:o.fraction)*a.move);}}
    while(!reachStack.empty()){U v=reachStack.back();reachStack.pop_back();for(U to:dag[v])if(reached[w][to]!=epoch){reached[w][to]=epoch;reachStack.push_back(to);}}
    U remaining=0;
    for(int y=bottom;y<bottom+side;y++)for(int x=left;x<left+side;x++)for(U p:cellRoads[size_t(y-ymin)*width+x-xmin])if(roadSeen[w][p]!=epoch){
     roadSeen[w][p]=epoch;roads.push_back(p);for(U s=0;s<2;s++){U id=physical[2*p+s];if(id==UINT32_MAX)continue;U v=g.arcs[id].u;
      if(reached[w][component[v]]==epoch&&target[w][v]!=epoch){target[w][v]=epoch;remaining++;}}
    }
    while(remaining&&!heap.empty()){
     std::pop_heap(heap.begin(),heap.end(),cmp);auto[t,v]=heap.back();heap.pop_back();if(t!=dist[w][v])continue;settled[job]++;
     if(target[w][v]==epoch){target[w][v]=0;remaining--;}
     for(U k=adj[v];k<adj[v+1];k++){auto a=g.arcs[arcs[k]];relax(a.v,t+a.delay+a.move);}
    }
    auto paint=[&](U p,double lo,double hi,double base,double anchor,double move,bool forward){
     for(auto j=c.offsets[p];j<c.offsets[p+1];j++){auto v=c.visits[j];if(v.first>hi+1e-12)break;if(v.last<lo-1e-12)continue;
      auto xy=c.centres[v.cell];int x=int(std::floor(xy.x/pixel))-left,y=int(std::floor(xy.y/pixel))-bottom;if(x<0||x>=side||y<0||y>=side)continue;
      double f=forward?std::max(lo,v.first):std::min(hi,v.last);double t=base+std::abs(f-anchor)*move;
      grid[y*side+x]=std::min(grid[y*side+x],t);
     }
    };
    for(U p:roads)for(U s=0;s<2;s++){U id=physical[2*p+s];if(id==UINT32_MAX)continue;auto a=g.arcs[id];
     if(reached[w][component[a.u]]==epoch&&seen[w][a.u]==epoch)paint(p,0,1,dist[w][a.u]+a.delay,a.forward?0:1,a.move,a.forward);
    }
    if(o.fraction>1e-12&&o.fraction<1-1e-12)for(U s=0;s<2;s++){U id=physical[2*o.physical+s];if(id==UINT32_MAX)continue;auto a=g.arcs[id];
     paint(a.p,a.forward?o.fraction:0,a.forward?1:o.fraction,0,o.fraction,a.move,a.forward);}
    for(auto t:grid)if(std::isfinite(t))maxima[job]=std::max(maxima[job],double(t));
   }
  });
  for(auto& t:pool)t.join();elapsed+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  for(U j=0;j<count;j++){const auto b=bounds[begin+j];
   std::vector<double> border;
   const int crop=std::stoi(argv[6]),offset=(side-crop)/2;
   for(int y=offset;y<side-offset;y++)for(int x=offset;x<side-offset;x++)
    if(x<b[0]||y<b[1]||x>=b[2]||y>=b[3])border.push_back(grids[j][y*side+x]);
   emit(border.data(),border.size());settledTotal+=settled[j];overflow+=over[j];maxTime=std::max(maxTime,maxima[j]);}
  if((begin/batch)%100==0)std::cerr<<"Queries "<<begin+count<<"/"<<n<<"; routing "<<elapsed<<" s\n";
 }
 emit(&elapsed,1);emit(&settledTotal,1);emit(&overflow,1);emit(&maxTime,1);emit(&nc,1);
 return 0;
}catch(std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

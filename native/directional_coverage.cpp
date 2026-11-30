// 10 m road-cell origins, exact edge-interior Dijkstra, occupancy and centroid bias.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>
#include "routing_core.h"
using K=uint64_t;
struct Visit{U cell,pad=0;double first,last;};
struct Origin{U physical,pad=0;double fraction,x,y;int32_t col,row;};
struct Result{U covered,total;double percent,east,north;};
template<class T>void write(std::ofstream& f,const T* p,size_t n){if(!f.write(reinterpret_cast<const char*>(p),sizeof(T)*n))throw std::runtime_error("Write failed");}
K key(int x,int y){return (K(uint32_t(x))<<32)|uint32_t(y);}
struct Graph{
 U nn,np,na,nv;std::vector<XY> nodes,points;std::vector<Arc> arcs;std::vector<uint64_t> offsets;
 Graph(const char* path){std::ifstream f(path,std::ios::binary);U h[8];read(f,h,8);if(h[0]!=0x57435031)throw std::runtime_error("Graph version");
 nn=h[1];np=h[2];na=h[3];nv=h[4];nodes.resize(nn);arcs.resize(na);offsets.resize(np+1);points.resize(nv);
 read(f,nodes.data(),nn);read(f,arcs.data(),na);read(f,offsets.data(),np+1);read(f,points.data(),nv);}
};
struct Cache{std::vector<XY> centres;std::vector<uint64_t> offsets;std::vector<Visit> visits;};
void pointCells(double x,double y,const auto& emit){
 double gx=x/10,gy=y/10;int ix=int(std::floor(gx)),iy=int(std::floor(gy));
 bool bx=std::abs(gx-std::round(gx))<1e-9,by=std::abs(gy-std::round(gy))<1e-9;
 if(bx)ix=int(std::round(gx));if(by)iy=int(std::round(gy));
 emit(ix,iy);if(bx)emit(ix-1,iy);if(by)emit(ix,iy-1);if(bx&&by)emit(ix-1,iy-1);
}
U denominator(XY o,double radius=1260){U count=0;int lo=int(std::ceil((o.y-radius)/10-.5)),hi=int(std::floor((o.y+radius)/10-.5));
 for(int y=lo;y<=hi;y++){double dy=(y+.5)*10-o.y,q=radius*radius-dy*dy;if(q<0)continue;double dx=std::sqrt(q);
 int a=int(std::ceil((o.x-dx)/10-.5-1e-11)),b=int(std::floor((o.x+dx)/10-.5+1e-11));if(b>=a)count+=b-a+1;}return count;}
void prepare(Graph& g,const char* maskPath,const char* cachePath,const char* originPath){
 std::ifstream maskFile(maskPath,std::ios::binary);int32_t m[4];read(maskFile,m,4);std::vector<uint8_t> mask(size_t(m[2])*m[3]);read(maskFile,mask.data(),mask.size());
 auto valid=[&](int col,int row){int x=col-m[0],y=row-m[1];return x>=0&&y>=0&&x<m[2]&&y<m[3]&&mask[size_t(y)*m[2]+x];};
 Cache c;std::unordered_map<K,U> ids;std::vector<Origin> candidates;std::vector<double> best;
 for(U p=0;p<g.np;p++){
  c.offsets.push_back(c.visits.size());double length=0,walked=0;
  for(auto i=g.offsets[p]+1;i<g.offsets[p+1];i++)length+=std::hypot(g.points[i].x-g.points[i-1].x,g.points[i].y-g.points[i-1].y);
  std::unordered_map<U,std::vector<std::pair<double,double>>> ranges;
  for(auto i=g.offsets[p]+1;i<g.offsets[p+1];i++){
   XY a=g.points[i-1],b=g.points[i];double dx=b.x-a.x,dy=b.y-a.y,len=std::hypot(dx,dy);if(!len)continue;
   std::vector<double> ts{0,1};auto cuts=[&](double a,double b){if(a==b)return;int lo=int(std::floor(std::min(a,b)/10))+1,hi=int(std::ceil(std::max(a,b)/10))-1;
    for(int j=lo;j<=hi;j++){double t=(j*10-a)/(b-a);if(t>0&&t<1)ts.push_back(t);}};
   cuts(a.x,b.x);cuts(a.y,b.y);std::sort(ts.begin(),ts.end());ts.erase(std::unique(ts.begin(),ts.end()),ts.end());
   auto emit=[&](double t,double lo,double hi){pointCells(a.x+dx*t,a.y+dy*t,[&](int col,int row){
    auto[it,added]=ids.try_emplace(key(col,row),c.centres.size());U id=it->second;
    if(added){c.centres.push_back({(col+.5)*10,(row+.5)*10});candidates.push_back({UINT32_MAX,0,0,0,0,col,row});best.push_back(1e100);}
    ranges[id].emplace_back((walked+lo*len)/length,(walked+hi*len)/length);
    if(valid(col,row)){
     XY centre=c.centres[id];double f=std::clamp(((centre.x-a.x)*dx+(centre.y-a.y)*dy)/(len*len),lo,hi),x=a.x+f*dx,y=a.y+f*dy;
     double dist=(x-centre.x)*(x-centre.x)+(y-centre.y)*(y-centre.y);
     if(dist<best[id]-1e-12||(std::abs(dist-best[id])<=1e-12&&p<candidates[id].physical)){best[id]=dist;candidates[id]={p,0,(walked+f*len)/length,x,y,col,row};}
    }
   });};
   for(double t:ts)emit(t,t,t);for(size_t j=1;j<ts.size();j++)emit((ts[j-1]+ts[j])/2,ts[j-1],ts[j]);walked+=len;
  }
  std::vector<Visit> road;
  for(auto&[cell,intervals]:ranges){std::sort(intervals.begin(),intervals.end());double lo=intervals[0].first,hi=intervals[0].second;
   for(size_t i=1;i<intervals.size();i++){auto[a,b]=intervals[i];if(a<=hi+1e-12)hi=std::max(hi,b);else{road.push_back({cell,0,lo,hi});lo=a;hi=b;}}
   road.push_back({cell,0,lo,hi});}
  std::sort(road.begin(),road.end(),[](auto a,auto b){return a.first<b.first;});c.visits.insert(c.visits.end(),road.begin(),road.end());
  if((p+1)%200000==0)std::cout<<"Rasterized "<<p+1<<"/"<<g.np<<std::endl;
 }
 c.offsets.push_back(c.visits.size());std::ofstream f(cachePath,std::ios::binary);uint64_t h[3]={c.centres.size(),c.offsets.size(),c.visits.size()};write(f,h,3);write(f,c.centres.data(),c.centres.size());write(f,c.offsets.data(),c.offsets.size());write(f,c.visits.data(),c.visits.size());
 std::vector<Origin> origins;for(auto o:candidates)if(o.physical!=UINT32_MAX)origins.push_back(o);
 std::sort(origins.begin(),origins.end(),[](auto a,auto b){return a.row==b.row?a.col<b.col:a.row<b.row;});
 std::ofstream out(originPath,std::ios::binary);write(out,origins.data(),origins.size());
 std::cout<<"Prepared "<<c.centres.size()<<" source pixels, "<<c.visits.size()<<" exact intervals, "<<origins.size()<<" 10 m candidate origins"<<std::endl;
}
// Expand origin sampling, not the reachable-road pixels. Each masked 10 m
// centre selects the exact nearest eligible polyline position within 40 m.
void prepareSnapped(Graph& g,const char* maskPath,const char* originPath,double radius){
 if(!std::isfinite(radius)||radius<=0||radius>200)throw std::runtime_error("Invalid snap radius");
 std::ifstream f(maskPath,std::ios::binary);int32_t m[4];read(f,m,4);
 size_t size=size_t(m[2])*m[3];std::vector<uint8_t> mask(size);read(f,mask.data(),size);
 std::vector<U> ids(size,UINT32_MAX);std::vector<Origin> origins;std::vector<double> best;
 for(U p=0;p<g.np;p++){
  double length=0,walked=0;
  for(auto i=g.offsets[p]+1;i<g.offsets[p+1];i++)length+=std::hypot(g.points[i].x-g.points[i-1].x,g.points[i].y-g.points[i-1].y);
  if(!length)continue;
  for(auto i=g.offsets[p]+1;i<g.offsets[p+1];i++){
   XY a=g.points[i-1],b=g.points[i];double dx=b.x-a.x,dy=b.y-a.y,len=std::hypot(dx,dy);if(!len)continue;
   int c0=std::max(m[0],int(std::ceil((std::min(a.x,b.x)-radius)/10-.5)));
   int c1=std::min(m[0]+m[2]-1,int(std::floor((std::max(a.x,b.x)+radius)/10-.5)));
   for(int col=c0;col<=c1;col++){
    double cx=(col+.5)*10,lo=0,hi=1;
    if(dx){double ta=(cx-radius-a.x)/dx,tb=(cx+radius-a.x)/dx;lo=std::max(0.,std::min(ta,tb));hi=std::min(1.,std::max(ta,tb));if(lo>hi)continue;}
    double ya=a.y+lo*dy,yb=a.y+hi*dy;
    int r0=std::max(m[1],int(std::ceil((std::min(ya,yb)-radius)/10-.5)));
    int r1=std::min(m[1]+m[3]-1,int(std::floor((std::max(ya,yb)+radius)/10-.5)));
    for(int row=r0;row<=r1;row++){
     size_t cell=size_t(row-m[1])*m[2]+col-m[0];if(!mask[cell])continue;
     double cy=(row+.5)*10,t=std::clamp(((cx-a.x)*dx+(cy-a.y)*dy)/(len*len),0.,1.);
     double x=a.x+t*dx,y=a.y+t*dy,d=std::hypot(x-cx,y-cy);if(d>radius)continue;
     U id=ids[cell];double fraction=(walked+t*len)/length;
     if(id==UINT32_MAX){ids[cell]=origins.size();origins.push_back({p,0,fraction,x,y,col,row});best.push_back(d);}
     else if(d<best[id]||(d==best[id]&&(p<origins[id].physical||(p==origins[id].physical&&fraction<origins[id].fraction)))){
      best[id]=d;origins[id]={p,0,fraction,x,y,col,row};
     }
    }
   }
   walked+=len;
  }
  if((p+1)%200000==0)std::cout<<"Snapped "<<p+1<<"/"<<g.np<<" roads | "<<origins.size()<<" cells"<<std::endl;
 }
 std::sort(origins.begin(),origins.end(),[](auto a,auto b){return a.row==b.row?a.col<b.col:a.row<b.row;});
 std::ofstream out(originPath,std::ios::binary);write(out,origins.data(),origins.size());
 std::cout<<"Prepared "<<origins.size()<<" independent 10 m centres with snap <= "<<radius<<" m"<<std::endl;
}
void calculate(Graph& g,const char* cachePath,const char* originPath,const char* output,U threads,U limit,double horizon=900,double radius=1260){
 Cache c;std::ifstream f(cachePath,std::ios::binary);uint64_t h[3];read(f,h,3);c.centres.resize(h[0]);c.offsets.resize(h[1]);c.visits.resize(h[2]);
 read(f,c.centres.data(),h[0]);read(f,c.offsets.data(),h[1]);read(f,c.visits.data(),h[2]);
 std::ifstream of(originPath,std::ios::binary|std::ios::ate);size_t no=of.tellg()/sizeof(Origin);of.seekg(0);std::vector<Origin> origins(no);read(of,origins.data(),no);
 g.points.clear();g.points.shrink_to_fit();
 std::vector<U> adjacency(g.nn+1),physical(g.np*2,UINT32_MAX);for(U i=0;i<g.na;i++){auto a=g.arcs[i];adjacency[a.u+1]++;physical[a.p*2+(a.forward?0:1)]=i;}
 for(U i=1;i<=g.nn;i++)adjacency[i]+=adjacency[i-1];auto next=adjacency;std::vector<U> arcIds(g.na);for(U i=0;i<g.na;i++)arcIds[next[g.arcs[i].u]++]=i;
 U count=limit?std::min<size_t>(no,limit):no;std::vector<Result> results(count);std::atomic<U> jobs{0},done{0};std::vector<std::thread> workers;
 auto began=std::chrono::steady_clock::now();
 for(U worker=0;worker<threads;worker++)workers.emplace_back([&]{
  std::vector<double> dist(g.nn);std::vector<U> ns(g.nn),cs(c.centres.size());MinTimeHeap heap;
  for(;;){U job=jobs++;if(job>=count)break;U index=limit?uint64_t(job)*no/count:job,epoch=job+1;Origin origin=origins[index];XY o{origin.x,origin.y};U covered=0;double sx=0,sy=0;heap.clear();
   auto add=[&](U id){if(cs[id]==epoch)return;XY centre=c.centres[id];double dx=centre.x-o.x,dy=centre.y-o.y;if(dx*dx+dy*dy<=radius*radius+1e-8){cs[id]=epoch;covered++;sx+=dx;sy+=dy;}};
   auto interval=[&](U p,double lo,double hi){if(hi<=lo)return;for(auto j=c.offsets[p];j<c.offsets[p+1];j++){auto v=c.visits[j];if(v.first>hi+1e-12)break;if(v.last>=lo-1e-12)add(v.cell);}};
   auto relax=[&](U n,double t){if(t<=horizon&&(ns[n]!=epoch||t<dist[n])){dist[n]=t;ns[n]=epoch;heap.push(n,t);}};
   U reference=physical[origin.physical*2];if(reference==UINT32_MAX)reference=physical[origin.physical*2+1];Arc ref=g.arcs[reference];U start=ref.forward?ref.u:ref.v,end=ref.forward?ref.v:ref.u;
   if(origin.fraction<=1e-12)relax(start,0);else if(origin.fraction>=1-1e-12)relax(end,0);else{
    for(U side=0;side<2;side++){U id=physical[origin.physical*2+side];if(id==UINT32_MAX)continue;auto a=g.arcs[id];
     if(a.forward){interval(a.p,origin.fraction,std::min(1.,origin.fraction+horizon/a.move));relax(a.v,(1-origin.fraction)*a.move);}
     else{interval(a.p,std::max(0.,origin.fraction-horizon/a.move),origin.fraction);relax(a.v,origin.fraction*a.move);}}
   }
   while(!heap.empty()){
    auto[t,n]=heap.pop();if(t!=dist[n])continue;
    for(U k=adjacency[n];k<adjacency[n+1];k++){auto a=g.arcs[arcIds[k]];double arrival=t+a.delay,r=std::min(1.,(horizon-arrival)/a.move);
     if(r>0)interval(a.p,a.forward?0:1-r,a.forward?r:1);relax(a.v,arrival+a.move);}
   }
   U total=denominator(o,radius);results[job]={covered,total,100.*covered/total,covered?sx/(covered*radius):0,covered?sy/(covered*radius):0};done++;
  }
 });
 auto progressAt=std::chrono::steady_clock::now();
 while(done<count){std::this_thread::sleep_for(std::chrono::milliseconds(10));auto now=std::chrono::steady_clock::now();if(done<count&&now-progressAt<std::chrono::seconds(2))continue;progressAt=now;std::cout<<done<<"/"<<count<<" origins | "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count()<<" s"<<std::endl;}
 for(auto&t:workers)t.join();std::ofstream out(output,std::ios::binary);write(out,results.data(),results.size());std::cout<<"Complete "<<count<<" origins"<<std::endl;
}
int main(int argc,char**argv){try{
 static_assert(sizeof(Origin)==40&&sizeof(Result)==32&&sizeof(Visit)==24);
 if(argc<6)throw std::runtime_error("prepare graph mask cache origins | snap graph mask origins radius | compute graph cache origins results [threads=4] [sample_count=0]");
 Graph g(argv[2]);std::string mode=argv[1];if(mode=="prepare")prepare(g,argv[3],argv[4],argv[5]);
 else if(mode=="snap")prepareSnapped(g,argv[3],argv[4],std::stod(argv[5]));
 else if(mode=="compute"){U threads=argc>6?std::stoul(argv[6]):4;if(!threads||threads>16)throw std::runtime_error("Use 1-16 threads");calculate(g,argv[3],argv[4],argv[5],threads,argc>7?std::stoul(argv[7]):0,argc>8?std::stod(argv[8]):900,argc>9?std::stod(argv[9]):1260);}
 else throw std::runtime_error("Unknown mode");return 0;
}catch(std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}

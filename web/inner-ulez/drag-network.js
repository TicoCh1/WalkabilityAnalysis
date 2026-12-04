"use strict";
// Directed, time-bounded Dijkstra. Each physical road has one or two arcs.
// A visit records the interval along the road inside a particular 10 m cell.
function dragNetwork(buffer, population) {
  const [magic,n,m,p,v,count]=new Uint32Array(buffer,0,6);
  if(magic!==0x314e444c||count!==population)throw Error('Incompatible drag network');
  let offset=24;
  function take(length,Type=Uint32Array){
    const a=new Type(buffer,offset,length);offset+=a.byteLength;return a;
  }
  const first=take(n+1),to=take(m),edge=take(m),move=take(m,Float32Array),delay=take(m,Float32Array);
  const start=take(p+1),cell=take(v),enter=take(v,Float32Array),exit=take(v,Float32Array);
  const road=take(count),fraction=take(count,Float32Array),dx=take(count,Int16Array),dy=take(count,Int16Array);
  if(offset!==buffer.byteLength||first[n]!==m||start[p]!==v)throw Error('Incomplete drag network');
  const arc=new Int32Array(2*p).fill(-1),from=new Uint32Array(m);
  for(let u=0;u<n;u++)for(let j=first[u];j<first[u+1];j++){arc[edge[j]]=j;from[j]=u;}
  const seen=new Uint32Array(n),dist=new Float64Array(n);
  // Reuse storage across pointer events. Each settled arc can enqueue at most once.
  const nodes=new Uint32Array(m+4),times=new Float64Array(m+4);
  let generation=0,size=0;
  function relax(u,t){
    if(t>900||(seen[u]===generation&&dist[u]<=t))return;
    seen[u]=generation;dist[u]=t;
    let k=++size;
    while(k>1&&times[k>>1]>t){nodes[k]=nodes[k>>1];times[k]=times[k>>1];k>>=1;}
    nodes[k]=u;times[k]=t;
  }
  function pop(){
    const u=nodes[1],last=nodes[size],t=times[size--];
    let k=1;
    while(2*k<=size){
      let child=2*k;if(child<size&&times[child+1]<times[child])child++;
      if(times[child]>=t)break;
      nodes[k]=nodes[child];times[k]=times[child];k=child;
    }
    nodes[k]=last;times[k]=t;return u;
  }
  function route(i,left,bottom){
    const values=new Float32Array(90000).fill(-1);
    function paint(j,t,f){
      const forward=edge[j]&1,r=edge[j]>>>1;
      for(let k=start[r];k<start[r+1];k++){
        const x=(cell[k]&65535)-left,y=(cell[k]>>>16)-bottom;
        if(x<0||x>=300||y<0||y>=300)continue;
        if(forward?exit[k]<f:enter[k]>f)continue;
        const seconds=t+move[j]*Math.max(0,forward?enter[k]-f:f-exit[k]);
        const pos=y*300+x;
        if(seconds<=900&&(values[pos]<0||seconds<values[pos]))values[pos]=seconds;
      }
    }
    generation++;size=0;
    const f=fraction[i];
    for(let dir=0;dir<2;dir++){
      const j=arc[2*road[i]+dir];if(j<0)continue;
      if(f===0||f===1)relax(f===dir?to[j]:from[j],0);
      else{
        // Starting inside a road waives its entry delay in each legal direction.
        paint(j,0,f);relax(to[j],move[j]*(dir?1-f:f));
      }
    }
    while(size){
      const t=times[1],u=pop();if(t!==dist[u])continue;
      for(let j=first[u];j<first[u+1];j++){
        const entry=t+delay[j];if(entry>900)continue;
        paint(j,entry,edge[j]&1?0:1);relax(to[j],entry+move[j]);
      }
    }
    return values;
  }
  return {dx,dy,route};
}
if(typeof module!=='undefined')module.exports=dragNetwork;

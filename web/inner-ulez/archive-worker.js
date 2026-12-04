"use strict";
// The sparse weights come directly from the registered local 1 m operator.
let operatorPromise,borderPromise;
async function operator(){
  return operatorPromise??=read('quadrature.gz').then(buffer=>{
    const offsets=new Uint32Array(buffer,0,1729),n=offsets[1728],start=offsets.byteLength;
    if(buffer.byteLength!==start+3*n)throw Error('Invalid projection weights');
    return {offsets,cells:new Uint16Array(buffer,start,n),weights:new Uint8Array(buffer,start+2*n,n)};
  }).catch(e=>{operatorPromise=null;throw e;});
}
async function borders(){
  return borderPromise??=read('borders.gz').then(buffer=>{
    const rows=new Map(),view=new DataView(buffer);
    for(let pos=0;pos<buffer.byteLength;){
      const id=view.getUint32(pos,true),n=view.getUint32(pos+4,true);
      rows.set(id,new Float64Array(buffer,pos+8,n));pos+=8+8*n;
    }
    return rows;
  }).catch(e=>{borderPromise=null;throw e;});
}
const modes=Array.from({length:37},(_,k)=>k);
const basis=modes.map(k=>Array.from({length:72},(_,j)=>{
  const angle=2*Math.PI*k*j/72;return [Math.cos(angle),Math.sin(angle)];
}));
function spectrum72(row){
  return basis.map(w=>{
    let re=0,im=0;
    for(let j=0;j<72;j++){re+=row[j]*w[j][0];im+=row[j]*w[j][1];}
    return Math.hypot(re,im)/72;
  });
}
async function detailed(id){
  const i=await locate({id}); if(!recent.has(i))await preview({id});
  const field=recent.get(i);
  if(!field)throw Error('Saved field unavailable');
  if(field.detail)return field.detail;
  const {east,north,left,bottom,precise}=field.geometry,[h,w]=field.shape;
  const x0=Math.floor(east/10)-120,y0=Math.floor(north/10)-120;
  const missing=x0<left||y0<bottom||x0+240>left+w||y0+240>bottom+h;
  const extra=missing?(await borders()).get(id):null;
  if(missing&&!extra)throw Error('Missing border correction');
  const mask=new Uint8Array(57600),affinity=new Float64Array(57600);
  let cursor=0,borderRoads=0;
  for(let j=0;j<240;j++)for(let i=0;i<240;i++){
    const x=x0+i,y=y0+j,u=x-left,v=y-bottom,k=j*240+i;
    const outside=u<0||v<0||u>=w||v>=h;
    const t=outside?extra[cursor++]:precise[v*w+u];
    if(!road(x,y))continue;
    mask[k]=1;if(outside)borderRoads++;
    if(t>=0&&Number.isFinite(t))affinity[k]=Math.exp(-t/600);
  }
  if(cursor!==(extra?.length||0))throw Error('Border dimensions do not match');
  const op=await operator(),strength=[],density=[];
  for(let r=0;r<24;r++){
    const a=[],b=[];
    for(let s=0;s<72;s++){
      const bin=r*72+s;let area=0,count=0,sum=0;
      for(let j=op.offsets[bin];j<op.offsets[bin+1];j++){
        const k=op.cells[j],weight=op.weights[j];
        area+=weight;count+=weight*mask[k];sum+=weight*affinity[k];
      }
      a.push(count?sum/count:0);b.push(count/area);
    }
    strength.push(a);density.push(b);
  }
  const polar=[strength,density];
  return field.detail={origin:id,approximate:false,rings:24,sectors:72,ring_m:50,radius_m:1200,
    sector_degrees:5,channels:field.preview_projection.channels,polar,modes,
    spectrum:polar.map(channel=>channel.map(spectrum72)),exact_border_road_cells:borderRoads};
}


// Static London archive. Each query needs one origin packet and at most two field packets.
let base, cfg, mask, freq, index, init, network;
async function loadNetwork(){
  if(network)return true;
  importScripts('./drag-network.js');
  network=dragNetwork(await read('london-drag-v1.gz'),cfg.population);
  return true;
}
function position(i){
  const k=index[2*i+1];
  return [cfg.grid.lo[0]+k%cfg.width+network.dx[i]/1000,
          cfg.grid.lo[1]+Math.floor(k/cfg.width)+network.dy[i]/1000];
}
function live(i,withSignature){
  const [x,y]=position(i),left=Math.floor(x)-150,bottom=Math.floor(y)-150;
  const values=network.route(i,left,bottom),origin=index[2*i];
  const coarse=withSignature?signature(origin,left+150,bottom+150,left,bottom,300,300,values):null;
  if(coarse)coarse.live=true;
  return {found:true,live:true,preview_projection:coarse,origin:index[2*i],snapped:ll(x,y).reverse(),
    corners:[ll(left,bottom+300),ll(left+300,bottom+300),ll(left,bottom)],
    values};
}
// Zero denotes an empty slot. Dense integer lookups avoid two million Map entries.
let cells,ids;
const byCell={get:k=>cells[k]?cells[k]-1:undefined},byId={get:k=>ids[k]?ids[k]-1:undefined};
const cache=new Map(),recent=new Map();
const starts=new Uint16Array(257*256), symbols=new Uint8Array(257*32768);
async function read(path) {
  const r=await fetch(base+path);
  if(!r.ok) throw Error(path+' HTTP '+r.status);
  if(!path.endsWith('.gz'))return r.arrayBuffer();
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
function cached(key,load) {
  if(cache.has(key))return cache.get(key);
  const p=load().catch(e=>{cache.delete(key);throw e;});
  cache.set(key,p);
  if(cache.size>32)cache.delete(cache.keys().next().value);
  return p;
}
function packet(path){return cached(path,async()=>JSON.parse(new TextDecoder().decode(await read(path+'.gz'))));}
async function open(options){
  base=options.base;cfg=options.config;
  const files=await Promise.all(['mask.gz','model.bin','index.gz'].map(read));
  mask=new Uint8Array(files[0]);freq=new Uint16Array(files[1]);index=new Uint32Array(files[2]);
  for(let c=0;c<=256;c++){
    let pos=0;
    for(let s=0;s<256;s++){
      const i=c*256+s;starts[i]=pos;
      symbols.fill(s,c*32768+pos,c*32768+pos+freq[i]);pos+=freq[i];
    }
    if(pos!==32768)throw Error('Invalid frequency table');
  }
  if(index.length!==2*cfg.population)throw Error('Incomplete origin index');
  let maxId=0;
  for(let i=0;i<index.length;i+=2)maxId=Math.max(maxId,index[i]);
  cells=new Uint32Array(mask.length*8);ids=new Uint32Array(maxId+1);
  for(let i=0;i<index.length;i+=2){
    const id=index[i],k=index[i+1];
    if(ids[id]||cells[k]||k>=cells.length)throw Error('Invalid origin index');
    ids[id]=cells[k]=i/2+1;
  }
}
function cell(x,y){return (y-cfg.grid.lo[1])*cfg.width+x-cfg.grid.lo[0];}
function road(x,y){const k=cell(x,y);return (mask[k>>3]>>(k&7))&1;}
function ll(x,y){
  const g=cfg.grid,u=(x-g.lo[0])/g.step,v=(y-g.lo[1])/g.step;
  const i=Math.max(0,Math.min(g.n-2,Math.floor(u))),j=Math.max(0,Math.min(g.ll.length/g.n-2,Math.floor(v)));
  const k=j*g.n+i,a=u-i,b=v-j;
  return [0,1].map(d=>(1-b)*((1-a)*g.ll[k][d]+a*g.ll[k+1][d])+b*((1-a)*g.ll[k+g.n][d]+a*g.ll[k+g.n+1][d]));
}
function xy(lon,lat){
  let [x,y]=cfg.grid.lo;
  for(let n=0;n<4;n++){
    const [u,v]=ll(x,y),[a,b]=ll(x+1,y),[c,d]=ll(x,y+1);
    const det=(a-u)*(d-v)-(c-u)*(b-v);
    x+=((lon-u)*(d-v)-(lat-v)*(c-u))/det;
    y+=((lat-v)*(a-u)-(lon-u)*(b-v))/det;
  }
  return [x,y];
}
function inside(x,y){
  const g=cfg.boundary;
  return (g.type==='Polygon'?[g.coordinates]:g.coordinates).some(poly=>{
    let hit=false;
    for(const ring of poly)for(let i=0,j=ring.length-1;i<ring.length;j=i++){
      const [a,b]=ring[i],[c,d]=ring[j];
      if((b>y)!==(d>y)&&x<(c-a)*(y-b)/(d-b)+a)hit=!hit;
    }
    return hit;
  });
}
async function point(i){return (await packet('points/'+Math.floor(i/512)))[i%512];}
async function locate(q){
  if(q.id!==undefined)return byId.get(+q.id);
  const lon=+q.lon,lat=+q.lat;
  if(!inside(lon,lat))return;
  const [x,y]=xy(lon,lat),u=Math.floor(x),v=Math.floor(y);
  const prev=byId.get(+q.previous);
  if(prev!==undefined){
    const k=index[2*prev+1],a=k%cfg.width+cfg.grid.lo[0],b=Math.floor(k/cfg.width)+cfg.grid.lo[1];
    if(Math.abs(x-a-.5)<=.8&&Math.abs(y-b-.5)<=.8)return prev;
  }
  const direct=byCell.get(cell(u,v));
  if(direct!==undefined)return direct;
  const candidates=[];
  for(let j=v-10;j<=v+10;j++)for(let i=u-10;i<=u+10;i++){
    const k=byCell.get(cell(i,j));if(k!==undefined)candidates.push(k);
  }
  if(network&&q.live){
    let best,dist=10;
    for(const i of candidates){
      const [a,b]=position(i),d=Math.hypot(a-x,b-y);
      if(d<=dist){best=i;dist=d;}
    }
    return best;
  }
  const rows=await Promise.all(candidates.map(point));
  let best,dist=100;
  rows.forEach(([a,b],i)=>{const d=Math.hypot(a-10*x,b-10*y);if(d<=dist){best=candidates[i];dist=d;}});
  return best;
}
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
function predict(r){
  const {r_m:x,values:y}=cfg.curve;
  if(r<=x[0])return y[0];
  let l=0,h=x.length-1;
  if(r>=x[h])return y[h];
  while(h-l>1){const m=(l+h)>>1;if(x[m]>r)h=m;else l=m;}
  return y[l]+(y[h]-y[l])*(r-x[l])/(x[h]-x[l]);
}
function field(chunk,id){return cached('grid'+id,async()=>{
  const [left,bottom,east,north,n,extra,stream]=(await packet('fields/'+chunk))[id];
  const raw=bytes(stream),esc=new Uint32Array(bytes(extra).buffer);
  let state=new DataView(raw.buffer).getUint32(0,true),pos=4,c=256,count=0;
  const codes=new Uint8Array(90000).fill(255);
  // The entropy stream traverses 16-cell blocks. Escapes follow normal row order.
  for(let by=0;by<300;by+=16)for(let bx=0;bx<300;bx+=16)
    for(let y=by;y<Math.min(300,by+16);y++)for(let x=bx;x<Math.min(300,bx+16);x++){
      if(!road(left+x,bottom+y))continue;
      const slot=state&32767,s=symbols[c*32768+slot],i=c*256+s;
      state=freq[i]*Math.floor(state/32768)+slot-starts[i];
      while(state<8388608){if(pos>=raw.length)throw Error('Truncated field');state=state*256+raw[pos++];}
      codes[y*300+x]=s;c=s;count++;
    }
  if(count!==n||pos!==raw.length||state!==8388608)throw Error('Invalid field');
  const times=new Float64Array(90000).fill(Infinity);
  let e=0;
  for(let i=0;i<codes.length;i++){
    const s=codes[i];if(s===255)continue;
    const r=Math.hypot((left+i%300+.5)*10-east,(bottom+Math.floor(i/300)+.5)*10-north);
    times[i]=s===254?esc[e++]:Math.max(0,predict(r)+cfg.levels[s]);
  }
  if(e!==esc.length)throw Error('Invalid escape count');
  return {left,bottom,times};
});}
// Ring and sector membership is independent of the selected origin.
// Group contiguous cells so clipping and sector lookup run once per span.
const spans=[],areas=new Uint32Array(48);
for(let y=-120;y<120;y++)for(let x=-120;x<120;x++){
  const r=Math.hypot(x+.5,y+.5);if(r>=120)continue;
  // Preserve the reference operation order for cells on sector boundaries.
  const angle=Math.atan2(y+.5,x+.5)+Math.PI/12;
  const s=Math.floor((angle<0?angle+2*Math.PI:angle)*12/(2*Math.PI))%12;
  const sector=Math.floor(r/30)*12+s,last=spans[spans.length-1];
  areas[sector]++;
  if(last&&last.y===y&&last.end===x&&last.sector===sector)last.end++;
  else spans.push({y,start:x,end:x+1,sector});
}
function signature(origin,cx,cy,x0,y0,w,h,times){
  const start=performance.now(),bins=Array.from(areas,n=>[n,0,0,0]);
  const dx=cx-x0,dy=cy-y0,centre=cell(cx,cy);
  for(const span of spans){
    const j=span.y+dy;if(j<0||j>=h)continue;
    const lo=Math.max(span.start,-dx),hi=Math.min(span.end,w-dx);
    if(lo>=hi)continue;
    const b=bins[span.sector],row=j*w+dx,offset=centre+span.y*cfg.width;
    b[1]+=hi-lo;
    for(let x=lo;x<hi;x++){
      const k=offset+x;if(!(mask[k>>3]&(1<<(k&7))))continue;
      b[2]++;const t=times[row+x];if(t>=0)b[3]+=Math.exp(-t/600);
    }
  }
  const rings=f=>Array.from({length:4},(_,i)=>bins.slice(i*12,i*12+12).map(f));
  const polar=[rings(b=>b[3]/(b[2]||1)),rings(b=>b[2]/(b[1]||1))],modes=[0,1,2,3,4,5,6];
  const spectrum=polar.map(channel=>channel.map(row=>modes.map(k=>{
    let re=0,im=0;row.forEach((v,j)=>{const a=k*j*Math.PI/6;re+=v*Math.cos(a);im+=v*Math.sin(a);});
    return Math.hypot(re,im)/12;
  })));
  const sum=k=>bins.reduce((a,b)=>a+b[k],0);
  return {origin,approximate:true,rings:4,sectors:12,ring_m:300,sector_degrees:30,radius_m:1200,modes,polar,spectrum,
    channels:['Walking affinity exp(-t / 600 s)','Road area fraction'],coverage:sum(1)/sum(0),
    sector_coverage:rings(b=>b[1]/b[0]),compute_ms:performance.now()-start};
}
async function preview(q){
  const start=performance.now(),i=await locate(q);
  if(i===undefined)return {found:false,message:'Choose a road within the Inner ULEZ boundary.'};
  if(q.live&&network)return live(i,!!q.signature);
  if(recent.has(i)){
    const hit=recent.get(i);recent.delete(i);recent.set(i,hit);
    const {geometry,detail,...display}=hit;
    return {...display,decode_ms:0,values:hit.values.slice()};
  }
  const origin=index[2*i],[east,north,[x,y],[u,v],refs,fix,embeddings]=await point(i);
  const w=u-x,h=v-y,precise=new Float64Array(w*h).fill(-1);
  const put=(i,t)=>{if(Number.isFinite(t)&&(precise[i]<0||t<precise[i]))precise[i]=t;};
  await Promise.all(refs.map(async([chunk,k,delay])=>{
    const f=await field(chunk,k);
    for(let j=0;j<h;j++)for(let i=0;i<w;i++)put(j*w+i,f.times[(y+j-f.bottom)*300+x+i-f.left]+delay);
  }));
  for(let k=0;k<fix.length;k+=3){
    const i=fix[k]-x,j=fix[k+1]-y;if(i>=0&&j>=0&&i<w&&j<h)put(j*w+i,fix[k+2]);
  }
  const values=new Float32Array(precise);
  const mesh=[];
  for(let j=0;j<=8;j++)for(let i=0;i<=8;i++){
    const [lon,lat]=ll(x+w*i/8,y+h*j/8);
    mesh.push([(lon+180)*256/360,128*(1-Math.asinh(Math.tan(lat*Math.PI/180))/Math.PI)]);
  }
  const result={found:true,origin,embeddings,values,shape:[h,w],mesh,mesh_side:8,snapped:ll(east/10,north/10).reverse(),
    preview_projection:signature(origin,Math.floor(east/10),Math.floor(north/10),x,y,w,h,values),
    decode_ms:Math.round(performance.now()-start)};
  // Keep a private copy because postMessage transfers the original buffer.
  recent.set(i,{...result,geometry:{east,north,left:x,bottom:y,precise},values:values.slice()});
  if(recent.size>32)recent.delete(recent.keys().next().value);
  return result;
}
self.onmessage=async({data:{id,value}})=>{
  try{
    init??=open(value).catch(e=>{init=null;throw e;});await init;
    if(value.detailId!==undefined){self.postMessage({id,value:await detailed(value.detailId)});return;}
    if(value.loadNetwork){self.postMessage({id,value:await loadNetwork()});return;}
    if(!value.query){self.postMessage({id,value:true});return;}
    const result=await preview(value.query);
    self.postMessage({id,value:result},result.found?[result.values.buffer]:[]);
  }catch(e){self.postMessage({id,error:e.message});}
};

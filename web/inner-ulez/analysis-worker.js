/* CPU preparation stays outside input, map animation and FORM layout. */
const views=new Map();let roads=null;
const decode=(s,Type)=>{const raw=atob(s),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);return new Type(bytes.buffer);};
function sample(data){
  views.clear();const metadata={points:data.points,seed:data.seed,archive_ids:data.archive_ids,sampling:data.sampling,views:{}};
  for(const [id,encoded] of Object.entries(data.views)){
    const a=decode(encoded,Float32Array),rgb=decode(data.colors[id],Uint8Array),mins=[Infinity,Infinity,Infinity],maxs=[-Infinity,-Infinity,-Infinity];
    for(let j=0;j<a.length;j++){const axis=j%3;mins[axis]=Math.min(mins[axis],a[j]);maxs[axis]=Math.max(maxs[axis],a[j]);}
    const centre=mins.map((v,i)=>(v+maxs[i])/2),scale=Math.max(...maxs.map((v,i)=>v-mins[i]))/2||1;
    views.set(id,{a,centre,scale,points:data.points,rgb,projected:new Float32Array(data.points*2)});metadata.views[id]={centre,scale};
  }return metadata;
}
function cloud({method,w,h,ratio,yaw,pitch,muted,line}){
  const space=views.get(method),{a,centre,scale,points}=space;
  const width=Math.round(w*ratio),height=Math.round(h*ratio);
  if(space.canvas?.width!==width||space.canvas?.height!==height){
    space.canvas=new OffscreenCanvas(width,height);
    space.ctx=space.canvas.getContext('2d',{willReadFrequently:true});
  }
  const {canvas,ctx,projected,rgb}=space;
  ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),rotate=(x,y,z)=>[cy*x+sy*z,cp*y+sp*sy*x-sp*cy*z];
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  for(let i=0;i<points;i++){
    const x=a[3*i]-centre[0],y=a[3*i+1]-centre[1],z=a[3*i+2]-centre[2];
    const u=cy*x+sy*z,v=cp*y+sp*sy*x-sp*cy*z;
    projected[2*i]=u;projected[2*i+1]=v;
    minX=Math.min(minX,u);maxX=Math.max(maxX,u);minY=Math.min(minY,v);maxY=Math.max(maxY,v);
  }
  const padding=Math.min(24,Math.min(w,h)*.12),fitScale=Math.min((w-2*padding)/(maxX-minX||1),(h-2*padding)/(maxY-minY||1)),midX=(minX+maxX)/2,midY=(minY+maxY)/2;
  const screen=(x,y)=>[w/2+(x-midX)*fitScale,h/2-(y-midY)*fitScale],project=v=>screen(...rotate(v[0]-centre[0],v[1]-centre[1],v[2]-centre[2]));
  ctx.strokeStyle=line;ctx.lineWidth=1;const zero=project(centre);
  for(let axis=0;axis<3;axis++){const endpoint=centre.slice();endpoint[axis]+=scale;const p=project(endpoint);ctx.beginPath();ctx.moveTo(...zero);ctx.lineTo(...p);ctx.stroke();ctx.fillStyle=muted;ctx.font='9px sans-serif';ctx.fillText(['X','Y','Z'][axis],p[0]+3,p[1]);}
  // Composite the same 1.6 px squares in sample order, including fractional
  // edge coverage. One pixel upload replaces thousands of canvas state changes.
  const image=ctx.getImageData(0,0,width,height),pixels=image.data,size=1.6*ratio;
  for(let i=0;i<points;i++){
    const x=(w/2+(projected[2*i]-midX)*fitScale)*ratio;
    const y=(h/2-(projected[2*i+1]-midY)*fitScale)*ratio;
    for(let j=Math.max(0,Math.floor(y));j<Math.min(height,y+size);j++){
      const alpha=.6*(Math.min(j+1,y+size)-Math.max(j,y));
      for(let k=Math.max(0,Math.floor(x));k<Math.min(width,x+size);k++){
        const src=alpha*(Math.min(k+1,x+size)-Math.max(k,x)),p=4*(j*width+k);
        const dst=pixels[p+3]*(1-src)/255,total=src+dst;
        for(let c=0;c<3;c++)pixels[p+c]=(rgb[3*i+c]*src+pixels[p+c]*dst)/total;
        pixels[p+3]=255*total;
      }
    }
  }
  ctx.putImageData(image,0,0);
  return {bitmap:canvas.transferToImageBitmap(),fit:{width:w,height:h,scale:fitScale,bounds:[minX,minY,maxX,maxY],padding},midX,midY};
}
function clip({limit,palette,geojson}){
  if(geojson)roads=geojson;
  let length=0,count=0;const groups=new Map();
  for(const feature of roads.features){const coords=feature.geometry.coordinates,times=feature.properties.vertex_times_s;
    for(let j=1;j<coords.length;j++){
      let a=coords[j-1],b=coords[j],ta=times[j-1],tb=times[j];if(ta>limit&&tb>limit)continue;count++;let fraction=1;
      if(ta>limit||tb>limit){const u=(limit-ta)/(tb-ta),mid=[a[0]+(b[0]-a[0])*u,a[1]+(b[1]-a[1])*u];if(ta>limit){a=mid;fraction=1-u;ta=limit;}else{b=mid;fraction=u;tb=limit;}}
      const originalA=coords[j-1],originalB=coords[j],rad=Math.PI/180,dlat=(originalB[1]-originalA[1])*rad,dlng=(originalB[0]-originalA[0])*rad;
      const hav=Math.sin(dlat/2)**2+Math.cos(originalA[1]*rad)*Math.cos(originalB[1]*rad)*Math.sin(dlng/2)**2;length+=6371000*2*Math.atan2(Math.sqrt(hav),Math.sqrt(Math.max(0,1-hav)))*fraction;
      const color=palette[Math.round(28+227*(1-(ta+tb)/2/limit))];if(!groups.has(color))groups.set(color,[]);groups.get(color).push([a,b]);
    }
  }return {length,count,geojson:{type:'FeatureCollection',features:[...groups].map(([color,coordinates])=>({type:'Feature',properties:{color},geometry:{type:'MultiLineString',coordinates}}))}};
}
self.onmessage=async({data:{id,type,value}})=>{
  try{
    let result;
    if(type==='sample'){const response=await fetch(value || '/api/sample');if(!response.ok)throw Error('Sample HTTP '+response.status);result=sample(await response.json());}
    else if(type==='cloud')result=cloud(value);else if(type==='roads'){roads=value;result=true;}else if(type==='clip')result=clip(value);else throw Error('Unknown analysis task');
    self.postMessage({id,value:result},result?.bitmap?[result.bitmap]:[]);
  }catch(error){self.postMessage({id,error:error.message});}
};

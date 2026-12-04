/* One geographic scene and camera. UI coordinates remain lat/lng; MapLibre
   owns projection, tile selection and all geographic drawing. */
class ScenePoint {
  constructor(x,y){this.x=x;this.y=y;}
  add(p){return new ScenePoint(this.x+p.x,this.y+p.y);}
  subtract(p){return new ScenePoint(this.x-p.x,this.y-p.y);}
  distanceTo(p){return Math.hypot(this.x-p.x,this.y-p.y);}
}
const sceneLL=p=>Array.isArray(p)?new maplibregl.LngLat(p[1],p[0]):new maplibregl.LngLat(p.lng,p.lat);
const emptyGeoJSON=()=>({type:'FeatureCollection',features:[]});

// Only immutable local research tiles use this transport. Each consumer gets
// its own buffer; cancellation cannot invalidate another consumer's request.
class AtlasTileTransport {
  constructor(){this.active=0;this.peak=0;this.queue=[];this.pending=new Map();this.cache=new Map();this.bytes=0;this.hits=0;}
  request(url,signal){
    if(signal.aborted)return Promise.reject(new DOMException('Aborted','AbortError'));
    const cached=this.cache.get(url);
    if(cached&&cached.expires>Date.now()){
      this.cache.delete(url);this.cache.set(url,cached);this.hits++;
      return signal.aborted?Promise.reject(new DOMException('Aborted','AbortError')):Promise.resolve({data:cached.data.slice(0)});
    }
    if(cached){this.cache.delete(url);this.bytes-=cached.data.byteLength;}
    let job=this.pending.get(url);
    if(!job){job={url,controller:new AbortController(),clients:new Set(),started:false};this.pending.set(url,job);this.queue.push(job);}
    return new Promise((resolve,reject)=>{
      const client={resolve,reject,signal};job.clients.add(client);
      client.abort=()=>{signal.removeEventListener('abort',client.abort);job.clients.delete(client);reject(new DOMException('Aborted','AbortError'));if(!job.clients.size){job.controller.abort();if(this.pending.get(url)===job)this.pending.delete(url);}};
      if(signal.aborted)client.abort();else signal.addEventListener('abort',client.abort,{once:true});
      this.drain();
    });
  }
  drain(){
    while(this.active<8&&this.queue.length){
      const job=this.queue.shift();if(!job.clients.size)continue;
      job.started=true;this.active++;this.peak=Math.max(this.peak,this.active);
      (async()=>{
        try{
          const response=await fetch(job.url,{signal:job.controller.signal});
          if(!response.ok)throw Error('Research tile HTTP '+response.status);
          const data=await response.arrayBuffer(),control=response.headers.get('Cache-Control')||'',age=Number(/max-age=(\d+)/i.exec(control)?.[1]||0);
          if(age&&!/no-store|no-cache/i.test(control)&&!job.controller.signal.aborted&&data.byteLength<=32*1024*1024){
            this.cache.set(job.url,{data,expires:Date.now()+age*1000});this.bytes+=data.byteLength;
            while(this.cache.size>128||this.bytes>32*1024*1024){const [key,value]=this.cache.entries().next().value;this.cache.delete(key);this.bytes-=value.data.byteLength;}
          }
          for(const client of job.clients)client.resolve({data:data.slice(0)});
        }catch(error){for(const client of job.clients)client.reject(error);}
        finally{
          for(const client of job.clients)client.signal.removeEventListener('abort',client.abort);
          if(this.pending.get(job.url)===job)this.pending.delete(job.url);
          this.active--;this.drain();
        }
      })();
    }
  }
  dispose(){for(const job of this.pending.values())for(const client of [...job.clients])client.abort();this.queue.length=0;this.cache.clear();this.bytes=0;}
  diagnostics(){return {active:this.active,queued:this.queue.filter(j=>j.clients.size).length,peak:this.peak,entries:this.cache.size,bytes:this.bytes,hits:this.hits};}
}

class MapScene {
  constructor(container){
    this.transport=new AtlasTileTransport();
    maplibregl.addProtocol('atlas', (params,controller)=>this.transport.request(params.url.replace(/^atlas:\/\//,''),controller.signal));
    // Preserve the atlas's 256-pixel zoom scale. MapLibre cameras use 512 pixels
    // at zoom zero; subtract one at this boundary, including paint expressions.
    this.engine=new maplibregl.Map({container,center:[-.1302,51.5166],zoom:13,minZoom:8,maxZoom:18,trackResize:false,attributionControl:false,dragRotate:false,pitchWithRotate:false,touchPitch:false,renderWorldCopies:false,maxTileCacheSize:128,style:{version:8,sources:{},layers:[{id:'background',type:'background',paint:{'background-color':'#192025'}}]}});
    this.engine.touchZoomRotate.disableRotation();
    this.engine.keyboard.disableRotation();
    this.dragging={enabled:()=>this.engine.dragPan.isEnabled(),enable:()=>this.engine.dragPan.enable(),disable:()=>this.engine.dragPan.disable()};
    this.touchZoom={enabled:()=>this.engine.touchZoomRotate.isEnabled(),enable:()=>{this.engine.touchZoomRotate.enable();this.engine.touchZoomRotate.disableRotation();},disable:()=>this.engine.touchZoomRotate.disable()};
    this.layers=new Map();this.sources=new Map();this.data=new Map();this.styleGeneration=0;this.roadRevision=0;
    this.styleReady=false;this.engine.on('style.load',()=>{this.styleReady=true;this.restore();});
    this.engine.addControl(new maplibregl.ScaleControl({unit:'metric',maxWidth:100}),'bottom-right');
    // The scale is native renderer output, not FORM application chrome.
    this.getContainer().querySelector('.maplibregl-ctrl-scale').dataset.glassAuditIgnore='map-scale';
    this.resizeObserver=new ResizeObserver(()=>{if(!this.resizeFrame)this.resizeFrame=requestAnimationFrame(()=>{this.resizeFrame=null;this.engine.resize();this.engine.redraw();});});
    this.resizeObserver.observe(this.getContainer());
    this.engine.on('webglcontextrestored',()=>this.engine.triggerRepaint());
  }
  on(events,fn){for(const event of events.split(' '))if(event!=='zoomlevelschange')this.engine.on(event,fn);return this;}
  getContainer(){return this.engine.getContainer();}
  getCenter(){return this.engine.getCenter();}
  getBounds(){return this.engine.getBounds();}
  getZoom(){return this.engine.getZoom()+1;}
  getMinZoom(){return this.engine.getMinZoom()+1;}
  getMaxZoom(){return this.engine.getMaxZoom()+1;}
  getSize(){return new ScenePoint(this.getContainer().clientWidth,this.getContainer().clientHeight);}
  get _animatingZoom(){return this.engine.isZooming();}
  setView(ll,zoom){this.engine.jumpTo({center:sceneLL(ll),zoom:zoom-1});return this;}
  setZoom(zoom,options={}){options.animate===false?this.engine.jumpTo({zoom:zoom-1}):this.engine.zoomTo(zoom-1,{duration:250});return this;}
  panTo(ll){this.engine.easeTo({center:sceneLL(ll),duration:250});return this;}
  panBy(offset,options={}){this.engine.panBy(offset,{duration:options.animate===false?0:250});return this;}
  fitBounds(bounds,options={}){const padding=options.padding||[25,25];this.engine.fitBounds(bounds,{padding:{top:padding[1],bottom:padding[1],left:padding[0],right:padding[0]},duration:350});}
  stop(){this.engine.stop();}
  latLngToContainerPoint(ll){const p=this.engine.project(sceneLL(ll));return new ScenePoint(p.x,p.y);}
  containerPointToLatLng(p){return this.engine.unproject([p.x,p.y]);}
  mouseEventToContainerPoint(e){const r=this.getContainer().getBoundingClientRect();return new ScenePoint(e.clientX-r.left,e.clientY-r.top);}
  source(id,spec){this.sources.set(id,spec);if(this.engine.getStyle()&&!this.engine.getSource(id))this.engine.addSource(id,spec);}
  layer(spec){this.layers.set(spec.id,spec);this.restore();}
  restore(){
    if(!this.engine.getStyle())return;
    for(const [id,spec] of this.sources)if(!this.engine.getSource(id))this.engine.addSource(id,spec);
    for(const spec of this.layers.values())if(!this.engine.getLayer(spec.id))this.engine.addLayer(spec);
    const ids=[...this.layers.keys()],order=this.engine.getLayersOrder();
    if(JSON.stringify(order.slice(-ids.length))!==JSON.stringify(ids))for(const id of ids)this.engine.moveLayer(id);
  }
  visibility(id,visible){const layer=this.layers.get(id);if(!layer)return;layer.layout={...layer.layout,visibility:visible?'visible':'none'};if(this.engine.getLayer(id))this.engine.setLayoutProperty(id,'visibility',layer.layout.visibility);}
  paint(id,key,value){const layer=this.layers.get(id);if(!layer||JSON.stringify(layer.paint?.[key])===JSON.stringify(value))return;layer.paint={...layer.paint,[key]:value};if(this.engine.getLayer(id))this.engine.setPaintProperty(id,key,value);}
  setData(id,data){if(this.data.get(id)===data)return;this.data.set(id,data);this.sources.get(id).data=data;this.engine.getSource(id)?.setData(data);if(id==='atlas-roads')this.roadRevision++;}
  sourceReady(id,signal){
    return new Promise((resolve,reject)=>{
      const cleanup=()=>{this.engine.off('sourcedata',check);this.engine.off('style.load',check);signal.removeEventListener('abort',abort);};
      const abort=()=>{cleanup();reject(new DOMException('Aborted','AbortError'));};
      const check=()=>{if(this.engine.getSource(id)&&this.engine.isSourceLoaded(id)){cleanup();resolve();}};
      if(signal.aborted){reject(new DOMException('Aborted','AbortError'));return;}
      this.engine.on('sourcedata',check);this.engine.on('style.load',check);signal.addEventListener('abort',abort,{once:true});check();
    });
  }
  async basemap(name){
    const generation=++this.styleGeneration;
    this.styleAbort?.abort();const controller=this.styleAbort=new AbortController();
    try{
      const response=await fetch('https://tiles.openfreemap.org/styles/'+name,{signal:controller.signal});if(!response.ok)throw Error('Basemap HTTP '+response.status);
      const style=await response.json();if(generation!==this.styleGeneration)return;
      document.getElementById('tile-message').hidden=true;
      // Custom layers are runtime objects, not valid JSON style-spec layers.
      // Keep native owned layers in the diff and restore/reorder custom layers
      // through addLayer after the commit (and after full style.load rebuilds).
      this.engine.setStyle(style,{transformStyle:(_previous,next)=>({...next,projection:{type:'mercator'},sources:{...next.sources,...Object.fromEntries(this.sources)},layers:[...next.layers.filter(l=>!this.layers.has(l.id)),...[...this.layers.values()].filter(l=>l.type!=='custom')]})});
      this.restore();
    }catch(error){if(error.name!=='AbortError')document.getElementById('tile-message').hidden=false;}
  }
  analysis(method,enabled,opacity,bounds){
    const id='atlas-analysis-'+method;
    if(!this.sources.has(id)){
      if(publicBase)this.source(id,{type:'image',url:publicBase+method+'.png',coordinates:config.corners});
      else this.source(id,{type:'raster',tiles:[`atlas://${location.origin}/tiles/${method}/{z}/{x}/{y}.png?v=3`],tileSize:256,minzoom:9,maxzoom:19,bounds});
      const spec={id,type:'raster',source:id,paint:{'raster-opacity':opacity,'raster-opacity-transition':{duration:0},'raster-fade-duration':0,'raster-resampling':'nearest'},layout:{visibility:'none'}};
      // Analytical rasters are below preview, roads and boundary in every style.
      const current=[...this.layers.values()];this.layers.clear();this.layers.set(id,spec);for(const layer of current)this.layers.set(layer.id,layer);
      this.restore();
    }
    for(const key of this.layers.keys())if(key.startsWith('atlas-analysis-'))this.visibility(key,enabled&&key===id);
    this.paint(id,'raster-opacity',opacity);
    return {setOpacity:value=>this.paint(id,'raster-opacity',value)};
  }
  boundary(geojson){
    this.source('atlas-boundary',{type:'geojson',data:geojson});this.layer({id:'atlas-boundary',type:'line',source:'atlas-boundary',paint:{'line-color':'#909090','line-width':1,'line-opacity':.65}});
    const bounds=new maplibregl.LngLatBounds();
    const walk=coords=>{if(typeof coords[0]==='number')bounds.extend(coords);else for(const c of coords)walk(c);};
    for(const feature of geojson.type==='FeatureCollection'?geojson.features:[geojson])walk((feature.geometry||feature).coordinates);
    return {getBounds:()=>bounds,addTo:()=>this.visibility('atlas-boundary',true),remove:()=>this.visibility('atlas-boundary',false)};
  }
  roads(){
    this.source('atlas-roads',{type:'geojson',data:emptyGeoJSON(),tolerance:0,maxzoom:19});
    this.layer({id:'atlas-roads',type:'line',source:'atlas-roads',layout:{'line-cap':'butt'},paint:{'line-color':['get','color'],'line-width':['interpolate',['exponential',2],['zoom'],8,.12,10.356143810225275,.12,15,3,18,3]}});
    return {clearLayers:()=>this.setData('atlas-roads',emptyGeoJSON()),setData:data=>this.setData('atlas-roads',data),addTo:()=>this.visibility('atlas-roads',true),remove:()=>this.visibility('atlas-roads',false)};
  }
  pin(ll,html){
    const element=document.createElement('div');element.className='observation-crosshair';element.innerHTML=html;
    const marker=new maplibregl.Marker({element,anchor:'center'}).setLngLat(sceneLL(ll)).addTo(this.engine);
    let moved=()=>{};
    return {getLatLng:()=>marker.getLngLat(),getElement:()=>element,setLatLng:ll=>{marker.setLngLat(sceneLL(ll));moved();},on:(_event,fn)=>{moved=fn;}};
  }
  diagnostics(){return {renderer:'MapLibre 5.6.0 (vendored)',geographicCanvases:this.getContainer().querySelectorAll('canvas').length,roadRevision:this.roadRevision,transport:this.transport.diagnostics()};}
  dispose(){cancelAnimationFrame(this.resizeFrame);this.resizeObserver.disconnect();this.styleAbort?.abort();this.transport.dispose();this.engine.remove();maplibregl.removeProtocol('atlas');}
}
class AtlasWorker {
  constructor(path='./analysis-worker.js'){this.worker=new Worker(path);this.next=0;this.pending=new Map();this.worker.onmessage=({data})=>{const task=this.pending.get(data.id);if(!task)return;this.pending.delete(data.id);data.error?task.reject(Error(data.error)):task.resolve(data.value);};this.worker.onerror=event=>{for(const task of this.pending.values())task.reject(Error(event.message));this.pending.clear();};}
  call(type,value){return new Promise((resolve,reject)=>{const id=++this.next;this.pending.set(id,{resolve,reject});this.worker.postMessage({id,type,value});});}
  dispose(){this.worker.terminate();for(const task of this.pending.values())task.reject(new DOMException('Disposed','AbortError'));this.pending.clear();}
}

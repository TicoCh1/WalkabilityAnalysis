"use strict";
const $=id=>document.getElementById(id);
const publicBase=document.querySelector('meta[name="atlas-data"]')?.content;
const archive=publicBase?new AtlasWorker('./archive-worker.js?v=5'):null;
const map=new MapScene('map');
Glass.setup();
const zoomElement=document.createElement('div');zoomElement.className='atlas-zoom-host';
$('edge-zoom-host').appendChild(zoomElement);
function updateZoomControls(){Glass.zoom({element:zoomElement,change:delta=>map.setZoom(map.getZoom()+delta),canIn:map.getZoom()<map.getMaxZoom(),canOut:map.getZoom()>map.getMinZoom()});}
map.on('zoomend',updateZoomControls);updateZoomControls();
map.engine.on('error',event=>{if(event.sourceId?.startsWith('atlas-'))Glass.text($('status'),'Research map tile unavailable. Try again.');else $('tile-message').hidden=false;});
map.basemap('dark');
const raster=new Raster().addTo(map);
const dragLayer=archive?new DragLayer(map):null;
let networkReady=false,networkLoading=false,detailTimer=0;
async function warmNetwork(){
  if(!archive||networkReady||networkLoading)return;
  networkLoading=true;
  Glass.text($('status'),'Loading live walking network…');
  try{
    await archiveReady;
    networkReady=await archive.call('network',{loadNetwork:true});
    if(pinDrag?.active){
      previewEpoch++;
      for(const task of activePreviews)task.abort();
      activePreviews.clear();
      previewAt(source.getLatLng());
    }
  }catch(error){console.warn('Using cached walking previews',error);}
  finally{networkLoading=false;updateReachSummary();}
}
const analysisWorker=new AtlasWorker(),roadsWorker=new AtlasWorker();
window.addEventListener('pagehide',event=>{if(event.persisted)return;for(const space of spaces.values())space.cloud?.close();archive?.dispose();analysisWorker.dispose();roadsWorker.dispose();map.dispose();});
const crosshairPath='M35 8H8V35M65 8H92V35M92 65V92H65M35 92H8V65M50 0V28M50 72V100M0 50H28M72 50H100M43 50H57M50 43V57';
const reticleSVG=()=>`<svg class="observation-reticle" viewBox="0 0 100 100" aria-hidden="true"><path d="${crosshairPath}" vector-effect="non-scaling-stroke"/></svg>`;
const manifoldPointSize=1.6;
function reticleSize(pointSize){return Math.max(12,pointSize+8);}
const source=map.pin([51.5166,-.1302],reticleSVG());
// Keep a stable drag target even when the data-size reticle is very small.
const pinHandle=document.createElement('button');pinHandle.id='observation-pin';pinHandle.type='button';
pinHandle.setAttribute('aria-label','Observation pin. Drag to preview; release for exact roads.');
// Spatial map target retains its native renderer interaction, outside the map controls.
pinHandle.dataset.glassAuditIgnore='map-pin';
pinHandle.title='Drag pin · release for exact roads';source.getElement().appendChild(pinHandle);
if(publicBase){
  pinHandle.title='Drag to explore walking times';
  pinHandle.setAttribute('aria-label',pinHandle.title);
  $('length').hidden=true;
}
function positionPin(){
  const ll=source.getLatLng(),p=map.latLngToContainerPoint(ll);
  const east=map.latLngToContainerPoint([ll.lat,ll.lng+10/(111320*Math.cos(ll.lat*Math.PI/180))]);
  const pointSize=p.distanceTo(east),size=reticleSize(pointSize),element=source.getElement();
  element.style.setProperty('--reticle-size',size+'px');element.dataset.pointSize=String(pointSize);element.dataset.reticleSize=String(size);
  pinHandle.style.left='50%';pinHandle.style.top='50%';
}
source.on('move',positionPin);map.on('move zoom resize',positionPin);positionPin();
let config,result=null,pinned=false,ready=false,detailAbort=null,epoch=0,vectorData=null,projection=null,methodLayer=null,boundary;
let settleAbort=null,dragResult=null,previewEpoch=0,vectorCount=0,pinDrag=null,settling=false;
const activePreviews=new Set();
let sentPreview=0,paintedPreview=0,previewPending=null,previewFrame=null,samplePromise=null,controlsPinned=false,controlsDismissed=false,controlsHovered=false,controlsFocused=false,controlsResizing=false;
const vectors=map.roads(),spaces=new Map();
let roadDrawGeneration=0,roadsInWorker=null,vectorPaintOrigin=null,preparedRoads=null,roadPaintAbort=null;
let sample=null,yaw=-.55,pitch=.3,spacesFrame=0;
const decode=(s,Type)=>{const raw=atob(s),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);return new Type(bytes.buffer);};
function timeLimit(){return Number($('minutes').value)*60;}
async function getJSON(url,signal){const response=await fetch(url,{signal});const data=await response.json();if(!response.ok)throw Error(data.error||'Request failed');return data;}
const previewClientCache=new Map(),previewDecoder=new TextDecoder();
let archiveReady;
async function getPreview(params,signal){
  if(archive){
    signal.throwIfAborted();
    archiveReady??=archive.call('open',{base:publicBase,config}).catch(error=>{archiveReady=null;throw error;});
    await archiveReady;signal.throwIfAborted();
    const data=await archive.call('preview',{query:Object.fromEntries(params)});
    signal.throwIfAborted();
    return data;
  }
  const response=await fetch('/api/preview.bin?'+params,{signal});
  if(!response.ok){const error=await response.json();throw Error(error.error||'Preview failed');}
  const buffer=await response.arrayBuffer(),view=new DataView(buffer);
  if(view.getUint32(0,true)!==0x31504b57)throw Error('Invalid preview packet');
  const length=view.getUint32(4,true),offset=8+Math.ceil(length/4)*4;
  const data=JSON.parse(previewDecoder.decode(new Uint8Array(buffer,8,length)));
  if(data.found){
    const stored=previewClientCache.get(data.origin);
    data.values=stored??new Float32Array(buffer,offset);
    if(data.values.length!==data.shape[0]*data.shape[1])throw Error('Invalid preview dimensions');
    previewClientCache.delete(data.origin);previewClientCache.set(data.origin,data.values);
    if(previewClientCache.size>24)previewClientCache.delete(previewClientCache.keys().next().value);
  }
  return data;
}
function setMethod(){
  for(const [id,space] of spaces){const active=id===$('method').value,box=space.canvas.closest('.space');box.classList.toggle('map-manifold',active);Glass.text(box.querySelector('.space-heading span'),(active?'Map · ':'')+'20,000 points');}
  const enabled=$('analysis-enabled').checked,b=boundary.getBounds();
  const layer=map.analysis($('method').value,enabled,Number($('map-opacity').value)/100,[b.getWest(),b.getSouth(),b.getEast(),b.getNorth()]);
  methodLayer=enabled?layer:null;
}
function setBasemap(){const light=$('basemap').value==='positron';Glass.theme(!light);map.basemap($('basemap').value);scheduleSpaces();}
function updateRasterVisibility(){raster.setVisible(!dragLayer?.data&&$('show-preview').checked&&(!!pinDrag?.active||settling||vectorPaintOrigin!==result?.origin));}
function updateReachSummary(){
  const cacheVisible=!raster.hidden&&raster.data;
  if(cacheVisible){
    const data=raster.data;Glass.text($('reach-kind'),'10 m preview');
    Glass.text($('timing'),`${data.response_ms.toFixed(0)} ms response · ${publicBase?'cached field':'cache decode '+data.decode_ms+' ms'}`);
  }else if(vectorData){Glass.text($('reach-kind'),'Road vectors');Glass.text($('visible-count'),vectorCount.toLocaleString()+' segments');Glass.text($('timing'),(vectorData.request_ms/1000).toFixed(2)+' s vector query · up to 15 min');}
  $('reach-widget').title=$('timing').textContent;
  Glass.text($('origin'),'#'+((pinDrag?.active?dragResult:result)?.origin.toLocaleString()??'—'));
  if(publicBase){
    Glass.text($('status'),settling?'Locating…':networkLoading?'Loading live walking network…':
      networkReady?'Drag for live routing · 10 m grid':'Cached walking times · 10 m grid');
    return;
  }
  if(pinDrag?.active){Glass.text($('length'),'—');Glass.text($('status'),'Release for roads');}
  else if(settling)Glass.text($('status'),'Locating…');
  else Glass.text($('status'),vectorData?'Drag to preview':'Loading roads…');
}
function paintLive(data){
  raster.setVisible(false);
  const count=dragLayer.show(data,timeLimit(),Number($('opacity').value)/100);
  Glass.text($('reach-kind'),'Live route · 10 m');
  Glass.text($('visible-count'),count.toLocaleString()+' cells');
  Glass.text($('origin'),'#'+data.origin.toLocaleString());
  Glass.text($('status'),'Release for the saved research field');
  $('reach-widget').title='Directed walking times including crossing delays';
}
// Coalesce chart paints independently. Never delay the next map query.
let chartTimer=0;
function queueLiveCharts(){
  if(chartTimer||$('signature-widget').hidden)return;
  chartTimer=setTimeout(()=>{
    chartTimer=0;
    if(pinDrag?.active&&!$('signature-widget').hidden)drawSignature();
  },33);
}
function showLive(data){
  const clearDetail=!dragResult?.live||!!dragResult.embeddings;
  dragResult=data;paintLive(data);
  clearTimeout(detailTimer);
  if($('spaces-widget').hidden&&$('signature-widget').hidden)return;
  if(clearDetail)scheduleSpaces();
  queueLiveCharts();
  // Only fetch the saved embedding and signature when the pointer pauses.
  detailTimer=setTimeout(async()=>{
    try{
      const detail=await getPreview(new URLSearchParams({id:data.origin}),new AbortController().signal);
      if(dragResult!==data||!pinDrag?.active)return;
      data.embeddings=detail.embeddings;data.preview_projection=detail.preview_projection;
      scheduleSpaces();drawSignature();
    }catch(error){console.warn('Saved detail unavailable',error);}
  },140);
}
function updateLegend(){
  Glass.text($('threshold'),$('minutes').value+' min');Glass.text($('legend-max'),$('minutes').value+' min');
  $('gradient').style.background=`linear-gradient(to right,${[255,198,141,85,28].map(i=>MAGMA[i]).join(',')})`;
  if(dragLayer?.data)paintLive(dragLayer.data);else if(result)raster.draw();drawVectors();
}
function renderPreview(data,settled=false){
  dragLayer?.hide();
  data.values??=decode(data.times_f32,Float32Array);
  if(settled){result=data;source.setLatLng(data.snapped);}else dragResult=data;
  updateRasterVisibility();raster.set(data);$('selection-stats').hidden=false;updateReachSummary();
  if(!$('signature-widget').hidden)drawSignature();
  scheduleSpaces();
}
function invalidateDetails(){
  detailAbort?.abort();roadDrawGeneration++;roadPaintAbort?.abort();vectorPaintOrigin=null;vectorCount=0;vectorData=null;projection=null;vectors.clearLayers();$('download').disabled=true;Glass.text($('length'),'—');
  Glass.text($('vector-status'),'');Glass.text($('projection-status'),'Release for detail');updateRasterVisibility();drawSignature();
}
async function selectAt(params,openSignature=true){
  if(!ready)return;
  const thisEpoch=++epoch;settleAbort?.abort();detailAbort?.abort();stopPreview();settling=true;
  vectors.remove();$('download').disabled=true;Glass.text($('mode'),'LOCATING PIN');updateRasterVisibility();updateReachSummary();drawSignature();
  const controller=settleAbort=new AbortController();
  // Paint the release position while its saved research packet is in transit.
  if(networkReady&&params.lat!==undefined&&$('show-preview').checked){
    archive.call('preview',{query:{...params,live:true,signature:!$('signature-widget').hidden}}).then(data=>{
      if(thisEpoch===epoch&&settling&&data.found&&$('show-preview').checked){
        paintLive(data);if(!$('signature-widget').hidden)drawSignature();
      }
    }).catch(()=>{}); // The saved query below remains authoritative.
  }
  try{
    const started=performance.now();
    const data=await getPreview(new URLSearchParams(params),controller.signal);
    if(thisEpoch!==epoch)return;
    data.response_ms=performance.now()-started;
    if(!data.found){restorePin(data.message);return;}
    settling=false;pinned=true;invalidateDetails();vectors.addTo(map);renderPreview(data,true);$('resume').disabled=false;Glass.text($('mode'),'LOADING VECTORS');
    const url=new URL(location.href);url.searchParams.set('origin',data.origin);history.replaceState(null,'',url);
    closeControls();if(openSignature)openWidget('signature');loadDetails(data.origin,thisEpoch);
  }catch(error){if(error.name!=='AbortError'&&thisEpoch===epoch)restorePin(error.message);}
}
// Overlap two remote reads so a slow packet cannot block every later drag.
// Keep only the latest queued position and never paint an older response.
function previewAt(ll){
  if(!pinDrag?.active||!$('show-preview').checked)return;
  previewPending={lat:ll.lat,lon:ll.lng};
  if(networkReady){drainPreview();return;}
  if(!previewFrame)previewFrame=requestAnimationFrame(()=>{previewFrame=null;drainPreview();});
}
async function drainPreview(){
  // Let the worker start the next route while the browser paints the previous one.
  // Keep only the newest pointer position beyond these two outstanding requests.
  if(activePreviews.size>=(archive?2:1)||!previewPending||!pinDrag?.active||!$('show-preview').checked)return;
  const params=previewPending;previewPending=null;params.previous=dragResult?.origin??-1;
  if(networkReady){params.live=1;if(!$('signature-widget').hidden)params.signature=1;}
  const thisEpoch=previewEpoch,sequence=++sentPreview,controller=new AbortController();
  activePreviews.add(controller);
  try{
    const started=performance.now(),data=await getPreview(new URLSearchParams(params),controller.signal);
    if(thisEpoch!==previewEpoch||!pinDrag?.active||sequence<paintedPreview)return;
    paintedPreview=sequence;
    data.response_ms=performance.now()-started;
    if(data.found){
      if(data.origin!==dragResult?.origin||data.live!==dragResult?.live){
        if(data.live)showLive(data);else renderPreview(data);
      }
    }
    else{dragResult=null;dragLayer?.hide();raster.setVisible(false);scheduleSpaces();drawSignature();Glass.text($('status'),data.message+' Release to return to the previous pin.');}
  }catch(error){if(error.name!=='AbortError'&&thisEpoch===previewEpoch&&sequence>=paintedPreview)Glass.text($('status'),error.message);}
  finally{activePreviews.delete(controller);if(networkReady)drainPreview();else if(previewPending&&pinDrag?.active&&!previewFrame)previewFrame=requestAnimationFrame(()=>{previewFrame=null;drainPreview();});}
}
function stopPreview(){
  clearTimeout(chartTimer);chartTimer=0;
  clearTimeout(detailTimer);
  previewEpoch++;for(const task of activePreviews)task.abort();activePreviews.clear();previewPending=null;dragResult=null;
  if(previewFrame){cancelAnimationFrame(previewFrame);previewFrame=null;}
}
function restorePin(message){
  dragLayer?.hide();
  settling=false;stopPreview();source.setLatLng(result?.snapped??[51.5166,-.1302]);
  vectors.addTo(map);if(result)raster.set(result);updateRasterVisibility();drawVectors();updateReachSummary();drawSignature();scheduleSpaces();
  if(projection)Glass.text($('projection-status'),'Exact · hover to inspect');
  $('download').disabled=!vectorData;Glass.text($('mode'),vectorData?'PINNED ROADS':'PIN READY');
  if(result&&(!vectorData||!projection))loadDetails(result.origin,epoch);
  if(message)Glass.text($('status'),message+' Pin returned to its previous location.');
}
async function loadDetails(id,thisEpoch){
  if(publicBase){
    Glass.text($('mode'),'CACHED WALKING TIMES');drawSignature();
    try{
      const detail=await archive.call('detail',{detailId:id});
      if(thisEpoch!==epoch||result?.origin!==id||pinDrag?.active)return;
      projection=detail;drawSignature();
    }catch(error){
      if(thisEpoch===epoch)Glass.text($('projection-status'),'Detail unavailable · '+error.message);
    }
    return;
  }
  const controller=detailAbort=new AbortController();Glass.text($('vector-status'),'Loading exact reachable road GeoJSON…');Glass.text($('projection-status'),'Loading detail…');
  await Promise.allSettled([
    (async()=>{try{
      const data=await getJSON('/api/vectors?id='+id,controller.signal);if(thisEpoch!==epoch)return;
      vectorData=data;updateRasterVisibility();drawVectors();$('download').disabled=false;Glass.text($('mode'),'PINNED ROADS');updateReachSummary();
      Glass.text($('vector-status'),`${data.geojson.features.length.toLocaleString()} exact road intervals · ${(data.request_ms/1000).toFixed(2)} s query · 15 min maximum`);
    }catch(error){if(error.name!=='AbortError'&&thisEpoch===epoch){Glass.text($('vector-status'),'Vector load failed: '+error.message);Glass.text($('mode'),'PINNED / VECTOR LOAD FAILED');}}})(),
    (async()=>{try{
      const data=await getJSON('/api/projection?id='+id,controller.signal);if(thisEpoch!==epoch)return;
      projection=data;drawSignature();
    }catch(error){if(error.name!=='AbortError'&&thisEpoch===epoch)Glass.text($('projection-status'),'Projection load failed: '+error.message);}})()
  ]);
}
// Thin screen-space strokes at overview scales, with the existing 3 px cap
// at street level. Zoom restyles loaded geometry without querying or clipping.
function roadStrokeWidth(zoom=map.getZoom()){return Math.max(.12,Math.min(3,1.5*2**(zoom-15)));}
async function drawVectors(){
  const generation=++roadDrawGeneration,data=vectorData,minutes=Number($('minutes').value);
  roadPaintAbort?.abort();const controller=roadPaintAbort=new AbortController();
  if(!data){vectors.clearLayers();return;}
  map.visibility('atlas-roads',$('show-vectors').checked&&!pinDrag?.active&&!settling);
  const geojson=roadsInWorker===data?null:data.geojson;roadsInWorker=data;
  try{
    const clipped=preparedRoads?.data===data&&preparedRoads.minutes===minutes?preparedRoads.clipped:await roadsWorker.call('clip',{geojson,limit:minutes*60,palette:MAGMA});
    if(generation!==roadDrawGeneration||data!==vectorData||minutes!==Number($('minutes').value))return;
    preparedRoads={data,minutes,clipped};
    vectors.setData(clipped.geojson);
    await map.sourceReady('atlas-roads',controller.signal);
    if(generation!==roadDrawGeneration||data!==vectorData)return;
    const band=data.bands.find(b=>b.minutes===minutes);
    Glass.text($('length'),((band?band.network_length_m:clipped.length)/1000).toFixed(2)+' km');
    vectorCount=clipped.count;vectorPaintOrigin=data.origin;updateRasterVisibility();updateReachSummary();if(raster.hidden)Glass.text($('visible-count'),vectorCount.toLocaleString()+' segments');
  }catch(error){if(error.name!=='AbortError'&&generation===roadDrawGeneration)Glass.text($('vector-status'),'Road rendering failed: '+error.message);}
}
// Avoid resampling the moving raster through every translucent panel each frame.
let materialTimer=0;
function restoreMaterial(){
  clearTimeout(materialTimer);materialTimer=0;
  $('atlas').classList.remove('pin-moving');
}
function finishPinDrag(cancel=false){
  if(!pinDrag)return;const drag=pinDrag;pinDrag=null;
  restoreMaterial();
  if(pinHandle.hasPointerCapture(drag.pointerId))pinHandle.releasePointerCapture(drag.pointerId);
  if(drag.mapDragging)map.dragging.enable();if(drag.touchZoom)map.touchZoom.enable();
  pinHandle.classList.remove('dragging');stopPreview();
  if(!drag.active)return;
  if(cancel){restorePin();return;}
  const ll=source.getLatLng();selectAt({lat:ll.lat,lon:ll.lng});
}
pinHandle.onpointerdown=e=>{
  if(ready&&!networkReady&&!networkLoading)warmNetwork();
  if(!ready||pinDrag||e.button!==0||!e.isPrimary)return;
  e.preventDefault();e.stopPropagation();
  const p=map.latLngToContainerPoint(source.getLatLng()),pointer=map.mouseEventToContainerPoint(e);
  pinDrag={pointerId:e.pointerId,start:pointer,offset:p.subtract(pointer),active:false,mapDragging:map.dragging.enabled(),touchZoom:map.touchZoom.enabled()};
  map.dragging.disable();map.touchZoom.disable();pinHandle.setPointerCapture(e.pointerId);pinHandle.classList.add('dragging');
};
pinHandle.onpointermove=e=>{
  if(!pinDrag||e.pointerId!==pinDrag.pointerId)return;e.preventDefault();e.stopPropagation();
  const p=map.mouseEventToContainerPoint(e);
  if(!pinDrag.active&&p.distanceTo(pinDrag.start)<3)return;
  if(!pinDrag.active){
    pinDrag.active=true;epoch++;settleAbort?.abort();detailAbort?.abort();settling=false;stopPreview();vectors.remove();
    $('download').disabled=true;Glass.text($('mode'),'DRAGGING PIN');drawSignature();
    updateRasterVisibility();updateReachSummary();
  }
  if(archive){
    if(!materialTimer)$('atlas').classList.add('pin-moving');
    clearTimeout(materialTimer);materialTimer=setTimeout(restoreMaterial,150);
  }
  const ll=map.containerPointToLatLng(p.add(pinDrag.offset));source.setLatLng(ll);previewAt(ll);
};
pinHandle.onpointerup=e=>{if(e.pointerId!==pinDrag?.pointerId)return;e.preventDefault();e.stopPropagation();finishPinDrag();};
pinHandle.onpointercancel=pinHandle.onlostpointercapture=e=>{if(e.pointerId===pinDrag?.pointerId)finishPinDrag(true);};
pinHandle.onclick=e=>{e.preventDefault();e.stopPropagation();};
window.addEventListener('blur',()=>finishPinDrag(true));
$('resume').onclick=()=>{finishPinDrag(true);selectAt({lat:51.5166,lon:-.1302},false).then(()=>{if(result)map.panTo(result.snapped);});closeWidget('signature');};
$('minutes').oninput=updateLegend;$('opacity').oninput=()=>dragLayer?.data?paintLive(dragLayer.data):raster.draw();
$('show-preview').onchange=()=>{if(!$('show-preview').checked){stopPreview();dragLayer?.hide();}updateRasterVisibility();updateReachSummary();};$('show-vectors').onchange=drawVectors;
$('show-boundary').onchange=()=>{$('show-boundary').checked?boundary.addTo(map):boundary.remove();};
$('basemap').onchange=setBasemap;
$('map-opacity').oninput=()=>methodLayer?.setOpacity(Number($('map-opacity').value)/100);$('method').onchange=()=>{setMethod();if($('analysis-enabled').checked)openWidget('spaces');};
$('extent').onclick=()=>{map.fitBounds(boundary.getBounds(),{padding:[25,25]});};
$('download').onclick=()=>{if(!vectorData)return;const blob=new Blob([JSON.stringify({...vectorData.geojson,metadata:{archive_origin:vectorData.origin,minutes:15,semantics:vectorData.semantics,algorithm:vectorData.algorithm}})],{type:'application/geo+json'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`inner-ulez-origin-${vectorData.origin}-15min.geojson`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};

// Match Semantic Map SplitPane: hover/focus reveal, click pin, explicit dismissal.
let keyboardInput=false;
const controlsDock=$('controls-dock'),desktopControls=matchMedia('(min-width:1024px)');
function updateControls(){
  const open=controlsResizing||(!controlsDismissed&&(controlsHovered||controlsFocused||controlsPinned));
  Glass.controls(open);controlsDock.classList.toggle('is-open',open);controlsDock.classList.toggle('is-pinned',controlsPinned);
  document.body.classList.toggle('controls-open',open);
  $('controls-toggle').setAttribute('aria-expanded',String(open));$('controls-toggle').setAttribute('aria-pressed',String(controlsPinned));
  $('controls-toggle').setAttribute('aria-label',controlsPinned?'Close map controls':'Pin map controls open');
  $('controls-toggle').title=controlsPinned?'Click to close controls · Esc to close':desktopControls.matches?'Hover to explore · Click to pin controls':'Tap to open map controls';
  Glass.text($('controls-label'),controlsPinned?'Close':'Controls');$('controls-open-icon').toggleAttribute('hidden',controlsPinned);$('controls-pin-icon').toggleAttribute('hidden',!controlsPinned);
}
function openControls(pin=false){controlsDismissed=false;if(pin)controlsPinned=true;else controlsHovered=true;updateControls();}
function blurControls(){if(controlsDock.contains(document.activeElement))document.activeElement.blur();}
function closeControls(explicit=true){
  controlsPinned=false;controlsHovered=false;controlsFocused=false;controlsDismissed=explicit;blurControls();updateControls();
}
$('controls-toggle').onclick=()=>controlsPinned?closeControls():openControls(true);
controlsDock.onpointerenter=e=>{if(e.pointerType!=='mouse'||!desktopControls.matches)return;controlsDismissed=false;controlsHovered=true;updateControls();};
controlsDock.onpointerleave=e=>{
  if(e.pointerType!=='mouse')return;controlsHovered=false;controlsDismissed=false;
  if(!keyboardInput){controlsFocused=false;if(!controlsPinned)blurControls();}updateControls();
};
document.addEventListener('keydown',e=>{if(e.key==='Tab')keyboardInput=true;},true);
// Let an outside action activate before dismissing the drawer. Edge actions
// retain their positions in both the open and closed states.
document.addEventListener('pointerdown',e=>{keyboardInput=false;if(!controlsDock.contains(e.target)&&!e.target.closest('button:not(#observation-pin)'))closeControls();},true);
document.addEventListener('click',e=>{if(!controlsDock.contains(e.target)&&e.target.closest('button:not(#observation-pin)'))closeControls();});
controlsDock.addEventListener('focusin',()=>{controlsFocused=keyboardInput;if(keyboardInput)controlsDismissed=false;updateControls();});
controlsDock.addEventListener('focusout',e=>{if(!controlsDock.contains(e.relatedTarget)){controlsFocused=false;updateControls();}});
controlsDock.onkeydown=e=>{if(e.key==='Escape'){e.preventDefault();e.stopPropagation();closeControls();}};
desktopControls.addEventListener('change',()=>{controlsHovered=false;controlsFocused=false;updateControls();});
let controlsResizePointer=null;
$('controls-resizer').onpointerdown=e=>{
  if(e.button!==0||!desktopControls.matches)return;e.preventDefault();controlsResizePointer=e.pointerId;controlsResizing=true;
  e.currentTarget.setPointerCapture(e.pointerId);document.body.classList.add('is-controls-resizing');updateControls();
};
function controlsRailWidth(){return parseFloat(getComputedStyle($('atlas')).getPropertyValue('--controls-rail-width'))||64;}
function setControlsWidth(width){
  const maximum=Math.min(760,innerWidth-controlsRailWidth()-2*glassGutter()-280);
  document.documentElement.style.setProperty('--panel-width',Math.max(340,Math.min(maximum,width))+'px');
}
$('controls-resizer').onpointermove=e=>{if(e.pointerId===controlsResizePointer)setControlsWidth(innerWidth-controlsRailWidth()-e.clientX);};
function endControlsResize(){controlsResizePointer=null;controlsResizing=false;document.body.classList.remove('is-controls-resizing');updateControls();}
$('controls-resizer').onpointerup=$('controls-resizer').onpointercancel=$('controls-resizer').onlostpointercapture=endControlsResize;
$('controls-resizer').onkeydown=e=>{
  if(!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();
  const width=parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--panel-width'));setControlsWidth(width+(e.key==='ArrowLeft'?20:-20));
};
function updateToolbarClearance(){
  const bar=document.querySelector('.topbar'),tools=document.querySelector('.widget-tools'),atlas=$('atlas');
  const clearance=Math.ceil(bar.offsetTop+bar.offsetHeight+12);
  atlas.style.setProperty('--toolbar-clearance',clearance+'px');
  atlas.style.setProperty('--tools-width',tools.offsetWidth+'px');
  const visibleTools=[...tools.children].filter(e=>!e.hidden&&getComputedStyle(e).display!=='none').length;
  const navigation=desktopControls.matches?178:Math.max(18,Math.min(clearance,innerHeight-(visibleTools*52+112+88)));
  atlas.style.setProperty('--navigation-top',navigation+'px');
}
const edgeLayoutObserver=new ResizeObserver(updateToolbarClearance);
edgeLayoutObserver.observe(document.querySelector('.topbar'));edgeLayoutObserver.observe(document.querySelector('.widget-tools'));updateToolbarClearance();
new MutationObserver(()=>{$('pin-status').title=$('mode').textContent;$('pin-status').setAttribute('aria-label',$('mode').textContent);}).observe($('mode'),{childList:true,subtree:true,characterData:true});
updateControls();
function closeWidget(name){$(name+'-widget').hidden=true;$(name+'-toggle').setAttribute('aria-expanded','false');if(name==='spaces')for(const space of spaces.values())space.reticleHost.hidden=true;}
async function openWidget(name){
  if(name==='spaces'&&!$('analysis-enabled').checked)return;
  if(innerWidth<=700)closeWidget(name==='spaces'?'signature':'spaces');
  const panel=$(name+'-widget'),wasOpen=!panel.hidden;panel.hidden=false;document.querySelectorAll('.floating-widget').forEach(el=>el.classList.toggle('active-widget',el===panel));
  scheduleSpaces();
  $(name+'-toggle').setAttribute('aria-expanded','true');
  if(name==='signature'){
    drawSignature();
    // Keep the draggable pin accessible when its floating signature opens.
    const p=map.latLngToContainerPoint(source.getLatLng()),rect=panel.getBoundingClientRect();
    if(!wasOpen&&p.x>rect.left-20&&p.x<rect.right+20&&p.y>rect.top-20&&p.y<rect.bottom+20){
      const top=p.y>innerHeight/2?96:innerHeight-rect.height-28;
      panel.dataset.moved='true';panel.style.top=Math.max(8,top)+'px';panel.style.left=(p.x>innerWidth/2?20:Math.max(10,innerWidth-rect.width-54))+'px';panel.style.bottom='auto';panel.style.right='auto';clampWidget(panel);
    }
    return;
  }
  if(!sample){
    $('spaces').textContent='Loading saved 3D comparison…';
    if(!samplePromise)samplePromise=analysisWorker.call('sample',publicBase?publicBase+'sample.json':null).then(data=>{$('spaces').textContent='';setupSpaces(data);}).catch(error=>{$('spaces').textContent=error.message;samplePromise=null;});
    await samplePromise;
  }
  scheduleSpaces();
}
for(const name of ['spaces','signature']){
  $(name+'-toggle').onclick=()=>{$(name+'-widget').hidden?openWidget(name):closeWidget(name);};
  $(name+'-close').onclick=()=>closeWidget(name);
}
$('show-signature').onclick=()=>{closeControls();openWidget('signature');};
$('show-spaces').onclick=()=>{closeControls();openWidget('spaces');};
$('analysis-enabled').onchange=()=>{
  const enabled=$('analysis-enabled').checked;$('analysis-options').hidden=!enabled;$('spaces-toggle').hidden=!enabled;setMethod();
  if(enabled)openWidget('spaces');else closeWidget('spaces');
};
document.addEventListener('keydown',e=>{
  if(e.key!=='Escape')return;
  if(pinDrag){finishPinDrag(true);return;}
  if(!$('controls').hidden){closeControls();return;}
  closeWidget('spaces');closeWidget('signature');
});
function glassGutter(){
  // Resolve the active layout's calc() in pixels, including responsive overrides.
  const probe=document.createElement('span');
  probe.style.cssText='position:absolute;visibility:hidden;width:var(--atlas-gutter,44px);height:0';
  $('atlas').appendChild(probe);
  const width=probe.getBoundingClientRect().width;
  probe.remove();
  return width||44;
}
function clampWidget(panel){
  if(!panel.dataset.moved||panel.hidden)return;
  const gutter=glassGutter(),minTop=innerWidth<=700?parseFloat(getComputedStyle($('atlas')).getPropertyValue('--toolbar-clearance'))+48:gutter;
  const rect=panel.getBoundingClientRect(),x=Math.max(gutter,Math.min(rect.left,innerWidth-rect.width-gutter)),y=Math.max(minTop,Math.min(rect.top,innerHeight-rect.height-gutter));
  panel.style.left=x+'px';panel.style.top=y+'px';panel.style.right='auto';panel.style.bottom='auto';
}
function makeDraggable(panel){
  const handle=panel.querySelector('.drag-handle');let drag=null;
  handle.tabIndex=0;handle.setAttribute('aria-label',`Move ${panel.id==='spaces-widget'?'3D manifolds':'polar and spectrum'} with arrow keys`);
  handle.onkeydown=e=>{
    if(e.target!==handle||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;
    e.preventDefault();const rect=panel.getBoundingClientRect(),step=e.shiftKey?40:10;panel.dataset.moved='true';
    panel.style.left=rect.left+(e.key==='ArrowRight'?step:e.key==='ArrowLeft'?-step:0)+'px';
    panel.style.top=rect.top+(e.key==='ArrowDown'?step:e.key==='ArrowUp'?-step:0)+'px';clampWidget(panel);scheduleSpaces();
  };
  handle.onpointerdown=e=>{
    if(e.button!==0||e.target.closest('button,select,input'))return;
    const rect=panel.getBoundingClientRect();drag={x:e.clientX,y:e.clientY,left:rect.left,top:rect.top};panel.dataset.moved='true';handle.setPointerCapture(e.pointerId);
    document.querySelectorAll('.floating-widget').forEach(el=>el.classList.toggle('active-widget',el===panel));
    scheduleSpaces();
  };
  handle.onpointermove=e=>{
    if(!drag)return;panel.style.left=drag.left+e.clientX-drag.x+'px';panel.style.top=drag.top+e.clientY-drag.y+'px';panel.style.right='auto';panel.style.bottom='auto';clampWidget(panel);scheduleSpaces();
  };
  handle.onpointerup=handle.onpointercancel=handle.onlostpointercapture=()=>{drag=null;};
}
for(const name of ['spaces','signature'])makeDraggable($(name+'-widget'));

function setupSpaces(data){
  sample=data;
  for(const method of config.methods){
    const {centre,scale}=data.views[method.id];
    const box=document.createElement('article');box.className='space';
    box.innerHTML=`<div class="space-heading"><strong><glass-text data-glass-text>${method.label}</glass-text></strong><span><glass-text data-glass-text>${method.id===$('method').value?'Map · ':''}${data.points.toLocaleString('en-US')} points</glass-text></span></div><div class="manifold-plot"><canvas tabindex="0" role="img" aria-label="${method.label} three dimensional embedding of ${data.points} randomly sampled origins"></canvas></div><p><glass-text data-glass-text>Saved 3D fit · PCA${method.input_dimensions}</glass-text></p>`;
    $('spaces').appendChild(box);const canvas=box.querySelector('canvas'),label=document.createElement('glass-text');label.dataset.glassText='';label.className='manifold-observed-label';box.querySelector('.manifold-plot').appendChild(label);
    // Composite after the glass/canvas; nested difference blending can turn
    // Chromium's backdrop-filter surface into a transparent backdrop root.
    const reticleHost=document.createElement('div');reticleHost.className='manifold-reticle-host';reticleHost.hidden=true;reticleHost.innerHTML=reticleSVG();$('atlas').append(reticleHost);
    const space={centre,scale,canvas,label,reticleHost,reticle:reticleHost.querySelector('.observation-reticle')};spaces.set(method.id,space);box.classList.toggle('map-manifold',method.id===$('method').value);
    let drag=null;
    canvas.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,moved:0};canvas.setPointerCapture(e.pointerId);};
    canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;yaw+=dx*.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.008));drag.moved+=Math.abs(dx)+Math.abs(dy);drag.x=e.clientX;drag.y=e.clientY;scheduleSpaces();};
    canvas.onpointerup=()=>{drag=null;};
    canvas.onpointercancel=()=>{drag=null;};
    canvas.onkeydown=e=>{if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();yaw+=(e.key==='ArrowLeft'?-.1:e.key==='ArrowRight'?.1:0);pitch+=(e.key==='ArrowUp'?-.1:e.key==='ArrowDown'?.1:0);scheduleSpaces();}};
  }
  scheduleSpaces();
}
function sized(canvas){const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2);if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);return {ctx,w,h};}
function drawSpaces(){
  const ui=getComputedStyle(document.body),muted=ui.getPropertyValue('--muted'),line=ui.getPropertyValue('--line'),text=ui.getPropertyValue('--text');
  for(const [id,space] of spaces){
    const w=space.canvas.clientWidth,h=space.canvas.clientHeight;if(!w||!h)continue;
    const ratio=Math.min(devicePixelRatio||1,2),width=Math.round(w*ratio),height=Math.round(h*ratio);
    const cloudKey=JSON.stringify([yaw,pitch,w,h,width,height,muted,line,text]);
    if(space.cloudKey!==cloudKey&&!space.pendingKey){
      space.pendingKey=cloudKey;
      const jobYaw=yaw,jobPitch=pitch;
      analysisWorker.call('cloud',{method:id,w,h,ratio:Math.min(devicePixelRatio||1,2),yaw:jobYaw,pitch:jobPitch,muted,line}).then(cloud=>{
        space.cloud?.close();space.cloud=cloud.bitmap;space.fit=cloud.fit;space.cloudKey=cloudKey;space.pendingKey=null;
        const cy=Math.cos(jobYaw),sy=Math.sin(jobYaw),cp=Math.cos(jobPitch),sp=Math.sin(jobPitch);
        space.project=v=>{const x=v[0]-space.centre[0],y=v[1]-space.centre[1],z=v[2]-space.centre[2];return [w/2+(cy*x+sy*z-cloud.midX)*cloud.fit.scale,h/2-(cp*y+sp*sy*x-sp*cy*z-cloud.midY)*cloud.fit.scale];};
        scheduleSpaces();
      }).catch(error=>{space.pendingKey=null;Glass.text($('status'),'Manifold rendering failed: '+error.message);});
    }
    // Pin moves update the overlay only. Keep the existing point bitmap.
    if(space.cloud&&(space.painted!==space.cloud||space.canvas.width!==width||space.canvas.height!==height)){
      const {ctx}=sized(space.canvas);
      ctx.drawImage(space.cloud,0,0,w,h);
      space.painted=space.cloud;
    }
    if(!space.project){space.label.hidden=true;space.reticleHost.hidden=true;continue;}
    // An in-flight resize may temporarily stretch the retained bitmap. Keep
    // its observation overlay on the same scale until the fitted bitmap lands.
    const project=v=>{const p=space.project(v);return [p[0]*w/space.fit.width,p[1]*h/space.fit.height];};
    const observed=pinDrag?.active?(dragResult?.embeddings?dragResult:null):result;
    space.reticleHost.hidden=!observed;space.reticleHost.style.zIndex=String(Number(getComputedStyle($('spaces-widget')).zIndex)+1);
    space.label.hidden=!observed;
    if(observed){const p=project(observed.embeddings[id]),size=reticleSize(manifoldPointSize),rect=space.canvas.getBoundingClientRect();space.reticleHost.style.left=rect.left+'px';space.reticleHost.style.top=rect.top+'px';space.reticleHost.style.width=rect.width+'px';space.reticleHost.style.height=rect.height+'px';space.reticle.style.left=p[0]+'px';space.reticle.style.top=p[1]+'px';space.reticle.style.setProperty('--reticle-size',size+'px');space.reticle.dataset.pointSize=String(manifoldPointSize);space.reticle.dataset.reticleSize=String(size);Glass.text(space.label,'#'+observed.origin);space.label.style.left=Math.max(4,Math.min(w-90,p[0]+size/2+4))+'px';space.label.style.top=(Math.max(12,Math.min(h-5,p[1]-size/2-4))-9)+'px';}
  }
}
function scheduleSpaces(){
  if(spacesFrame)return;
  spacesFrame=requestAnimationFrame(()=>{
    spacesFrame=0;
    if(sample&&!$('spaces-widget').hidden)drawSpaces();
  });
}
$('reset').onclick=()=>{yaw=-.55;pitch=.3;scheduleSpaces();};

function currentSignature(){
  if(pinDrag?.active)return dragResult?.preview_projection??null;
  if(settling)return dragLayer?.data?.preview_projection??raster.data?.preview_projection??null;
  return projection??result?.preview_projection??null;
}
function drawSignature(){
  const ui=getComputedStyle(document.body),muted=ui.getPropertyValue('--muted'),line=ui.getPropertyValue('--line'),text=ui.getPropertyValue('--text');
  const channel=Number($('channel').value),p=sized($('polar')),s=sized($('spectrum')),data=currentSignature();
  if(!data){
    for(const v of [p,s]){v.ctx.fillStyle=muted;v.ctx.font='13px sans-serif';v.ctx.fillText('Waiting for preview…',20,40);}
    Glass.text($('signature-origin'),'Observation');Glass.text($('polar-info'),'0–1 · 1,200 m');Glass.text($('spectrum-info'),'Hover to inspect');
    Glass.text($('projection-status'),publicBase?(dragResult?.live?'Pause to load the saved signature':'Drag the pin to explore'):'Drag to preview · release for detail');return;
  }
  const nr=data.rings,nt=data.sectors,nm=data.modes.length,approx=data.approximate;
  Glass.text($('polar-resolution'),`${nr} × ${nt}`);Glass.text($('spectrum-resolution'),`${nr} × ${nm}`);
  Glass.text($('signature-origin'),`${approx?'Preview':'Exact'} · #${data.origin.toLocaleString()}`);
  const cells=data.polar[channel],cx=p.w/2,cy=p.h/2,radius=Math.min(p.w,p.h)*.42;
  const color=(value,max=1)=>MAGMA[Math.max(0,Math.min(255,Math.round(value/max*255)))];
  for(let ring=0;ring<nr;ring++)for(let sector=0;sector<nt;sector++){
    const start=-(sector+.5)*Math.PI*2/nt,end=-(sector-.5)*Math.PI*2/nt,inner=radius*ring/nr,outer=radius*(ring+1)/nr;
    p.ctx.beginPath();p.ctx.arc(cx,cy,outer,start,end);p.ctx.arc(cx,cy,inner,end,start,true);p.ctx.closePath();
    p.ctx.fillStyle=approx&&data.sector_coverage[ring][sector]===0?'#555':color(cells[ring][sector]);p.ctx.fill();
  }
  p.ctx.strokeStyle=line;for(const r of [1/3,2/3,1]){p.ctx.beginPath();p.ctx.arc(cx,cy,radius*r,0,Math.PI*2);p.ctx.stroke();}
  p.ctx.fillStyle=text;p.ctx.font='11px sans-serif';p.ctx.fillText('N',cx-4,Math.max(11,cy-radius-10));p.ctx.fillText('E',cx+radius+8,cy+4);p.ctx.fillText('0',cx+3,cy+13);p.ctx.fillText('1,200 m',cx-radius,Math.min(p.h-3,cy+radius+18));
  const amplitudes=data.spectrum[channel],includeDC=$('dc').checked,first=includeDC?0:1,max=Math.max(...amplitudes.flatMap(row=>row.slice(first)),1e-12);
  const left=38,top=18,width=s.w-52,height=s.h-48;
  for(let ring=0;ring<nr;ring++)for(let mode=0;mode<nm;mode++){
    s.ctx.fillStyle=mode===0&&!includeDC?'#555':color(amplitudes[ring][mode],max);
    s.ctx.fillRect(left+mode*width/nm,top+(nr-1-ring)*height/nr,width/nm+.2,height/nr+.2);
  }
  s.ctx.fillStyle=muted;s.ctx.font='10px sans-serif';
  for(const mode of nm===7?[0,1,2,3,4,5,6]:[0,6,12,18,24,30,36])s.ctx.fillText(String(mode),left+(mode+.5)*width/nm-4,top+height+17);
  s.ctx.fillText('1,200',0,top+8);s.ctx.fillText('0 m',9,top+height);s.ctx.fillText('Mode k',left,top+height+30);
  signatureInfo('polar-info','0–1 · 1,200 m',`${data.channels[channel]} · fixed 0–1 scale · east right / north up · ${data.ring_m} m rings`);
  signatureInfo('spectrum-info',`0–${max.toPrecision(3)} · ${includeDC?'DC on':'DC off'}`,`Amplitude |rFFT| / ${nt} · ${includeDC?'DC included':'DC shown in grey; excluded from color scale'}`);
  Glass.text($('projection-status'),approx?(data.live?'Live · 15 min preview · release for detail':'Preview · release for detail'):'Exact · hover to inspect');
  $('projection-status').title=approx?`${data.compute_ms.toFixed(2)} ms · ${(data.coverage*100).toFixed(2)}% cache coverage · missing border excluded`:'24 rings · 5° sectors';

}
$('channel').onchange=drawSignature;$('dc').onchange=drawSignature;
function signatureInfo(id,label,details){Glass.text($(id),label);$(id).title=details;}
document.addEventListener('atlas-theme-change',()=>{scheduleSpaces();drawSignature();});
$('polar').onmousemove=e=>{
  const data=currentSignature();if(!data)return;
  const c=$('polar'),rect=c.getBoundingClientRect(),dx=e.clientX-rect.left-c.clientWidth/2,dy=c.clientHeight/2-(e.clientY-rect.top),radius=Math.min(c.clientWidth,c.clientHeight)*.42,ring=Math.floor(Math.hypot(dx,dy)/radius*data.rings);if(ring>=data.rings)return;
  const sector=Math.floor(((Math.atan2(dy,dx)+Math.PI/data.sectors+Math.PI*2)%(Math.PI*2))/(Math.PI*2)*data.sectors)%data.sectors;
  const value=data.polar[Number($('channel').value)][ring][sector].toFixed(4);
  signatureInfo('polar-info',`${ring*data.ring_m}–${(ring+1)*data.ring_m} m · ${sector*data.sector_degrees}° · ${value}`,`Radius ${ring*data.ring_m}–${(ring+1)*data.ring_m} m · angle ${sector*data.sector_degrees}° from east · ${value}${data.approximate?' · '+(data.sector_coverage[ring][sector]*100).toFixed(1)+'% cache coverage':''}`);
};
$('spectrum').onmousemove=e=>{
  const data=currentSignature();if(!data)return;
  const c=$('spectrum'),rect=c.getBoundingClientRect(),nm=data.modes.length,mode=Math.floor((e.clientX-rect.left-38)/(c.clientWidth-52)*nm),ring=data.rings-1-Math.floor((e.clientY-rect.top-18)/(c.clientHeight-48)*data.rings);if(mode<0||mode>=nm||ring<0||ring>=data.rings)return;
  const value=data.spectrum[Number($('channel').value)][ring][mode].toPrecision(3);
  signatureInfo('spectrum-info',`${ring*data.ring_m}–${(ring+1)*data.ring_m} m · k ${mode} · ${value}`,`Radius ${ring*data.ring_m}–${(ring+1)*data.ring_m} m · mode ${mode} · ${mode===0?'DC mean':(360/mode).toFixed(1)+'° angular period'} · amplitude ${value}`);
};
const widgetResize=new ResizeObserver(()=>{scheduleSpaces();if(!$('signature-widget').hidden)drawSignature();});
widgetResize.observe($('signature-widget'));widgetResize.observe($('spaces-widget'));
// MapScene coalesces observer notifications and redraws in the resize frame.
window.addEventListener('resize',()=>{
  if(innerWidth<=700&&!$('spaces-widget').hidden&&!$('signature-widget').hidden){
    closeWidget($('spaces-widget').classList.contains('active-widget')?'signature':'spaces');
  }
  scheduleSpaces();drawSignature();if(desktopControls.matches)setControlsWidth(parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--panel-width')));updateToolbarClearance();for(const name of ['spaces','signature'])clampWidget($(name+'-widget'));});
(async()=>{
  try{
    config=await getJSON(publicBase?publicBase+'config.json':'/api/config');Glass.text($('population'),config.population.toLocaleString());Glass.text($('scope'),config.scope);Glass.text($('accuracy'),config.preview_accuracy);Glass.text($('metric-scope'),config.metric_scope);
    for(const m of config.methods){const option=document.createElement('option');option.value=m.id;option.textContent=m.label+' · 3D';$('method').appendChild(option);}
    $('method').value='localmap3';boundary=map.boundary(config.boundary);ready=true;updateLegend();drawSignature();
    Glass.text($('status'),publicBase?'Drag the pin to explore walking times.':'Drag the observation reticle. Release for exact roads and signature.');
    const id=new URLSearchParams(location.search).get('origin');
    await selectAt(id===null?{lat:51.5166,lon:-.1302}:{id},false);if(result)map.setView(result.snapped,15);
    if(result&&new URLSearchParams(location.search).get('signature')==='1')openWidget('signature');
    warmNetwork();
  }catch(error){Glass.text($('status'),'Unable to open atlas: '+error.message);}
})();

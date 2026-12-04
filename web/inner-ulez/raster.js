// Native custom layer: original Float32 times, warped mesh and palette share
// the basemap's GL context and camera matrix. No second map canvas.
class Raster {
  constructor(){this.id='atlas-preview';this.type='custom';this.renderingMode='2d';this.hidden=false;this.textureUploads=0;}
  addTo(scene){this.scene=scene;scene.layer(this);return this;}
  onAdd(map,gl){
    this.map=map;this.gl=gl;this.uploaded=false;
    this.floatTextures=gl instanceof WebGL2RenderingContext||!!gl.getExtension('OES_texture_float');
    const shader=(type,source)=>{const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;};
    this.program=gl.createProgram();
    const vertex=shader(gl.VERTEX_SHADER,'attribute vec2 position;attribute vec2 uv;uniform mat4 matrix;uniform vec4 anchorClip;varying vec2 tex;void main(){tex=uv;gl_Position=anchorClip+matrix*vec4(position,0.,0.);}');
    const colour=this.floatTextures?'float t=texture2D(image,tex).r;if(t<0.||t>limit)discard;float i=floor(28.+227.*(1.-clamp(t/limit,0.,1.))+.5);vec4 c=texture2D(palette,vec2((i+.5)/256.,.5));':'vec4 c=texture2D(image,tex);';
    const fragment=shader(gl.FRAGMENT_SHADER,'precision highp float;varying vec2 tex;uniform sampler2D image;uniform sampler2D palette;uniform float limit;uniform float opacity;void main(){'+colour+'gl_FragColor=vec4(c.rgb*c.a*opacity,c.a*opacity);}');
    gl.attachShader(this.program,vertex);gl.attachShader(this.program,fragment);gl.linkProgram(this.program);gl.deleteShader(vertex);gl.deleteShader(fragment);
    if(!gl.getProgramParameter(this.program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(this.program));
    this.vertices=gl.createBuffer();this.indices=gl.createBuffer();
    const texture=()=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);for(const key of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,key,gl.NEAREST);for(const key of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,key,gl.CLAMP_TO_EDGE);return t;};
    this.texture=texture();this.paletteTexture=texture();this.palette=MAGMA.map(c=>[1,3,5].map(k=>parseInt(c.slice(k,k+2),16)));
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,256,1,0,gl.RGB,gl.UNSIGNED_BYTE,new Uint8Array(this.palette.flat()));
    this.locations={};for(const name of ['image','palette','limit','matrix','anchorClip','opacity'])this.locations[name]=gl.getUniformLocation(this.program,name);
    this.attributes={position:gl.getAttribLocation(this.program,'position'),uv:gl.getAttribLocation(this.program,'uv')};if(this.data)this.buildMesh();
  }
  setVisible(visible){if(this.hidden===!visible)return;this.hidden=!visible;this.draw();}
  set(data){
    const changed=!this.data||data.origin!==this.data.origin||data.values!==this.data.values;this.data=data;
    if(changed){this.uploaded=false;this.cpuLimit=-1;if(this.gl)this.buildMesh();
      const bins=new Uint32Array(16);for(const t of data.values)if(t>=0&&t<=900)bins[Math.ceil(t/60)]++;
      for(let i=1;i<16;i++)bins[i]+=bins[i-1];this.counts=bins;
    }this.draw();
  }
  buildMesh(){
    const data=this.data,gl=this.gl,n=data.mesh_side,vertices=new Float32Array(data.mesh.length*4),indices=[];this.anchor=data.mesh[0].map(v=>v/256);
    for(let y=0;y<=n;y++)for(let x=0;x<=n;x++){
      const i=y*(n+1)+x,p=data.mesh[i];vertices.set([p[0]/256-this.anchor[0],p[1]/256-this.anchor[1],x/n,y/n],i*4);
      if(x<n&&y<n)indices.push(i,i+1,i+n+1,i+1,i+n+2,i+n+1);
    }
    this.meshVertices=vertices;this.meshIndices=new Uint16Array(indices);this.indexCount=indices.length;this.meshDirty=true;
  }
  draw(){this.scene.engine.triggerRepaint();if(this.counts&&!this.hidden)Glass.text($('visible-count'),this.counts[Number($('minutes').value)].toLocaleString()+' cells');}
  render(gl,args){
    if(!this.data||this.hidden)return;const [h,w]=this.data.shape;if(!h||!w)return;
    const limit=timeLimit(),matrix=args.defaultProjectionData.mainMatrix;
    gl.useProgram(this.program);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.texture);
    if(this.meshDirty){gl.bindBuffer(gl.ARRAY_BUFFER,this.vertices);gl.bufferData(gl.ARRAY_BUFFER,this.meshVertices,gl.STATIC_DRAW);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,this.indices);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,this.meshIndices,gl.STATIC_DRAW);this.meshDirty=false;}
    if(!this.uploaded||(!this.floatTextures&&this.cpuLimit!==limit)){
      const alignment=gl.getParameter(gl.UNPACK_ALIGNMENT),flip=gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL),premultiply=gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);
      if(this.floatTextures){const webgl2=gl instanceof WebGL2RenderingContext;gl.texImage2D(gl.TEXTURE_2D,0,webgl2?gl.R32F:gl.LUMINANCE,w,h,0,webgl2?gl.RED:gl.LUMINANCE,gl.FLOAT,this.data.values);}
      else{
        const rgba=new Uint8Array(w*h*4);for(let i=0;i<this.data.values.length;i++){const t=this.data.values[i];if(t<0||t>limit)continue;rgba.set([...this.palette[Math.round(28+227*(1-t/limit))],255],i*4);}
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,rgba);this.cpuLimit=limit;
      }
      gl.pixelStorei(gl.UNPACK_ALIGNMENT,alignment);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,flip);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,premultiply);this.uploaded=true;this.textureUploads++;
    }
    gl.uniform1i(this.locations.image,0);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.paletteTexture);gl.uniform1i(this.locations.palette,1);
    gl.uniform1f(this.locations.limit,limit);gl.uniform1f(this.locations.opacity,Number($('opacity').value)/100);gl.uniformMatrix4fv(this.locations.matrix,false,matrix);
    const [x,y]=this.anchor;gl.uniform4fv(this.locations.anchorClip,[matrix[0]*x+matrix[4]*y+matrix[12],matrix[1]*x+matrix[5]*y+matrix[13],matrix[2]*x+matrix[6]*y+matrix[14],matrix[3]*x+matrix[7]*y+matrix[15]]);
    gl.bindBuffer(gl.ARRAY_BUFFER,this.vertices);for(const [name,offset] of [['position',0],['uv',8]]){const loc=this.attributes[name];gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,16,offset);}
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,this.indices);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.disable(gl.DEPTH_TEST);gl.drawElements(gl.TRIANGLES,this.indexCount,gl.UNSIGNED_SHORT,0);
  }
  onRemove(_map,gl){for(const t of [this.texture,this.paletteTexture])gl.deleteTexture(t);for(const b of [this.vertices,this.indices])gl.deleteBuffer(b);gl.deleteProgram(this.program);this.gl=null;this.uploaded=false;}
}

// Draw the small moving field independently of the basemap. Its three projected
// corners follow the national grid, so roads stay fixed as the origin changes.
class DragLayer {
  constructor(scene){
    this.map=scene.engine;
    const canvas=this.canvas=document.createElement('canvas');
    canvas.width=canvas.height=300;canvas.hidden=true;
    canvas.style.cssText='position:absolute;left:0;top:0;pointer-events:none;transform-origin:0 0;image-rendering:pixelated';
    this.map.getCanvas().after(canvas);
    this.ctx=canvas.getContext('2d');
    this.image=this.ctx.createImageData(300,300);
    // Pack the palette using the same native byte order as the image buffer.
    this.pixels=new Uint32Array(this.image.data.buffer);
    const rgba=new Uint8Array(256*4);
    MAGMA.forEach((c,i)=>rgba.set([parseInt(c.slice(1,3),16),parseInt(c.slice(3,5),16),parseInt(c.slice(5),16),255],4*i));
    this.colors=new Uint32Array(rgba.buffer);
    this.map.on('move',()=>this.position());
    this.map.on('resize',()=>this.position());
  }
  position(){
    if(!this.data)return;
    const [a,b,c]=this.data.corners.map(ll=>this.map.project(ll));
    this.canvas.style.transform='matrix('+[(b.x-a.x)/300,(b.y-a.y)/300,(c.x-a.x)/300,(c.y-a.y)/300,a.x,a.y].join(',')+')';
  }
  hide(){this.data=null;this.canvas.hidden=true;}
  show(data,limit,opacity){
    this.data=data;
    const out=this.pixels;
    let count=0;
    for(let y=0;y<300;y++)for(let x=0;x<300;x++){
      const t=data.values[y*300+x],p=(299-y)*300+x;
      if(t<0||t>limit){out[p]=0;continue;}
      out[p]=this.colors[Math.round(28+227*(1-t/limit))];count++;
    }
    this.ctx.putImageData(this.image,0,0);
    this.canvas.style.opacity=String(opacity);
    this.position();this.canvas.hidden=false;
    return count;
  }
}

/* Face AI worker: runs face-api.js (TensorFlow.js) off the main thread so the game never freezes. */
let ready=null,fa=null;
function init(){if(ready)return ready;ready=(async()=>{
  self.window=self;self.HTMLImageElement=self.HTMLImageElement||function(){};self.HTMLVideoElement=self.HTMLVideoElement||function(){};if(typeof OffscreenCanvas!=='undefined'){self.HTMLCanvasElement=self.HTMLCanvasElement||OffscreenCanvas;self.CanvasRenderingContext2D=self.CanvasRenderingContext2D||self.OffscreenCanvasRenderingContext2D;}if(typeof OffscreenCanvas!=='undefined'){self.document=self.document||{createElement:()=>new OffscreenCanvas(1,1)};}
  importScripts('face-api.js','face-weights.js');fa=self.faceapi;
  try{if(fa.env&&fa.env.monkeyPatch&&typeof OffscreenCanvas!=='undefined')fa.env.monkeyPatch({Canvas:OffscreenCanvas,createCanvasElement:()=>new OffscreenCanvas(1,1),createImageElement:()=>({})});}catch(e){}
  let be='cpu';try{if(typeof OffscreenCanvas!=='undefined'&&await fa.tf.setBackend('webgl'))be='webgl';else await fa.tf.setBackend('cpu');}catch(e){await fa.tf.setBackend('cpu');}
  await fa.tf.ready();
  const wm=k=>{const W=self.FA_W[k],s=atob(W.b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return fa.tf.io.decodeWeights(u.buffer,W.m.flatMap(g=>g.weights));};
  await fa.nets.tinyFaceDetector.loadFromWeightMap(wm('tiny'));await fa.nets.faceLandmark68Net.loadFromWeightMap(wm('lm'));self.FA_W=null;
  // warm-up so the first real photo is fast
  const z=fa.tf.zeros([160,160,3]);try{await fa.detectSingleFace(z,new fa.TinyFaceDetectorOptions({inputSize:160}));}catch(e){}z.dispose();
  return be;})();return ready;}
onmessage=async e=>{const m=e.data;
  try{if(m.t==='init'){const be=await init();postMessage({t:'ready',be});return;}
    if(m.t==='detect'){await init();const img=fa.tf.tidy(()=>{const px=new Uint8Array(m.buf),n=m.w*m.h,rgb=new Uint8Array(n*3);for(let i=0;i<n;i++){rgb[i*3]=px[i*4];rgb[i*3+1]=px[i*4+1];rgb[i*3+2]=px[i*4+2];}return fa.tf.tensor3d(rgb,[m.h,m.w,3],'int32');});
      let r=null;for(const size of [320,416]){r=await fa.detectSingleFace(img,new fa.TinyFaceDetectorOptions({inputSize:size,scoreThreshold:.35})).withFaceLandmarks();if(r)break;}
      img.dispose();postMessage({t:'lm',id:m.id,lm:r?r.landmarks.positions.map(p=>[p.x,p.y]):null});}}
  catch(err){postMessage({t:'err',id:m.id,msg:String(err&&err.message||err)});}};

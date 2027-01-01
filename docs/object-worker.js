'use strict';
importScripts('matte/ort.wasm.min.js');
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./matte/',self.location.href).href;
ort.env.logLevel='error';
const root='https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8/';
const specs={
 encoder:[root+'mobile_sam_image_encoder.onnx','580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749',28157093],
 decoder:[root+'sam_mask_decoder_single.onnx','93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d',16501323],
 rmbg:['https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx','a6648479275dfd0ede0f3a8abc20aa5c437b394681b05e5af6d268250aaf40f3',44403226],
 refine:['https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model.onnx','5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333',224005088]
};
const sessions={},status=note=>postMessage({note});
let image,embedding,W,H,quality;
async function session(key,files){
 if(sessions[key])return sessions[key];
 const [url,hash,size]=specs[key];
 const file=files.find(a=>a.size===size);
 let bytes;
 if(file)bytes=await file.arrayBuffer();
 else{
  if(key!=='refine'&&key!=='rmbg'){
   try{
    const chunks=await Promise.all((key==='encoder'?[0,1,2]:[0,1]).map(async i=>{const res=await fetch('models/'+key+i+'.bin',{cache:'force-cache'});if(!res.ok)throw Error();return res.arrayBuffer()}));
    if(chunks.reduce((sum,part)=>sum+part.byteLength,0)===size)bytes=await new Blob(chunks).arrayBuffer()
   }catch{}
  }
  if(!bytes){
   let cache;
   try{cache=await caches.open('jini-model-110');bytes=await (await cache.match(url))?.arrayBuffer()}catch{}
   if(!bytes){
    if(key==='rmbg')status('RMBG-1.4 신경망 모델 내려받는 중 · 44 MB (최초 1회)');
    const response=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer'});
    if(!response.ok)throw Error('모델을 받을 수 없습니다. ONNX 파일을 선택하세요.');
    bytes=await response.arrayBuffer();
    if(cache&&bytes.byteLength===size)try{await cache.put(url,new Response(bytes))}catch{}
   }
  }
 }
 if(bytes.byteLength!==size||Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('')!==hash)throw Error('모델 파일이 일치하지 않습니다.');
 // Split the three largest deformable convolutions into 16 groups of four
 // input channels. Sum partial outputs before bias. Only for the pinned model.
 if(key==='refine'){
  importScripts('tiles.js');
  const chunks=[];let offset=0;
  for(const [start,end,data] of self.tileGraph){
   chunks.push(new Uint8Array(bytes,offset,start-offset),Uint8Array.from(atob(data),c=>c.charCodeAt(0)));offset=end
  }
  chunks.push(new Uint8Array(bytes,offset));bytes=await new Blob(chunks).arrayBuffer()
 }
 return sessions[key]=await ort.InferenceSession.create(new Uint8Array(bytes),{executionProviders:['wasm'],enableCpuMemArena:false,enableMemPattern:false,graphOptimizationLevel:'basic'});
}
const tensor=(data,dims)=>new ort.Tensor('float32',Float32Array.from(data),dims);
function pixels(x,y,w,h,n,m){
 const c=new OffscreenCanvas(n,m),g=c.getContext('2d');g.drawImage(image,x,y,w,h,0,0,n,m);
 return g.getImageData(0,0,n,m).data
}
async function outline({bitmap,points,box,files,automatic}){
 if(bitmap){image?.close();image=bitmap;W=image.width;H=image.height;embedding=null}
 if(!embedding){
  status('MobileSAM · 그림 분석 중');
  const enc=await session('encoder',files),scale=1024/Math.max(W,H),w=Math.round(W*scale),h=Math.round(H*scale);
  const p=pixels(0,0,W,H,w,h),rgb=new Float32Array(w*h*3);
  for(let i=0,j=0;i<p.length;i+=4){rgb[j++]=p[i];rgb[j++]=p[i+1];rgb[j++]=p[i+2]}
  embedding=(await enc.run({input_image:new ort.Tensor('float32',rgb,[h,w,3])})).image_embeddings
 }
 status('MobileSAM · 개체 윤곽 계산 중');
 const dec=await session('decoder',files),coords=[],labels=[];
 for(const [x,y,label] of [...points,...(box?[[box[0],box[1],2],[box[2],box[3],3]]:[[0,0,-1]])]){
  const scale=1024/Math.max(W,H);coords.push(x*scale,y*scale);labels.push(label)
 }
 const out=await dec.run({image_embeddings:embedding,point_coords:tensor(coords,[1,labels.length,2]),point_labels:tensor(labels,[1,labels.length]),mask_input:new ort.Tensor('float32',new Float32Array(65536),[1,1,256,256]),has_mask_input:tensor([0],[1]),orig_im_size:tensor([H,W],[2])});
 quality=out.iou_predictions.data[0];if(out.masks.data.length!==W*H)throw Error('마스크 크기가 다릅니다.');
 const mask=new Uint8ClampedArray(W*H);
 for(let i=0;i<mask.length;i++){
  if(box&&!automatic&&(i%W<box[0]||i%W>box[2]||i/W<box[1]||Math.floor(i/W)>box[3]))continue;
  const v=out.masks.data[i];mask[i]=v>0?Math.min(255,115+v*110):0
 }
 return mask
}
async function refine({mask,files,bitmap}){if(bitmap){image=bitmap;W=image.width;H=image.height}
 status('BiRefNet-lite · 경계 보정 중');
 for(const k of ["encoder","decoder"])if(sessions[k]){await sessions[k].release();delete sessions[k]} embedding=null; const net=await session('refine',files);
 let l=W,r=0,t=H,b=0;
 for(let i=0;i<mask.length;i++)if(mask[i]){l=Math.min(l,i%W);r=Math.max(r,i%W);t=Math.min(t,i/W|0);b=Math.max(b,i/W|0)}
 const pad=Math.max(8,Math.round(Math.max(r-l,b-t)*.12));
 l=Math.max(0,l-pad);r=Math.min(W,r+pad+1);t=Math.max(0,t-pad);b=Math.min(H,b+pad+1);
 const p=pixels(l,t,r-l,b-t,1024,1024),N=1024*1024,d=new Float32Array(N*3);
 for(let i=0;i<N;i++){
  d[i]=(p[4*i]/255-.485)/.229;d[i+N]=(p[4*i+1]/255-.456)/.224;d[i+2*N]=(p[4*i+2]/255-.406)/.225
 }
 status('투명도 계산 중 · 1분 이상 걸릴 수 있습니다');const logits=(await net.run({input_image:new ort.Tensor('float32',d,[1,3,1024,1024])})).output_image.data;
 const result=new Uint8ClampedArray(mask.length);
 let count=0,kept=0;
 for(let y=t;y<b;y++)for(let x=l;x<r;x++){
  const k=y*W+x;if(!mask[k])continue;
  count++;
  const i=Math.floor((y-t+.5)*1024/(b-t))*1024+Math.floor((x-l+.5)*1024/(r-l));
  const a=1/(1+Math.exp(-logits[i]));
  result[k]=a<.04?0:Math.min(mask[k],Math.round(a*255));
  if(result[k]>100)kept++
 }
 if(kept<count*.3)throw Error('보정 시 개체가 너무 작아져 이전 윤곽을 유지합니다.');
 return result
}
async function runRmbg({bitmap,files}){
 if(bitmap){image?.close();image=bitmap;W=image.width;H=image.height;embedding=null}
 status('RMBG-1.4 · 신경망 전경·그림자 분리 중');
 const net=await session('rmbg',files);
 const S=1024,N=S*S,p=pixels(0,0,W,H,S,S),d=new Float32Array(N*3);
 for(let i=0;i<N;i++){
  d[i]=p[4*i]/255-.5;d[i+N]=p[4*i+1]/255-.5;d[i+2*N]=p[4*i+2]/255-.5
 }
 const out=await net.run({[net.inputNames[0]]:new ort.Tensor('float32',d,[1,3,S,S])});
 const raw=out[net.outputNames[0]].data;
 let mn=1e9,mx=-1e9;
 for(let i=0;i<N;i++){const v=raw[i];if(v<mn)mn=v;if(v>mx)mx=v}
 const span=mx>mn?mx-mn:1, mask=new Uint8ClampedArray(W*H);
 for(let y=0;y<H;y++){
  const sy=Math.min(S-1,Math.floor((y+.5)*S/H))*S, row=y*W;
  for(let x=0;x<W;x++){
   const sx=Math.min(S-1,Math.floor((x+.5)*S/W));
   mask[row+x]=Math.round(((raw[sy+sx]-mn)/span)*255)
  }
 }
 quality=1;
 return mask
}
onmessage=async e=>{try{
 const mask=await (e.data.rmbg?runRmbg:(e.data.mask?refine:outline))(e.data);
 postMessage({mask,quality},[mask.buffer])
}catch(err){postMessage({error:String(err.message||err).slice(0,180)})}};
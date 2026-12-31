'use strict';
importScripts('ort.wasm.min.js');
ort.env.logLevel='error';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
const {min,max,round,ceil,floor}=Math;
let det,rec,dict;
async function start(){
 if(rec)return;
 const response=await fetch('korean100.json');
 if(!response.ok)throw Error('한글 사전 로드 실패');
 dict=await response.json();
 for(const name of ['det','rec']){
  let source='det-inference.onnx';
  if(name==='rec'){
   const blocks=await Promise.all(['rec-0.bin','rec-1.bin'].map(async path=>{
    const response=await fetch(path);if(!response.ok)throw Error('인식 모델 로드 실패');
    return new Uint8Array(await response.arrayBuffer())
   }));
   source=new Uint8Array(blocks[0].length+blocks[1].length);
   source.set(blocks[0]);source.set(blocks[1],blocks[0].length)
  }
  const session=await ort.InferenceSession.create(source,{executionProviders:['wasm'],logSeverityLevel:3});
  if(name==='det')det=session;else rec=session;
 }
}
function input(bitmap,x,y,w,h,W,H,detect){
 const c=new OffscreenCanvas(W,H),g=c.getContext('2d');
 g.drawImage(bitmap,x,y,w,h,0,0,W,H);
 const p=g.getImageData(0,0,W,H).data,n=W*H,t=new Float32Array(3*n);
 for(let k=0;k<3;k++){
  const a=detect?[.485,.456,.406][k]:.5,b=detect?[.229,.224,.225][k]:.5;
  for(let i=0;i<n;i++)t[k*n+i]=(p[i*4+2-k]/255-a)/b
 }
 return new ort.Tensor('float32',t,[1,3,H,W]);
}
async function run(model,tensor){
 const v=await model.run({[model.inputNames[0]]:tensor});
 return v[model.outputNames[0]]
}
async function locate(im,limit){
 const w=im.width,h=im.height,s=min(2,limit/max(w,h));
 const W=max(32,round(w*s/32)*32),H=max(32,round(h*s/32)*32);
 const out=await run(det,input(im,0,0,w,h,W,H,true));
 const d=out.data,n=d.length,stack=new Int32Array(n),boxes=[];
 if(n!==W*H)throw Error('위치 모델 출력 오류');
 for(let k=0;k<n;k++){
  if(d[k]<.30)continue;
  let l=W,r=0,t=H,b=0,len=1,sum=d[k];stack[0]=k;d[k]=0;
  for(let i=0;i<len;i++){
   let p=stack[i],x=p%W,y=floor(p/W);
   l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);
   for(let j of [p-1,p+1,p-W,p+W]){
    if(d[j]>=.30&&Math.abs(j%W-x)<2){stack[len++]=j;sum+=d[j];d[j]=0}
   }
  }
  if(len<10||sum/len<.51||r-l<3||b-t<2||b-t>H*.24)continue;
  const pad=1.48*(r-l+1)*(b-t+1)/(2*(r-l+b-t+2));
  const x=max(0,round((l-pad)*w/W)),y=max(0,round((t-pad)*h/H));
  const bw=min(w,round((r+1+pad)*w/W))-x,bh=min(h,round((b+1+pad)*h/H))-y;
  if(bw>=5&&bh>=5)boxes.push({x,y,w:bw,h:bh,prob:sum/len});
 }
 return boxes.sort((a,b)=>b.prob-a.prob).slice(0,200)
}
async function read(im,box){
 const {x,y,w,h}=box,W=max(32,min(1920,round(w*48/h)));
 const out=await run(rec,input(im,x,y,w,h,W,48,false)),d=out.data,n=out.dims.at(-1);
 if(n!==dict.length)throw Error('한글 사전 불일치');
 let text='',sum=0,num=0,last=0;
 for(let i=0;i<d.length;i+=n){
  let k=0;
  for(let j=1;j<n;j++)if(d[i+j]>d[i+k])k=j;
  if(k&&k!==last){text+=dict[k];sum+=d[i+k];num++}
  last=k
 }
 return {...box,text:text.trim(),confidence:num?round(100*sum/num):0}
}
self.onmessage=async({data:{im,limit}})=>{
 try{
  await start();
  if(limit===-1){postMessage({rows:[await read(im,{x:0,y:0,w:im.width,h:im.height})]});return}
  const rows=[];
  const boxes=await locate(im,limit);
  for(const box of boxes){
   let row=await read(im,box);
   if(box.h>box.w*1.35&&box.h>20&&row.confidence<85){
    const w=box.h,h=round(box.w*.75);
    for(const angle of [72,90,-72,-90]){
     const c=new OffscreenCanvas(w,h),g=c.getContext('2d');
     g.translate(w/2,h/2);g.rotate(-angle*Math.PI/180);
     g.drawImage(im,-box.x-box.w/2,-box.y-box.h/2);
     const alt=await read(c,{x:0,y:0,w,h});
     if(alt.confidence>max(73,row.confidence)&&alt.text.length>=2)row={...box,confidence:alt.confidence,text:alt.text,angle,rw:w,rh:h};
     if(row.confidence>94)break
    }
   }
   rows.push(row)
  }
  // A high contrast vertical seam can invert the foreground mid-sentence.
  const sw=im.width,sh=round(im.height*.32),strip=new OffscreenCanvas(sw,sh),ctx=strip.getContext('2d');
  ctx.drawImage(im,0,0);const p=ctx.getImageData(0,0,sw,sh).data;
  let seam=0,best=sh*.56;
  for(let x=round(sw*.2);x<sw*.8;x++){
   let count=0;
   for(let y=0;y<sh;y++){const k=4*(y*sw+x)+1;if(Math.abs(p[k]-p[k-4])>80)count++}
   if(count>best){seam=x;best=count}
  }
  if(seam)for(let i=0;i<rows.length;i++){
   const r=rows[i];
   if(r.y+r.h>sh||r.x>seam-r.h||r.x+r.w<seam+r.h)continue;
   const adj=rows.find(b=>b!==r&&b.x>seam&&Math.abs(b.x-r.x-r.w)<r.h&&Math.abs(b.y-r.y)<.25*r.h);
   const end=adj?adj.x+adj.w:r.x+r.w;
   const left=await read(im,{...r,w:seam-r.x}),right=await read(im,{...r,x:seam,w:end-seam});
   if(min(left.confidence,right.confidence)>82&&left.text&&right.text){
    if(!adj&&r.confidence>=92&&r.text.endsWith(right.text)){
     const leading=r.text.slice(0,-right.text.length).trim();
     if(leading)left.text=leading
    }
    rows[i]={...left,side:-1};rows.push({...right,side:1});if(adj)adj.skip=true
   }
  }
  postMessage({rows:rows.filter(b=>!b.skip)})
 }catch(e){postMessage({error:e.message||String(e)})}finally{im.close()}
};
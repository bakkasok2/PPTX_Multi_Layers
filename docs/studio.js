(()=>{
'use strict';
const $=id=>document.getElementById(id),dialog=$('objectStudio'),canvas=$('objectImage'),ctx=canvas.getContext('2d'),note=$('objectNote');
let src,worker,mask,drag,busy=false,apply,mode,history=[],token=0,files=[];
const active=()=>history.at(-1)||{box:null,points:[]};
function resetWorker(){token++;worker?.terminate();worker=null;busy=false}
dialog.onclose=()=>{resetWorker();src=apply=mask=drag=null;history=[];canvas.width=1};
function setMode(value){
 mode=value;
 dialog.querySelectorAll('[data-prompt]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.prompt===value));
}
function draw(){
 if(!src)return;
 let {box,points}=active(),scale=canvas.width/Math.max(1,canvas.getBoundingClientRect().width);
 ctx.clearRect(0,0,canvas.width,canvas.height);
 ctx.drawImage(src,0,0);
 if(mask){
  const overlay=ctx.getImageData(0,0,src.width,src.height),p=overlay.data;
  for(let i=0;i<mask.length;i++){
   let off=i*4;
   if($('solo').checked)p[off+3]=p[off+3]*mask[i]/255;
   else if(mask[i]){p[off]*=.52;p[off+1]=p[off+1]*.52+105;p[off+2]=p[off+2]*.52+95}
  }
  ctx.putImageData(overlay,0,0)
 }
 if(drag&&mode==='box')box=[...drag.start,...drag.end];
 if(!$('solo').checked||!mask){
  if(box){ctx.strokeStyle='#7152ff';ctx.lineWidth=scale*2;ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1])}
  for(const [x,y,label] of points){
   ctx.fillStyle=label?'#008560':'#d83e53';ctx.strokeStyle='white';ctx.lineWidth=scale*1.6;
   ctx.beginPath();ctx.arc(x,y,7*scale,0,7);ctx.fill();ctx.stroke();
   ctx.beginPath();ctx.moveTo(x-scale*4,y);ctx.lineTo(x+scale*4,y);if(label){ctx.moveTo(x,y-scale*4);ctx.lineTo(x,y+scale*4)}ctx.stroke()
  }
 }
 const can=!!mask&&!busy;
 for(const id of ['objectApply','objectRefine','solo','brush'])$(id).disabled=!can;
 $('objectInfer').disabled=busy||(!active().box&&!points.some(p=>p[2]));
 $('objectUndo').disabled=busy||!history.length;
 $('objectClear').disabled=busy;
 $('modelInput').disabled=busy;
}
function push(next){history.push(next);if(history.length>20)history.shift()}
const pos=e=>{let rect=canvas.getBoundingClientRect();return [Math.max(0,Math.min(src.width-1,Math.round((e.clientX-rect.left)*src.width/rect.width))),Math.max(0,Math.min(src.height-1,Math.round((e.clientY-rect.top)*src.height/rect.height)))]};
function erase(at){
 const [x,y]=at,r=Math.max(1,Math.round(8*src.width/canvas.clientWidth));
 for(let j=Math.max(0,y-r);j<=Math.min(src.height-1,y+r);j++){
  const span=Math.floor(Math.sqrt(r*r-(j-y)**2));mask.fill(0,j*src.width+Math.max(0,x-span),j*src.width+Math.min(src.width,x+span+1))
 }
}
canvas.onpointerdown=e=>{
 if(busy||drag||e.button!==0)return;
 canvas.setPointerCapture(e.pointerId);
 drag={start:pos(e),end:pos(e)};
 if(mode==='erase'&&mask){push({...active(),saved:mask});mask=mask.slice();erase(drag.start);draw()}
};
canvas.onpointermove=e=>{
 if(!drag||busy)return;const to=pos(e);
 if(mode==='erase'&&mask){
  const [x,y]=drag.end,n=Math.ceil(Math.hypot(to[0]-x,to[1]-y)/3);
  for(let i=1;i<=n;i++)erase([Math.round(x+(to[0]-x)*i/n),Math.round(y+(to[1]-y)*i/n)])
 }
 drag.end=to;draw()
};
canvas.onpointercancel=()=>{drag=null;draw()};
canvas.onpointerup=e=>{
 if(!drag||busy)return;
 const [x,y]=drag.start,[u,v]=pos(e);drag=null;
 if(mode==='erase'){draw();return}
 let {box,points}=active();
 if(mode==='box'&&Math.abs(u-x)>3&&Math.abs(v-y)>3){
  box=[Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)];points=[]
 }else points=[...points,[u,v,mode==='minus'?0:1]];
 push({box,points,saved:mask});mask=null;$('solo').checked=false;
 if(mode==='box')setMode('plus');
 note.textContent='필요한 점을 더 찍고 윤곽 찾기를 누르세요.';draw()
};
dialog.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{if(!busy){setMode(b.dataset.prompt);if(mode!=='erase')$('solo').checked=false;draw()}});
$('solo').onchange=draw;
$('objectUndo').onclick=()=>{mask=history.pop()?.saved||null;drag=null;if(!mask){setMode(active().box?'plus':'box');$('solo').checked=false}draw()};
$('objectClear').onclick=()=>{history=[];mask=drag=null;setMode('box');$('solo').checked=false;draw()};
$('modelInput').onchange=e=>{files=Array.from(e.target.files);resetWorker();note.textContent=files.length+'개 파일 선택 · 모델은 이 탭에서만 사용합니다.';draw()};
async function infer(refine){
 if(busy||drag)return;
 busy=true;draw();note.textContent='모델을 준비하고 있습니다…';
 const job=++token;
 try{
  const bitmap=!worker?await createImageBitmap(src):null;
  if(job!==token){bitmap?.close();return}
  worker??=new Worker('object-worker.js?v=1');
  const next=await new Promise((ok,no)=>{
   worker.onerror=e=>no(Error(e.message||'모델 실행 실패'));
   worker.onmessage=e=>{if(e.data.note)note.textContent=e.data.note;else if(e.data.error)no(Error(e.data.error));else ok(e.data.mask)};
   const {points,box}=active();
   worker.postMessage({bitmap,box,points,files,mask:refine?mask:null},bitmap?[bitmap]:[])
  });
  if(job!==token)return;
  if(!next.some(v=>v>80))throw Error('선택한 곳에서 개체를 찾지 못했습니다.');
  if(mask)push({...active(),saved:mask});
  mask=next;$('solo').checked=true;
  note.textContent=(refine?'경계 보정 완료':'윤곽 선택 완료')+' · 결과를 확인한 뒤 개체 추가를 누르세요.'
 }catch(e){
  if(job!==token)return;
  resetWorker();note.textContent=(refine?'정밀 보정 실패 · 이전 선택 유지. ':'')+(/^[가-힣]/.test(e.message)?e.message:'모델을 불러오지 못했습니다. ONNX 파일을 선택하거나 직접 분리를 이용하세요.')
 }finally{if(job===token||!worker){busy=false;draw()}}
}
$('objectInfer').onclick=()=>infer(false);$('objectRefine').onclick=()=>infer(true);
$('objectClose').onclick=()=>dialog.close();
$('objectApply').onclick=()=>{
 if(!mask||busy)return;
 try{
  let l=src.width,r=0,t=src.height,b=0;
  for(let i=0;i<mask.length;i++)if(mask[i]){
   const x=i%src.width,y=i/src.width|0;l=Math.min(x,l);r=Math.max(x,r);t=Math.min(y,t);b=Math.max(y,b)
  }
  if(l>=r||t>=b)throw Error('개체를 다시 선택하세요.');
  const cut=JiniCut(src,[{x:l,y:t},{x:r+1,y:t},{x:r+1,y:b+1},{x:l,y:b+1}],'mask',mask);
  apply(cut);dialog.close()
 }catch(e){note.textContent=e.message}
};
window.openStudio=(layer,commit)=>{
 src=layer.canvas;apply=commit;history=[];drag=mask=null;canvas.width=src.width;canvas.height=src.height;
 $('solo').checked=false;setMode('box');note.textContent='개체를 감싸도록 드래그하거나 개체 안쪽을 한 번 누르세요.';
 dialog.showModal();draw()
};
})();
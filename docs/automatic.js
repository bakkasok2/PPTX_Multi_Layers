(()=>{
'use strict';
const {min,max,round,abs,floor}=Math;
let worker,unavailable=false;
function stop(){worker?.terminate();worker=null}
function reset(){stop();unavailable=false}
async function call(message,status,timeout=180000){
 worker??=new Worker('object-worker.js?v=110');
 return new Promise((resolve,reject)=>{
  const handle=setTimeout(()=>{stop();reject(Error('개체 분석 시간 초과'))},timeout);
  worker.onerror=e=>{clearTimeout(handle);reject(Error('개체 모델 실행 오류'))};
  worker.onmessage=({data})=>{
   if(data.note){status(data.note);return}
   clearTimeout(handle);data.error?reject(Error(data.error)):resolve(data)
  };
  worker.postMessage({...message,files:[]},message.bitmap?[message.bitmap]:[])
 })
}
// Locate foreground islands at two contrasts and sample textured areas that
// cannot be described by a background palette. Coordinates refer to clean pixels.
function proposals(c,cells){
 const W=c.width,H=c.height,k=min(1,480/W,360/H),w=round(W*k),h=round(H*k),n=w*h;
 const ctx=Engine.make(w,h).getContext('2d');ctx.drawImage(c,0,0,w,h);
 const p=ctx.getImageData(0,0,w,h).data, hist=new Map(),blocked=new Uint8Array(n);
 for(const a of cells)for(let y=max(0,floor(a.y*k));y<min(h,(a.y+a.h)*k);y++)blocked.fill(1,y*w+max(0,floor(a.x*k)),y*w+min(w,round((a.x+a.w)*k)));
 for(let i=0;i<n;i++){
  const j=i*4,r=p[j],g=p[j+1],b=p[j+2],key=(r>>5)*64+(g>>5)*8+(b>>5);
  const a=hist.get(key)||[0,0,0,0];a[0]+=r;a[1]+=g;a[2]+=b;a[3]++;hist.set(key,a)
 }
 const colors=[...hist.values()].sort((a,b)=>b[3]-a[3]).slice(0,5).filter((a,i)=>!i||a[3]>n*.07).map(a=>a.slice(0,3).map(z=>z/a[3]));
 const diff=new Float32Array(n),edge=new Float32Array(n),seeds=[],probes=[];
 for(let i=w+1;i<n-w-1;i++){
  if(blocked[i])continue;
  const j=i*4;
  diff[i]=min(...colors.map(a=>max(abs(p[j]-a[0]),abs(p[j+1]-a[1]),abs(p[j+2]-a[2]))));
  for(let v=j;v<j+3;v++)edge[i]+=abs(p[v-4]-p[v+4])+abs(p[v-w*4]-p[v+w*4])
 }
 const add=(x,y,r,b,count)=>{
  const a=r-x,d=b-y,size=a*d;
  if(min(a,d)<min(w,h)*.045||max(a/d,d/a)>5||size>n*.39||count<size*.19)return;
  if(seeds.some(s=>min(s.r,r)-max(s.x,x)>.79*max(s.r-s.x,a)&&min(s.b,b)-max(s.y,y)>.79*max(s.b-s.y,d)))return;
  const pad=max(3,round(min(a,d)*.055));
  seeds.push({x,y,r,b,count,box:[max(0,round((x-pad)/k)),max(0,round((y-pad)/k)),min(W-1,round((r+pad)/k)),min(H-1,round((b+pad)/k))],points:[]})
 };
 for(const threshold of [47,98,145]){
  const area=Uint8Array.from(diff,d=>d>threshold?1:0);
  const m=area.slice();
  for(let i=w;i<n-w;i++)if(area[i]&&area[i-1]+area[i+1]+area[i-w]+area[i+w]<3)m[i]=0;
  PixelOps.components(m,w,h,n*.0015,n*.36,a=>add(a.x,a.y,a.r,a.b,a.count))
 }
 seeds.sort((a,b)=>b.count-a.count);
 const cols=7,rows=max(3,round(h/w*cols));
 for(let j=0;j<rows;j++)for(let i=0;i<cols;i++){
  let best=0,pt,count=0;
  for(let y=floor((j+.08)*h/rows);y<(j+.92)*h/rows;y+=3)for(let x=floor((i+.08)*w/cols);x<(i+.92)*w/cols;x+=3){
   let score=0;
   for(let u=-3;u<=3;u+=2)for(let v=-3;v<=3;v+=2){
    const a=(y+u)*w+x+v;if(edge[a]>105)score++;
   }
   if(edge[y*w+x]>120)count++;
   if(score>=2&&diff[y*w+x]>23){
    const rank=score+min(6,diff[y*w+x]/29)-4*(abs(x*cols/w-i-.5)+abs(y*rows/h-j-.5));
    if(rank>best){best=rank;pt=[round(x/k),round(y/k),1]}
   }
  }
  if(pt&&count>5&&best>4)probes.push({points:[pt],rank:best+count*.03})
 }
 // Radial gradient votes supply separate prompts for touching round objects,
 // plus concentric outer-housing box prompts for large circular dials/watches (e.g. pocket watch bezels + crowns).
 const votes=new Uint16Array(n),lo=max(12,round(min(w,h)*.063)),hi=round(min(w,h)*.29);
 for(let i=w+1;i<n-w-1;i++)if(edge[i]>145){
  const j=i*4+1,dx=p[j+4]-p[j-4],dy=p[j+4*w]-p[j-4*w],len=Math.hypot(dx,dy);
  if(len<38)continue;
  for(let r=lo;r<hi;r+=2){
   const d=round(dx*r/len)+round(dy*r/len)*w;
   votes[i+d]++;votes[i-d]++
  }
 }
 const peaks=[],rings=[];
 for(let y=lo;y<h-lo;y+=2)for(let x=lo;x<w-lo;x+=2){
  let v=0;for(let a=-2;a<=2;a++)for(let b=-2;b<=2;b++)v+=votes[(y+a)*w+x+b];
  if(v>44)peaks.push({x,y,v})
 }
 const dirs=Array.from({length:80},(_,i)=>[Math.cos(i*Math.PI/40),Math.sin(i*Math.PI/40)]);
 for(const {x,y} of peaks.sort((a,b)=>b.v-a.v).slice(0,150)){
  if(rings.some(a=>Math.hypot(x-a.x,y-a.y)<a.radius))continue;
  let radius=0,best=0;
  for(let r=lo;r<=min(x-2,y-2,w-x-3,h-y-3,hi);r++){
   let hit=0;
   for(const [dx,dy] of dirs)for(let j=-1;j<=1;j++)if(edge[(y+round((r+j)*dy))*w+x+round((r+j)*dx)]>174){hit++;break}
   if(hit>=60&&hit+r*.55>best){best=hit+r*.55;radius=r}
  }
  if(!radius||rings.some(a=>Math.hypot(x-a.x,y-a.y)<.82*(a.radius+radius)))continue;
  const d=round(radius*1.16);
  rings.push({x,y,radius,ring:radius/k,points:[[round(x/k),round(y/k),1]],box:[max(0,round((x-d)/k)),max(0,round((y-d)/k)),min(W-1,round((x+d)/k)),min(H-1,round((y+d)/k))]});
  // [v11.2 Node P0] For large bottom/edge-clipped nested circular dials (e.g. giant pocket watch), also emit an enclosing outer-housing box prompt!
  if(radius>=min(w,h)*.125 && y+radius*2.3>h){
   const ox=round(radius*2.35), ot=round(radius*4.1);
   rings.push({x,y,radius:radius*2.2,ring:radius*2.2/k,points:[],box:[max(0,round((x-ox)/k)),max(0,round((y-ot)/k)),min(W-1,round((x+ox)/k)),min(H-1,round((y+ox)/k))]});
  }
  if(rings.length>=10)break
 }
 const whole=ObjectDetail.clusters(edge,w,h,k,W,H);
 return [...whole,...rings,...seeds.filter(s=>!whole.some(a=>a.box.every((v,i)=>abs(v-s.box[i])<W*.014))).slice(0,16),...probes.sort((a,b)=>b.rank-a.rank).slice(0,22)]
}
function candidate(mask,W,H,prompt,quality){
 const n=W*H;let l=W,t=H,r=0,b=0,count=0,stable=0;
 for(let i=0;i<n;i++)if(mask[i]){
  const x=i%W,y=i/W|0;
  l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);count++;if(mask[i]>240)stable++
 }
 const w=r-l+1,h=b-t+1;
 if(count<n*.0014||count>n*.38||w*h>n*.53||count<w*h*.16||min(w,h)<min(W,H)*.034||max(w/h,h/w)>6||stable<count*.59||quality<.55)return;
 if(prompt.box&&count<(prompt.box[2]-prompt.box[0])*(prompt.box[3]-prompt.box[1])*.15)return;
 const data=new Uint8Array(w*h);
 for(let y=0;y<h;y++)data.set(mask.subarray((t+y)*W+l,(t+y)*W+l+w),y*w);
 return {x:l,y:t,w,h,count,data,cluster:prompt.cluster,score:quality+.22*stable/count+(prompt.box?.length?.08:0)}
}
async function find(c,cells,status,extraPrompts=[]){
 const W=c.width,H=c.height,bag=[],base=proposals(c,cells);
 const seeds=[...extraPrompts,...base.filter(s=>!s.box||!extraPrompts.some(e=>e.box.every((v,i)=>abs(v-s.box[i])<W*.02)))];
 for(let j=0;j<seeds.length;j++){
  const prompt=seeds[j],pt=prompt.points[0];
  if(pt&&!prompt.ring&&bag.some(a=>pt[0]>=a.x&&pt[0]<a.x+a.w&&pt[1]>=a.y&&pt[1]<a.y+a.h&&a.data[(pt[1]-a.y)*a.w+pt[0]-a.x]))continue;
  const show=()=>status('자동 개체 탐색 '+(j+1)+' / '+seeds.length);
  show();
  const result=await call({...prompt,automatic:true,bitmap:j===0?await createImageBitmap(c):null},show);
  const a=candidate(result.mask,W,H,prompt,result.quality);if(!a)continue;
  if(prompt.ring&&min(a.w,a.h)>1.55*prompt.ring)a.score+=.45;
  if(prompt.neural)a.score+=.12;
  bag.push(a)
 }
 return bag
}
function combine(bag,W,H){
 const n=W*H,ids=new Uint16Array(n);
 let id=0,total=0,area=0;
 for(const a of bag.sort((a,b)=>b.score-a.score)){
  const offset=a.y*W+a.x;
  let overlap=0;
  for(let y=0;y<a.h;y++)for(let x=0;x<a.w;x++)if(a.data[y*a.w+x]&&ids[offset+y*W+x])overlap++;
  if(overlap>.23*a.count||total+a.count-overlap>n*.66||area+a.w*a.h>3.7*n)continue;
  total+=a.count-overlap;area+=a.w*a.h;id++;
  for(let y=0;y<a.h;y++)for(let x=0;x<a.w;x++)if(a.data[y*a.w+x]&&!ids[offset+y*W+x])ids[offset+y*W+x]=id
 }
 return {mask:ids,photo:true,count:id}
}
async function separate(s,status){
 let added=0;
 for(const l of [...s.layers]){
  if(l.type!=='background'&&!(l.type==='object'&&l.bitmap&&l.w*l.h>s.w*s.h*.48))continue;
  const c=l.canvas,W=c.width,H=c.height;
  if(min(W,H)<60||l.rotation||l.rotate)continue;
  const cells=(s.plan?.cells||[]).map(a=>({...a,x:(a.x-l.x)*W/l.w,y:(a.y-l.y)*H/l.h,w:a.w*W/l.w,h:a.h*H/l.h})).filter(a=>a.x>=0&&a.y>=0&&a.x+a.w<=W&&a.y+a.h<=H);
  try{
   const pixels=c.getContext('2d').getImageData(0,0,W,H).data;
   let clear=false;for(let i=3;i<pixels.length;i+=64)if(pixels[i]<245){clear=true;break}
   if(clear)continue;
   let m;
   status('전체 구도 및 반복 설명판 분석');
   try{m=SceneLayout.plan(c,cells)}catch(e){s.trace.push('구도 분석 보류 · '+e.message)}
   let parts;
   try{
    const region=RegionGraph.plan(c,m);
    if(region){
     status('경계 추적 및 연결 관계 확인');
     const result=RegionGraph.split(region);
     if(result.objects.length===region.count&&result.error<.3){
      parts=result;m={kind:region.kind,count:region.count};
      s.trace.push('윤곽 그래프 · '+result.objects.map(a=>a.name).join(' / '))
     }
    }
   }catch(e){s.trace.push('그래프 보류 · '+e.message)}
   if(m?.count){
    s.trace.push(m.kind+' · '+m.count+'개 영역 계획');
    status(m.kind+' · '+m.count+'개 영역 분리')
   }
   let fgProb=null;
   const useNeuralFg=Boolean(document.getElementById('neuralFg')?.checked ?? true);
   if(!m?.count&&!unavailable&&useNeuralFg&&window.NeuralGraph)try{
    status('RMBG-1.4 신경망 전경·그림자 분리');
    const rm=await call({rmbg:true,bitmap:await createImageBitmap(c)},status,180000);
    if(rm?.mask?.length===W*H) fgProb=rm.mask;
   }catch(e){s.trace.push('신경망 전경 보류 · '+e.message)}
   if(!m?.count&&!unavailable)try{
    const extra=fgProb?NeuralGraph.proposalsFromFg(fgProb,W,H):[];
    const bag=await find(c,cells,status,extra);
    if(bag.length){status("전체 윤곽과 부분 후보 비교");m=ObjectDetail.group(combine(ObjectDetail.select(bag,c),W,H),c,cells)}
   }catch(e){stop();unavailable=true;s.warnings.push('AI 탐색 실패 · 색상 분석으로 전환 · '+e.message)}
   if(!parts&&!m?.count)m=JiniMasks.plan(c,cells);
   // [v11.1 Node N1~N3] Neural Consensus Graph (RMBG-1.4 + MobileSAM):
   // Vetoes blurry cast shadows & wood-grain specks, completes severed hollow monuments & watch lids,
   // and supplies `fgProb` for Node H0 (clean background heal) and Node N3 (neural edge matting)!
   if(!parts&&(!m?.kind)&&fgProb&&window.NeuralGraph){
    status('RMBG-1.4 × MobileSAM 신경망 합의 정화');
    const nm=NeuralGraph.fuse(c,m,fgProb);
    if(nm?.count){
     m=nm;
     const st=nm.neuralStats;
     if(st) s.trace.push(`신경망 합의(그림자 제거 ${st.vetoed} · 파편 ${st.specks} · 복원 ${st.promoted+st.attached})`);
    }else if(m&&!m.fgProb){ m={...m, fgProb}; }
   }
   status('배경 복원 및 개체 재합성 검사');
   const protectedCells=m.kind?cells.filter(b=>b.w*b.h<W*H*.016&&cells.length>=6):cells;
   parts??=JiniRestore.split(c,m,protectedCells);
   if(!Number.isFinite(parts.error)||parts.error>2)throw Error('재합성 오차 초과');
   if(!parts.objects.length)continue;
   const items=parts.objects.map((a,i)=>({...a,bitmap:true,name:parts.objects[i].name&&!a.name.startsWith('개체 ')?a.name:m.kind?m.kind+' '+(i+1):'자동 개체 '+(added+i+1),x:l.x+a.x*l.w/W,y:l.y+a.y*l.h/H,w:a.w*l.w/W,h:a.h*l.h/H}));
   s.layers.splice(s.layers.indexOf(l),1,{...l,canvas:parts.background},...items);
   added+=items.length;s.trace.push('재합성 평균 오차 '+parts.error.toFixed(3))
  }catch(e){s.warnings.push('개체 분리 보류 · '+e.message)}
 }
 s.method+=' · 자동 분리 '+added+'개';
 s.autoCount=added
}
window.AutoObjects={separate,find,combine,stop,reset,proposals};
})();
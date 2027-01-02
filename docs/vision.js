(()=>{
'use strict';
let worker,busy=Promise.resolve(),offline=false;
const {max,min,round,abs}=Math;
function stop(){worker?.terminate();worker=null;offline=false}
async function infer(c,limit=1344){
 if(offline)throw Error('모델 로딩 실패');
 const image=await createImageBitmap(c);
 return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>fail('시간 초과'),150000);
  function fail(reason){clearTimeout(timer);stop();offline=true;reject(Error(reason))}
  try{
   worker??=new Worker('vision-worker.js?v=101');
   worker.onerror=e=>fail(e.message||'실행 실패');
   worker.onmessage=({data})=>{clearTimeout(timer);if(data.error)fail(data.error);else resolve(data.rows)};
   worker.postMessage({im:image,limit},[image])
  }catch(e){image.close();fail(e.message)}
 })
}
const norm=t=>t.replace(/\s/g,'').toLowerCase();
async function check(c,b){
 const scale=min(4,48/b.h,2100/b.w),w=round(b.w*scale),h=round(b.h*scale);
 const crop=Engine.make(w+40,h+40),ctx=crop.getContext('2d');
 ctx.fillStyle='#fff';ctx.fillRect(0,0,w+40,h+40);
 const p=c.getContext('2d').getImageData(b.x,b.y,b.w,b.h).data;
 let sum=0;for(let i=1;i<p.length;i+=4)sum+=p[i]
 ctx.filter=(sum*4/p.length<128?'invert(1) ':'')+'grayscale(1) contrast(160%)';
 ctx.drawImage(c,b.x,b.y,b.w,b.h,20,20,w,h);
 const rows=await JiniOCR.read(crop,7);
 if(!rows.length)return;
 const other=rows.map(r=>r.text).join(' '),score=min(...rows.map(r=>r.confidence));
 if(norm(other)===norm(b.text)){b.confidence=max(b.confidence,score);return}
 if(score>=75&&score>b.confidence+10&&(!/[가-힣]/.test(b.text)||/[가-힣]/.test(other))&&!/\d/.test(b.text)){
  b.text=other;b.confidence=score
 }
 b.disputed=true
}
function overlap(a,b){return JiniInk.intersect(a,b)/max(1,min(a.w*a.h,b.w*b.h))}
async function isolated(c,raw,scan){
 const w=c.width,h=c.height,src=c.getContext('2d').getImageData(0,0,w,h).data,mask=new Uint8Array(w*h);
 for(let i=0;i<mask.length;i++)if(src[i*4+1]>207&&src[i*4+2]>166&&src[i*4]>212)mask[i]=1;
 const candidates=[],added=[];
 PixelOps.components(mask,w,h,10,round(h*h*.003),p=>{
  const W=p.r-p.x,H=p.b-p.y;
  if(H<h*.012||H>h*.087||W<.21*H||W>H*.93||p.count<.16*W*H||p.count>.78*W*H)return;
  const a={x:p.x,y:p.y,w:W,h:H};
  if(raw.some(b=>b.text&&b.confidence>=65&&overlap(b,a)>.3))return;
  const nearby=raw.some(b=>b.text&&b.confidence>=70&&b.y>=p.b-H*.18&&b.y<p.b+H*1.4&&abs(b.x+b.w/2-p.x-W/2)<H*.7&&b.h>H*.63&&b.h<3*H);
  if(!nearby)return;
  let bright=0;
  for(let j=p.y;j<p.b;j++)for(const x of [p.x-2,p.r+1])if(src[(j*w+x)*4+1]>180)bright++;
  if(bright>H*.8)return;
  candidates.push(a)
 });
 for(const a of candidates.slice(0,18)){
  const votes={};
  for(const fraction of [.21,.32,.13]){
   const pad=max(2,round(a.h*fraction)),crop=Engine.make(a.w+pad*2,a.h+pad*2);
   crop.getContext('2d').drawImage(c,pad-a.x,pad-a.y);
   const r=(await scan(crop))[0];
   if(!r||!/^\d$/.test(r.text)||r.confidence<81)continue;
   if(votes[r.text]&&max(votes[r.text],r.confidence)>=92){
    added.push({...a,text:r.text,confidence:min(r.confidence,votes[r.text]),digit:true,prob:1});break
   }
   votes[r.text]=r.confidence
  }
 }
 return added
}
async function process(s,c,cells,status,summary,tiltedLayers){
 status('한국어 AI로 글자 위치 분석 중 · 첫 실행 시 모델 다운로드');
 const run=busy.then(()=>infer(c));busy=run.catch(()=>{});
 let raw=await run;
 const scan=image=>{const r=busy.then(()=>infer(image,-1));busy=r.catch(()=>{});return r};
 const arc=await JiniArc.read(c,status,[],scan).catch(()=>({areas:[],boxes:[],dots:[]}));
 const onArc=b=>arc.areas.some(a=>overlap(a,b)>.28);
 if(arc.boxes.length){
  raw=raw.filter(b=>!onArc(b));
  s.trace.push('원호 회전 글상자 '+arc.boxes.length+'개');
  s.warnings.push('원형 글자의 띄어쓰기와 숫자를 확인하세요')
 }
 const numbers=await isolated(c,raw,scan).catch(()=>[]);
 raw.push(...numbers);
 if(numbers.length)s.trace.push('독립 숫자 '+numbers.length+'개');
 const rows=[],pending=[],reads=[],src=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
 let comparisons=0;
 for(const b of raw.sort((a,b)=>b.confidence-a.confidence)){
  if(rows.some(a=>overlap(a,b)>.66))continue;
  if((b.confidence<88||/\(\s*\)|\d[.,]\d|\d%/.test(b.text))&&comparisons<16){
   status('숫자 및 불확실한 글줄 교차 확인 '+(++comparisons));
   try{await check(c,b)}catch{b.disputed=true}
  }
  if(!b.text||b.confidence<64||!/[가-힣a-zA-Z0-9]/.test(b.text)||b.text.length===1&&b.confidence<86){pending.push(b);continue}
  b.cell=cells.find(a=>b.x+b.w/2>=a.x&&b.x+b.w/2<a.x+a.w&&b.y+b.h/2>=a.y&&b.y+b.h/2<a.y+a.h);
  if(b.cell&&cells.filter(a=>JiniInk.intersect(a,b)>.2*b.w*b.h).length>1){pending.push(b);continue}
  rows.push(b)
 }
 if(!rows.length&&!arc.boxes.length)return false;
 status('본문과 표 글상자 생성 및 배경 복원');
 const layers=[...arc.boxes],erase=[];
 for(const cell of [undefined,...cells]){
  const group=rows.filter(b=>b.cell===cell).sort((a,b)=>a.y-b.y||a.x-b.x);
  if(!group.length)continue;
  const pieces=group.map(b=>{
   const style=Precise.style(src,c.width,c.height,b);
   if(b.digit){style.color="#fff2df";style.weight=700;style.size=b.h*1.18}
   if(b.angle)return tiltedLayers({boxes:[{...style,x:b.x+(b.w-b.rw)/2,y:b.y+(b.h-b.rh)/2,w:b.rw,h:b.rh,text:b.text,rotation:b.angle}]})[0];
   const layer=Precise.textLayer({...style,x:b.x,y:b.y,w:b.w,h:b.h,text:b.text});
   layer.confidence=b.confidence;layer.needsReview=b.disputed||b.confidence<90;
   return layer
  });
  const merged=JiniParagraph.merge(pieces);
  for(const l of merged){
   if(cell)l.cell=cell;
   if(group.some(r=>(r.disputed||r.confidence<90)&&overlap(l,r)>.45))l.needsReview=true;
   layers.push(l)
  }
  if(cell)reads.push({cell,text:merged.map(l=>l.text).join('\n'),lines:group});
  erase.push(...group.map(b=>{
   if(!cell)return b;
   const x=max(cell.x+3,b.x),y=max(cell.y+3,b.y);
   return {...b,x,y,w:min(cell.x+cell.w-3,b.x+b.w)-x,h:min(cell.y+cell.h-3,b.y+b.h)-y,protectedCell:true}
  }).filter(b=>b.w>0&&b.h>0))
 }
 const audit={checked:0,repaired:0,before:0,after:0,unresolved:0};
 status('글줄 연결 · 배경색 검사 및 재복원');
 let bg=JiniInk.erase(c,erase,[arc],audit);
 // Search the restored slide once more at a different resolution. Only erase
 // a new region when a matching editable text box has been made.
 status('복원 배경에서 남은 글자 재검사');
 let more=0;
 try{
  const second=busy.then(()=>infer(bg,960));busy=second.catch(()=>{});
  const found=await second,extra=[];
  for(const b of found){
   if(onArc(b)||b.confidence<70||!/[가-힣0-9A-Za-z]{2}/.test(b.text))continue;
   if(rows.some(a=>overlap(a,b)>.32)||extra.some(a=>overlap(a,b)>.32)){pending.push(b);continue}
   const isCleanPhrase=/[가-힣]{2,}|[A-Za-z]{4,}/.test(b.text);
   if(b.confidence<(isCleanPhrase?78:91)||cells.some(a=>JiniInk.intersect(a,b)>.14*b.w*b.h)){pending.push(b);continue}
   const style=Precise.style(src,c.width,c.height,b);
   const layer=Precise.textLayer({...style,x:b.x,y:b.y,w:b.w,h:b.h,text:b.text});
   layer.needsReview=true;layer.confidence=b.confidence;
   extra.push(b);layers.push(layer)
  }
  if(extra.length){bg=JiniInk.erase(bg,extra,[],audit);more=extra.length}
 }catch{ s.warnings.push('배경 재검사 실패 · 배경만 보기에서 확인') }

 // [v11.1 Node T1] Zoomed-in OCR rescue on remaining crisp text-like `residue` lines (e.g. English labels on gold/dark bg)
 try{
  const rem=JiniInk.plan(bg).filter(a=>a.strokes>=4&&a.w>2.2*a.h&&a.h>=10&&a.h<=c.height*.12&&!cells.some(b=>JiniInk.intersect(b,a)>.14*a.w*a.h)).slice(0,6);
  const rescued=[];
  for(const a of rem){
   if(rows.some(r=>overlap(r,a)>.35)||layers.some(r=>r.type==='text'&&overlap(r,a)>.35))continue;
   const sc=min(4,48/a.h,1600/a.w),rw=round(a.w*sc),rh=round(a.h*sc);
   const sub=Engine.make(rw+44,rh+36),q=sub.getContext('2d');
   q.fillStyle='#fff';q.fillRect(0,0,sub.width,sub.height);
   q.filter=(a.invert?'invert(1) ':'')+'grayscale(1) contrast(175%)';
   q.drawImage(bg,a.x,a.y,a.w,a.h,22,18,rw,rh);
   const rr=await JiniOCR.read(sub,7).catch(()=>[]);
   const txt=rr.map(z=>z.text).join(' ').trim();
   const conf=rr.length?round(rr.reduce((acc,z)=>acc+z.confidence,0)/rr.length):0;
   const cleanN=(txt.match(/[가-힣A-Za-z0-9]/g)||[]).length;
   if(conf>=72&&cleanN>=3&&cleanN>=txt.replace(/\s/g,'').length*.78&&(/[가-힣]{2,}|[A-Za-z]{4,}/.test(txt))){
    const b={x:a.x,y:a.y,w:a.w,h:a.h,text:txt,confidence:conf,prob:1};
    const style=Precise.style(src,c.width,c.height,b);
    const layer=Precise.textLayer({...style,...b});
    layer.needsReview=true;layer.confidence=conf;
    rescued.push(b);layers.push(layer);
   }
  }
  if(rescued.length){bg=JiniInk.erase(bg,rescued,[],audit);more+=rescued.length}
 }catch{}

 const residue=JiniInk.plan(bg).filter(a=>a.strokes>=4&&a.w>2.2*a.h);
 s.layers[0].canvas=bg;s.layers.push(...layers);
 if(audit.plaques)s.warnings.push('밝은 명판 '+audit.plaques+'곳 · 작은 글자와 한자 대조 필요');
 if(audit.bands)s.trace.push('어두운 배경 복원 '+audit.bands+'줄');
 s.trace.push('배경색 검사 '+audit.checked+'줄 · 재복원 '+audit.repaired+'줄 · 이상 픽셀 '+audit.before+' → '+audit.after);
 if(audit.unresolved)s.warnings.push('배경색 불일치 '+audit.unresolved+'곳 · 배경만 보기에서 확인');
 s.plan={cells,reads,pending,residue,more,audit};s.ocr=true;
 s.trace.push('배경 추가 인식 '+more+'개','한국어 AI 글줄 '+rows.length+'개','교차 확인 '+comparisons+'개','잔여 후보 '+residue.length+'곳');
 if(pending.length||residue.length)s.warnings.push('인식 영역에서 누락·잔여 후보 확인');
 if(rows.some(b=>b.disputed))s.warnings.push('판독이 다른 문구 확인');
 s.method='한국어 AI · '+summary(s);return true
}
window.JiniVision={process,stop}
})();
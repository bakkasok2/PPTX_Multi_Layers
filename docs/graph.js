(() => {
'use strict';
async function retry(job,reset){
 try{return await job()}catch(e){await reset(e);return job()}
}
// 원래 그림과 패널을 한 장에 그린 뒤 OCR 글자 획만 복원한다.
function flatten(s){
 const boxes=s.layers.filter(l=>l.type==='text'&&l.text?.trim());
 const canvas=Engine.compose(s,s.layers.filter(l=>!boxes.includes(l)));
 s.layers=[{type:'background',name:'배경 이미지',x:0,y:0,w:s.w,h:s.h,canvas},...boxes];
 return s
}
function gridErase(canvas,rows,cards=[]){
 const w=canvas.width,h=canvas.height,src=canvas.getContext('2d').getImageData(0,0,w,h).data;
 const mask=new Uint8Array(w*h),{max,min,round}=Math;
 for(const b of rows){
  const pad=max(2,min(5,round(b.h*.08))),x0=max(0,Math.floor(b.x)-pad),y0=max(0,Math.floor(b.y)-pad),x1=min(w-1,Math.ceil(b.x+b.w)+pad),y1=min(h-1,Math.ceil(b.y+b.h)+pad);
  if(x1<=x0||y1<=y0)continue;
  // 각 열 위아래의 색을 보간해 그라데이션을 유지한다.
  const color=(x,y,z)=>src[4*(y*w+x)+z];
  for(let x=x0;x<=x1;x++){
   const sample=(y,z)=>[x-2,x-1,x,x+1,x+2].map(i=>color(max(0,min(w-1,i)),y,z)).sort((a,b)=>a-b)[2];
   const a=[0,1,2].map(z=>sample(y0,z)),d=[0,1,2].map(z=>sample(y1,z)-a[z]);
   for(let y=y0;y<=y1;y++){
    const t=(y-y0)/(y1-y0);
    if(a.some((v,z)=>Math.abs(color(x,y,z)-v-t*d[z])>19))mask[y*w+x]=1
   }
  }
 }
 for(const card of cards)for(const i of card.dots)mask[i]=1;
 const filled=PixelOps.heal(src,PixelOps.expand(mask,w,h,1),w,h);
 return PixelOps.canvas(w,h,filled)
}
function erase(c,rows,cards=[]){return JiniInk.erase(c,rows,cards)}
// 밝은 안내판의 네 변을 추정해 글자만 수평으로 읽고 좌표를 되돌린다.
async function tilt(c,src,status){
 const {width:w,height:h}=c,mask=new Uint8Array(w*h),found=[],{min,max,round,abs,floor,ceil}=Math;
 for(let i=0;i<mask.length;i++)mask[i]=Number(src[i*4]>170&&src[i*4+1]>150&&src[i*4+2]>119&&src[i*4]-src[i*4+2]<104);
 PixelOps.components(mask,w,h,w*h*.009,w*h*.25,(b,stack)=>{
  const W=b.r-b.x,H=b.b-b.y;
  if(W<w*.105||H<h*.06||W<H*.94||b.count<W*H*.4||b.x<2||b.y<2||b.r>w-2||b.b>h-2)return;
  const top=new Array(W).fill(h),bt=new Array(W).fill(0),lt=new Array(H).fill(w),rt=new Array(H).fill(0);
  for(let n=0;n<b.count;n++){
   const i=stack[n],x=i%w-b.x,y=floor(i/w)-b.y;
   top[x]=min(top[x],y);bt[x]=max(bt[x],y);lt[y]=min(lt[y],x);rt[y]=max(rt[y],x)
  }
  function fit(a,side=false){
   let n=0,x=0,y=0,xx=0,xy=0;
   for(let i=floor(a.length*(side?.425:.25));i<a.length*(side?.575:.75);i++){n++;x+=i;y+=a[i];xx+=i*i;xy+=i*a[i]}
   const m=(n*xy-x*y)/(n*xx-x*x),v=(y-m*x)/n;
   return [m,v]
  }
  const [m,a]=fit(top),[m2,d]=fit(bt),[k,l]=fit(lt,true),[k2,r]=fit(rt,true);
  if(abs(m)<.035||abs(m)>.36||abs(m-m2)>.05||abs(k-k2)>.27||abs(k)>.92)return;
  const M=(m+m2)/2,K=(k+k2)/2,det=1-M*K;
  const point=(u,v)=>({x:b.x+(u+K*v)/det,y:b.y+(v+M*u)/det});
  const width=(r-l)/det,height=(d-a)/det;
  if(width<70||height<30||b.count<width*height*det*.61)return;
  const p=point(l,a);
  found.push({p,width,height,M,K,det,inside:(x,y)=>{x-=p.x;y-=p.y;const u=(x-K*y)/det,v=(y-M*x)/det;return u>=-3&&u<=width+3&&v>=-3&&v<=height+3}})
 });
 const result=[];
 for(const card of found.slice(0,8)){
  const {p,width,height,M,K,det}=card,W=round(width),H=round(height),lines=[],raw=Engine.make(W,H),ctx=raw.getContext('2d');
  ctx.setTransform(1/det,-M/det,-K/det,1/det,(K*p.y-p.x)/det,(M*p.x-p.y)/det);ctx.drawImage(c,0,0);
  const data=ctx.getImageData(0,0,W,H).data,ink=new Uint8Array(W*H),counts=new Uint32Array(H);
  const dark=(i)=>data[i*4+1]<134&&data[i*4]<195;
  for(let y=round(H*.075);y<H*.925;y++)for(let x=round(W*.058);x<W*.942;x++){
   let i=y*W+x;
   if(dark(i)){ink[i]=1;counts[y]++}
  }
  for(let y=0;y<H;y++)if(counts[y]>W*.014){
   let start=y;while(counts[y+1]>W*.014||counts[y+2]>W*.014)y++;
   const end=y+1,hh=end-start;if(hh<5||hh>H*.54)continue;
   let left=W,right=0,n=0;
   for(let j=start;j<end;j++)for(let i=1;i<W;i++)if(ink[j*W+i]){left=min(left,i);right=max(right,i);n++}
   let ww=right-left+1;
   if(ww<.23*W||ww<hh*1.7||n>ww*hh*.76||n<ww*hh*.06)continue;
   lines.push({left,start,ww,hh})
  }
  if(!lines.length||lines.length>8)continue;
  status('기울어진 글자 보정 중');
  const boxes=[];
  for(const {left,start,ww,hh} of lines){
   const scale=min(5,50/hh),rw=round(ww*scale*(abs(K)>.2?.78:1)),rh=round(hh*scale),crop=Engine.make(rw+50,rh+40),g=crop.getContext('2d');
   g.fillStyle='#fff';g.fillRect(0,0,crop.width,crop.height);g.filter='grayscale(1) contrast(200%)';
   g.drawImage(raw,left-1,start-1,ww+2,hh+2,25,20,rw,rh);
   const rs=await JiniOCR.read(crop,7);
   const text=rs.map(r=>r.text).join(' ').trim(),confidence=rs.length?Math.round(rs.reduce((a,b)=>a+b.confidence,0)/rs.length):0;
   if(!text||confidence<32||!/[가-힣0-9]/.test(text))continue;
   let x=left+ww/2,y=start+hh/2;
   const style=Precise.style(data,W,H,{x:left,y:start,w:ww,h:hh,text});
   boxes.push({x:round(p.x+x+K*y-ww/2),y:round(p.y+y+M*x-hh/2),w:ww,h:hh,text,confidence,...style,rotation:Math.atan(M)*180/Math.PI})
  }
  if(boxes.length===lines.length){
   const dots=[];
   for(const {left,start,ww,hh} of lines)for(let y=Math.max(3,start-5);y<=Math.min(H-4,start+hh+5);y++)for(let x=Math.max(1,left-26);x<=Math.min(W-2,left+ww+26);x++){
    const X=round(p.x+x+K*y),Y=round(p.y+y+M*x);
    if(X>=0&&X<w&&Y>=0&&Y<h&&data[4*(y*W+x)+1]<162)dots.push(Y*w+X)
   }
   result.push({...card,boxes,dots})
  }
 }
 return result
}
function tiltedLayers(card){
 const groups=[];
 for(const b of card.boxes){
  const row=groups.at(-1),prev=row?.at(-1);
  if(prev&&Math.abs(prev.h/b.h-1)<.25&&Math.abs(prev.x+prev.w/2-b.x-b.w/2)<Math.max(b.w,prev.w)*.24&&b.y-prev.y-prev.h<b.h*.9)row.push(b);else groups.push([b])
 }
 return groups.map(lines=>{
  const a=lines[0],end=lines.at(-1),w=Math.max(...lines.map(r=>r.w)),h=end.y+end.h-a.y,x=lines.reduce((z,r)=>z+r.x+r.w/2,0)/lines.length-w/2,y=a.y;
  const rad=a.rotation*Math.PI/180,ww=Math.ceil(w*Math.abs(Math.cos(rad))+h*Math.abs(Math.sin(rad)))+4,hh=Math.ceil(w*Math.abs(Math.sin(rad))+h*Math.abs(Math.cos(rad)))+4;
  const canvas=Engine.make(ww*2,hh*2),g=canvas.getContext('2d');g.translate(ww,hh);g.rotate(rad);
  const text=lines.map(b=>b.text).join('\n'),step=h/lines.length;
  let size=step;
  for(const [j,b] of lines.entries()){
   const l=Precise.textLayer({...b,size:b.size||b.h*1.04,weight:b.weight||700});
   size=Math.min(size,l.format.size);
   g.drawImage(l.canvas,-b.w,2*(b.y-y)-h,2*b.w,2*b.h)
  }
  return {x:x+(w-ww)/2,y:y+(h-hh)/2,w:ww,h:hh,canvas,name:text.slice(0,40),text,type:'text',needsReview:true,tiltBox:{w,h,ww,hh},format:{color:a.color,family:a.family||'JiniSans',size,weight:a.weight||700,align:'center',rotation:a.rotation,baseW:w,baseH:h,lineHeight:step}}
 })
}
async function process(s,ref,options){
 const res=await JiniFlow.process(s,ref,options,readFlat);
 try{
  if(window.PlaqueGraph){
   const n=window.PlaqueGraph.healMetallicPlaquesOnBg(s);
   if(n>0)s.trace?.push('금속 명판 베벨 잠금 복원 '+n+'개');
  }
 }catch(e){console.warn('PlaqueGraph',e)}
 return res
}
async function readFlat(s,{status,ocr,summary,mixed,ai=true,rerun=false}){
 flatten(s);
 s.trace??=[];s.trace.push('글상자 보존');
 if(!ocr||s.layers.length>1&&!mixed)return;
 const c=s.layers[0].canvas;
 status('전체 화면 분석 · 표 경계와 글자 위치 찾기');
 const cells=JiniGrid.plan(c);
 if(ai&&!rerun&&window.JiniVision){
  try{if(await JiniVision.process(s,c,cells,status,summary,tiltedLayers))return}
  catch(e){console.warn('AI OCR',e.message)}
  s.warnings.push('한국어 AI 사용 불가 또는 미검출 · 기본 OCR 사용');
  status('기본 인식으로 전환 중')
 }
 const plans=cells.map(b=>JiniCells.plan(c,b)),layout=JiniRescan.plan(c);
 s.trace.push('표 경계 '+cells.length+'칸','글자 위치 분석');
 const touches=(a,b)=>Math.min(a.x+a.w,b.x+b.w)>Math.max(a.x,b.x)&&Math.min(a.y+a.h,b.y+b.h)>Math.max(a.y,b.y);
 const outside=r=>!cells.some(b=>{
  if(!touches(b,r))return false;
  const overlap=(Math.min(r.x+r.w,b.x+b.w)-Math.max(r.x,b.x))*(Math.min(r.y+r.h,b.y+b.h)-Math.max(r.y,b.y));
  return overlap>.22*Math.min(r.w*r.h,b.w*b.h)
 });

 let rows=await retry(()=>JiniOCR.recognize(c,status),()=>{JiniOCR.stop();status('인식 다시 시작')});
 if(!rows.length)rows=await JiniOCR.read(c,11);
 s.trace.push('전체 글자 인식');
 const src=c.getContext('2d').getImageData(0,0,s.w,s.h).data;
 const reads=await JiniCells.read(c,plans,rows,status);
 const cards=(await tilt(c,src,status).catch(()=>[])).filter(a=>a.boxes.every(outside));
 const extra=await JiniRescan.read(c,layout,[...cells,...rows,...cards.flatMap(b=>b.boxes)],status);
 rows.push(...extra.rows);
 s.plan={cells,reads,pending:[...extra.pending,...reads.filter(a=>!a.text).map(a=>a.cell)],more:extra.rows.length};
 s.trace.push('셀별 판독','누락 영역 재검사');

 const baseRows=rows.filter(outside).filter(r=>!cards.some(b=>b.inside(r.x+r.w/2,r.y+r.h/2))).filter(b=>b.text?.trim()&&b.confidence>=32&&b.w>2&&b.h>3&&b.x>=0&&b.y>=0&&b.x<s.w&&b.y<s.h);
 const arc=await JiniArc.read(c,status).catch(()=>({boxes:[],areas:[],dots:[]}));
 const inArc=b=>arc.areas.some(a=>JiniInk.intersect(a,b)>.22*Math.min(a.w*a.h,b.w*b.h));
 const revised=await JiniInk.recover(c,baseRows.filter(b=>!inArc(b)),[...cells,...arc.areas,...cards.flatMap(a=>a.boxes)],status);
 const selected=revised.rows;
 s.plan.more+=revised.more;s.plan.pending.push(...revised.pending);
 s.trace.push('글줄 대조','곡선 글자 '+arc.boxes.length+'개');
 if(selected.length||cards.length||reads.length||arc.boxes.length){
  const boxes=selected.map(r=>{
   const b={...r,x:Math.round(r.x),y:Math.round(r.y),w:Math.round(r.w),h:Math.round(r.h)};
   return {...Precise.textLayer({...Precise.style(src,s.w,s.h,b),...b}),confidence:b.confidence,needsReview:b.confidence<80}
  });
  status('글자 흔적 복원 및 문단 정리');
  const text=[...JiniParagraph.merge(boxes),...arc.boxes,...cards.flatMap(tiltedLayers),...reads.filter(r=>r.text).map(JiniCells.layer)];
  s.layers[0].canvas=(cells.length?gridErase:erase)(c,selected,[...cards,arc]);JiniCells.clear(s.layers[0].canvas,c,reads);s.layers.push(...text);
  s.trace.push('글자 제거','문단 정리')
 }
 const remaining=()=>JiniInk.plan(s.layers[0].canvas).filter(a=>a.strokes>=4&&a.w>a.h*2.2);
 // 다시 읽은 줄도 글상자를 만든 경우에만 지운다.
 if(remaining().some(a=>outside(a))){
  const clean=s.layers[0].canvas;
  const retryRows=await JiniInk.recover(clean,[],[...cells,...s.layers.slice(1)],status);
  const fresh=retryRows.rows.filter(r=>outside(r)&&r.confidence>=74&&r.strokes>=4&&!s.layers.slice(1).some(b=>JiniInk.intersect(b,r)>.3*Math.min(b.w*b.h,r.w*r.h)));
  if(fresh.length){
   const extraBoxes=fresh.map(r=>({...Precise.textLayer({...Precise.style(src,s.w,s.h,r),...r}),confidence:r.confidence,needsReview:true}));
   s.layers[0].canvas=erase(clean,fresh);
   s.layers.push(...extraBoxes);s.plan.more+=fresh.length;
  }
 }
 s.plan.residue=remaining();
 if(s.plan.residue.length||s.plan.pending.length)s.warnings.push('미인식 후보 확인 · 인식 영역에서 위치 확인 후 영역 인식으로 교정');
 s.trace.push('잔여 후보 '+s.plan.residue.length+'곳');
 s.ocr=true;s.method=summary(s)+(cells.length?" · 표 "+cells.length+"칸":"")
}

async function inspect(slides,render,progress){
 try{
  for(const [i,s] of slides.entries()){
   const found=[];
   for(const [mode,label] of [['bg','배경'],['objects','개체']]){
    if(!s.layers.some(l=>mode==='bg'?l.type==='background':['object','panel'].includes(l.type)))continue;
    progress((i+1)+' / '+slides.length+'장 · '+label+' 잔여 글자 확인 중',(i+(mode==='bg'?0:.5))/slides.length);
    try{
     const c=render(s,mode,'#fff');
     const rows=await retry(()=>JiniOCR.read(c,11),()=>JiniOCR.stop());
     for(const r of rows)if(r.confidence>=65&&r.text.replace(/[^가-힣0-9a-zA-Z]/g,'').length>=2)found.push({...r,label,mode})
    }catch{found.push({label,text:'인식 실패'})}
   }
   s.scan=found
  }
 }finally{await JiniOCR.stop()}
}
async function verify(blob,slides){
 const z=await JSZip.loadAsync(blob,{checkCRC32:true});
 const xml=async path=>{
  const doc=new DOMParser().parseFromString(await z.file(path).async('string'),'application/xml');
  if(doc.querySelector('parsererror'))throw Error('저장된 XML 읽기 실패');
  return doc
 };
 const all=(d,n)=>Array.from(d.getElementsByTagNameNS('*',n));
 if(all(await xml('ppt/presentation.xml'),'sldId').length!==slides.length)throw Error('저장된 슬라이드 수가 다릅니다.');
 for(const [i,s] of slides.entries()){
  const name='slide'+(i+1)+'.xml', doc=await xml('ppt/slides/'+name);
  const refs=await xml('ppt/slides/_rels/'+name+'.rels');
  const live=s.layers.filter(l=>!l.hidden);
  const shapes=Array.from(all(doc,'spTree')[0].children).filter(n=>['sp','pic'].includes(n.localName));
  function fail(){throw Error((i+1)+'장 저장 검증 실패 · 글상자와 그림을 확인해 주세요.')}
  if(shapes.length!==live.length)fail();
  for(const [k,l] of live.entries()){
   const shape=shapes[k],text=l.type==='text'&&l.text?.trim();
   const xf=all(shape,'xfrm')[0],off=all(xf,'off')[0],ext=all(xf,'ext')[0];
   if(!off||!ext||!['x','y'].every(k=>Number.isFinite(parseFloat(off.getAttribute(k))))||!['cx','cy'].every(k=>Number(ext.getAttribute(k))>0))fail();
   if((!!text||l.type==='panel')!==(shape.localName==='sp'))fail();
   const norm=x=>x.replace(/[\u0000-\u001f]/g,'');
   if(text&&norm(all(shape,'t').map(t=>t.textContent).join(''))!==norm(l.text))fail();
   if(shape.localName==='pic'){
    const id=all(shape,'blip')[0].getAttribute('r:embed');
    const target=all(refs,'Relationship').find(r=>r.getAttribute('Id')===id)?.getAttribute('Target');
    if(!target||!z.file(target.replace(/^\.\.\//,'ppt/'))?._data?.uncompressedSize)fail()
   }
  }
 }
 return blob
}
async function write(slides,progress){
 const output=slides.map(s=>({...s,layers:s.layers.map(l=>{
  if(!l.tiltBox)return l;
  const t=l.tiltBox,w=t.w*l.w/t.ww,h=t.h*l.h/t.hh;
  return {...l,x:l.x+(l.w-w)/2,y:l.y+(l.h-h)/2,w,h}
 })}));
 return retry(async()=>verify(await Office.write(output,progress),output),()=>progress(0,slides.length))
}
window.LayerGraph={process,flatten,erase,inspect,write,verify};
})();
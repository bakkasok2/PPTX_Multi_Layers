// 전체 슬라이드 인식 후 남아 있는 획을 원본에서 다시 읽는다.
// 원본을 덮어쓰지 않고 후보 행만 별도의 캔버스에 모아 최대 두 번 인식한다.
(()=>{
'use strict';
const {max,min,round,ceil,floor}=Math;
const area=b=>b.w*b.h;
const inter=(a,b)=>max(0,min(a.x+a.w,b.x+b.w)-max(a.x,b.x))*max(0,min(a.y+a.h,b.y+b.h)-max(a.y,b.y));
const ratio=(a,b)=>inter(a,b)/min(area(a),area(b));
const conf=b=>b.confidence??85;
const valid=b=>b.w>0&&b.h>0&&b.text?.trim();
function extra(src,W,H,rows){
 const {mask,lines}=PixelOps.glyphs(src,W,H,65,null);
 const boxes=lines.map(l=>({x:W,y:H,r:0,b:0,n:0,light:l.c===2}));
 // 기울기 보정된 검출 좌표 대신 원본 획의 실제 경계를 사용한다.
 for(let j=0;j<mask.length;j++){
  const id=mask[j];if(!id)continue;
  const a=boxes[id-1],x=j%W,y=floor(j/W);
  a.x=min(a.x,x);a.r=max(a.r,x+1);a.y=min(a.y,y);a.b=max(a.b,y+1);a.n++;
 }
 const out=[];
 for(const a of boxes){
  a.w=a.r-a.x;a.h=a.b-a.y;
  if(a.w<max(18,a.h*1.45)||a.h<6||a.h>H*.15||a.n<area(a)*.057)continue;
  // 이미 읽힌 낱말 양쪽에 누락된 글자가 있으면 남은 구간만 재검사한다.
  let spans=[[a.x,a.r]];
  for(const r of rows){
   if(conf(r)<58||ratio(a,r)<.38||r.h>a.h*1.6)continue;
   spans=spans.flatMap(([l,u])=>[[l,min(u,r.x)],[max(l,r.x+r.w),u]].filter(([v,w])=>w-v>=max(10,a.h*.8)));
  }
  for(const [l,u] of spans)out.push({x:floor(l),y:a.y,w:ceil(u)-floor(l),h:a.h,light:a.light});
 }
 for(const r of rows)if(conf(r)<58&&r.h>=6&&r.h<H*.14&&r.w>12&&!out.some(a=>ratio(a,r)>.76))out.push({...r});
 return out.sort((a,b)=> Number(b.h<30)-Number(a.h<30)||b.w/b.h-a.w/a.h).slice(0,32)
}
function make(w,h){let c=document.createElement('canvas');c.width=w;c.height=h;return c}
function sheet(src,W,H,boxes,pass){
 const width=2016,limit=1680,tiles=[];
 let left=26,top=22,line=0,right=0;
 for(const a of boxes){
  const px=round(a.h*.2),py=max(1,round(a.h*.115)),x=max(0,floor(a.x-px)),y=max(0,floor(a.y-py)),w=min(W,ceil(a.x+a.w+px))-x,h=min(H,ceil(a.y+a.h+py))-y;
  if(w<=0||h<=0)continue;
  const k=min((pass?61:44)/a.h,(width-56)/w,5),dw=round(w*k),dh=round(h*k);
  if(left+dw>width-22){top+=line+34;line=0;left=26}
  if(top+dh>limit-22)continue;
  tiles.push({x,y,w,h,left,top,dw,dh,a});line=max(line,dh);left+=dw+86;right=max(right,left-58)
 }
 const c=make(max(180,right),top+line+22),g=c.getContext('2d');
 g.fillStyle='white';g.fillRect(0,0,c.width,c.height);g.imageSmoothingQuality='high';
 for(const t of tiles){
  const {x,y,w,h,a}=t,buffer=make(w,h),ctx=buffer.getContext('2d'),im=ctx.createImageData(w,h),d=im.data,hist=new Uint32Array(256);
  for(let v=0,k=0;v<h;v++)for(let u=0;u<w;u++,k+=4){
   const j=4*((v+y)*W+u+x),gray=(77*src[j]+150*src[j+1]+29*src[j+2])>>8;
   d[k]=gray;hist[gray]++
  }
  function quant(frac){let n=frac*w*h;for(let j=0;j<256;j++)if((n-=hist[j])<=0)return j;return 255}
  const lo=quant(.05),hi=quant(.95),mid=quant(.5),light=a.light??(mid<(hi+lo)*.5);
  const bg=light?min(mid,hi-10):max(mid,lo+10),ink=light?hi:lo;
  for(let j=0;j<d.length;j+=4){
   const alpha=(d[j]-bg)/(ink-bg);
   d[j]=d[j+1]=d[j+2]=pass?(alpha>.46?0:255):255-(alpha-.09)*315;
   d[j+3]=255
  }
  ctx.putImageData(im,0,0);
  g.drawImage(buffer,t.left,t.top,t.dw,t.dh)
 }
 return {c,tiles}
}
function mapBack(list,tiles){
 const mapped=[];
 for(const r of list){
  if(!valid(r)||conf(r)<40)continue;
  const t=tiles.find(v=>r.x>=v.left-4&&r.x+r.w<=v.left+v.dw+4&&r.y>=v.top-4&&r.y+r.h<=v.top+v.dh+4);
  if(!t)continue;
  const x=t.x+max(0,floor((r.x-t.left)*t.w/t.dw)),y=t.y+max(0,floor((r.y-t.top)*t.h/t.dh));
  const w=min(t.x+t.w-x,ceil(r.w*t.w/t.dw)),h=min(t.y+t.h-y,ceil(r.h*t.h/t.dh));
  const text=r.text.trim(),count=(text.match(/[가-힣A-Za-z0-9]/g)||[]).length;
  if(!count||count===1&&conf(r)<75||count<text.replace(/\s/g,'').length*.45||w<h*.21*count||w>h*(count+2)*1.6||h<t.a.h*.42)continue;
  mapped.push({x,y,w,h,text,confidence:conf(r),recovered:true});
 }
 return mapped
}
async function retry(canvas,rows,recognize,progress=()=>{}){
 const W=canvas.width,H=canvas.height,src=canvas.getContext('2d').getImageData(0,0,W,H).data;
 let result=rows.filter(valid).map(b=>({...b}));
 let boxes=extra(src,W,H,result);
 for(let pass=0;pass<2&&boxes.length;pass++){
  progress('누락 글자 확대 인식 '+(pass+1)+'차 · '+boxes.length+'곳');
  const {c,tiles}=sheet(src,W,H,boxes,pass);
  if(!tiles.length)break;
  let additions;
  try{
    const lines=[];
    for(const t of tiles){
     const sub=make(t.dw+28,t.dh+24),g=sub.getContext('2d');g.fillStyle='white';g.fillRect(0,0,sub.width,sub.height);
     g.drawImage(c,t.left,t.top,t.dw,t.dh,14,12,t.dw,t.dh);
     let found=await recognize(sub,6);
     for(const r of found)lines.push({...r,x:r.x+t.left-14,y:r.y+t.top-12});
     sub.width=sub.height=1
    }
    additions=mapBack(lines,tiles)
  }
  finally{c.width=c.height=1}
  for(const a of additions.sort((a,b)=>conf(b)-conf(a))){
   const old=result.filter(r=>ratio(a,r)>.23);
   if(old.length){
    if(old.length>1||conf(old[0])>=65||conf(a)<conf(old[0])+9||inter(a,old[0])<area(old[0])*.72||a.text.length<old[0].text.length*.72)continue;
    result.splice(result.indexOf(old[0]),1)
   }
   result.push(a)
  }
  boxes=boxes.filter(b=>!result.some(r=>conf(r)>=55&&inter(r,b)>.65*area(b)));
 }
 return result.sort((a,b)=>a.y-b.y||a.x-b.x)
}
window.JiniRecover=Object.freeze({retry});
})();

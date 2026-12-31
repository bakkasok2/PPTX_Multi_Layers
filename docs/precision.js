(()=>{
'use strict';
const {make}=Engine,{heal,expand,canvas,components,surface,separate,glyphs}=PixelOps;
const {min,max,abs,round,floor,ceil}=Math;
const context=c=>c.getContext('2d',{willReadFrequently:true}), pixels=c=>context(c).getImageData(0,0,c.width,c.height).data;
const light=(p,i)=>(p[i*4]*77+p[i*4+1]*150+p[i*4+2]*29)>>8;
const hex=rgb=>'#'+Array.from(rgb,v=>Math.min(255,Math.max(0,round(v))).toString(16).padStart(2,'0')).join('');
const block=(x,y,w,h,name,type,c)=>({x,y,w,h,name,type,canvas:c});
function panel(x,y,w,h,radius,color,opacity,name='둥근 사각형'){
 let c=make(w,h),g=context(c);g.beginPath();g.roundRect(0,0,w,h,radius);g.fillStyle=color;g.globalAlpha=opacity;g.fill();
 return {...block(x,y,w,h,name,'panel',c),panel:{radius,color,opacity}}
}
function textLayer(t){
 const {text,x,y,w,h}=t,weight=t.weight||600,color=t.color||'#171717',family=t.family||'JiniSans',runs=t.runs||[{text,color,weight}];
 let c=make(w*2,h*2),g=context(c);g.scale(2,2);
 const font=(r,sz)=>{g.font=(r.weight||weight)+' '+sz+'px "'+(family==='JiniSans'?'Malgun Gothic':family==='JiniSerif'?'Batang':family)+'", '+family;g.textBaseline='alphabetic'};
 function metrics(sz){
  let width=0,top=0,bot=0;
  for(let r of runs){font(r,sz);let m=g.measureText(r.text);width+=m.width;top=max(top,m.actualBoundingBoxAscent);bot=max(bot,m.actualBoundingBoxDescent)}
  return {width,top,bot}
 }
 let size=Math.min(t.size||h*.90,h*1.015),ms=metrics(size);
 size*=min(1,w/max(1,ms.width)*1.035,h/max(1,ms.top+ms.bot));
 ms=metrics(size);
 let spacing=t.spacing??max(-.048*size,min(.1*size,(w-ms.width)/max(1,Array.from(text).length-1)));
 let left=(w-ms.width-spacing*(Array.from(text).length-1))/2,base=(h+ms.top-ms.bot)/2;
 for(let r of runs){font(r,size);g.fillStyle=r.color||color;for(let ch of r.text){g.fillText(ch,left,base);left+=g.measureText(ch).width+spacing}}
 return {...block(x,y,w,h,text.slice(0,50),'text',c),text,format:{size,weight,color,family,runs,spacing,baseW:w,baseH:h,align:'center'}}
}
// 긴 직선의 양옆을 비교한다. 사진 질감과 글자의 짧은 획은 제외한다.
function panels(src,w,h){
 const Y=new Uint8Array(w*h);for(let i=0;i<Y.length;i++)Y[i]=light(src,i);
 function lines(vertical){
  const N=vertical?w:h,M=vertical?h:w,A=vertical?1:w,B=vertical?w:1;
  let results=[];
  for(let a=3;a<N-3;a++){
   let first=0,last=-1,count=0,sum=0,dir=0;
   function flush(){
    let len=last-first+1;
    if(len>=M*.075&&count>len*.53&&sum/len>8)results.push({a,first,last,dir,sum,len});
    count=sum=0
   }
   for(let b=1;b<M-1;b++){
    const k=a*A+b*B;let d=Y[k]-Y[k-A],dx=Y[k+A]-Y[k-2*A],d0=Y[k-A]-Y[k-2*A],d1=Y[k+A]-Y[k];
    if(abs(dx)<10||abs(d)<max(4,abs(d0),abs(d1))||d*dx<=0)continue;
    const s=Math.sign(d);
    if(count&&(b-last>max(5,M*.012)||dir!==s&&b-last>2))flush();
    if(!count){first=b;dir=s}
    if(s!==dir)continue;
    last=b;count++;sum+=min(100,abs(dx));
   }
   flush()
  }
  return results.sort((a,b)=>b.sum-a.sum).slice(0,70)
 }
 const vs=lines(true),hs=lines(false),hits=[];
 for(let l of vs)for(let r of vs){
  let W=r.a-l.a;if(W<w*.095||W>w*.95||l.dir===r.dir)continue;
  let lo=max(l.first,r.first),hi=min(l.last,r.last);
  if(hi-lo<h*.055)continue;
  const edge=(dir,top)=>hs.filter(a=>a.dir===dir&&(top?a.a<=lo+4&&a.a>lo-h*.28:a.a>=hi-4&&a.a<hi+h*.28)&&min(r.a,a.last)-max(l.a,a.first)>W*.35&&a.first>=l.a-8&&a.last<=r.a+8).sort((a,b)=>b.sum-a.sum)[0];
  let top=edge(l.dir,true),bottom=edge(-l.dir,false);
  if(!top&&!bottom)continue;
  let rad=min(W*.2,max(4,((top||bottom).first-l.a+r.a-(top||bottom).last)*.5+3));
  let y=top?.a??round(min(l.first,r.first)-rad),end=bottom?.a??round(max(l.last,r.last)+rad);
  if(y<0||end>h||end-y<h*.09||max(l.len,r.len)<(end-y)*.38)continue;
  let H=end-y;rad=min(rad,H*.25);
  let inside=0,count=0;
  for(let j=y+6;j<end-6;j+=5)for(let i=l.a+6;i<r.a-6;i+=5){let v=Y[j*w+i];if(l.dir===1?v>161:v<107)inside++;count++}
  if(inside<count*.54)continue;
  hits.push({x:l.a,y,w:W,h:H,radius:round(rad),color:l.dir===1?'#fffdf9':'#000000',opacity:l.dir===1?.80:.59,score:l.sum+r.sum+(top?.sum||0)+(bottom?.sum||0)})
 }
 let out=[];
 for(let p of hits.sort((a,b)=>b.score-a.score))if(!out.some(q=>max(0,min(q.x+q.w,p.x+p.w)-max(q.x,p.x))*max(0,min(q.y+q.h,p.y+p.h)-max(q.y,p.y))>min(q.w*q.h,p.w*p.h)*.18))out.push(p);
 for(let p of out){
  let {x,y,w:W,h:H}=p,sign=p.color==='#000000'?-1:1;
  function refine(a,sg){
   let best=0,idx=a;
   for(let u=max(3,a-round(W*.125));u<min(w-4,a+round(W*.125));u++){
    let sum=0;
    for(let j=y+round(H*.16);j<y+H*.84;j++){
     let k=j*w+u,d=sg*(Y[k]-Y[k-1]);
     if(d>=6&&d>=abs(Y[k+1]-Y[k])&&d>=abs(Y[k-1]-Y[k-2]))sum+=min(22,d)
    }
    let brightness=0,bs=0;for(let j=y+round(H*.16);j<y+H*.84;j+=5){brightness+=Y[j*w+u+(sg===sign?6:-7)];bs++}
    if((brightness/bs-128)*sign<20)sum*=.09;
    if(out.some(q=>q!==p&&q.color!==p.color&&abs(u-(sg===sign?q.x+q.w:q.x))<5))sum*=.04;
    sum/=1+abs(u-a)/W;
    if(sum>best){best=sum;idx=u}
   }
   return idx
  }
  let x0=refine(x,sign),x1=refine(x+W,-sign);p.x=x0;p.w=x1-x0;
  let best=-1,rad=0;
  for(let r=0;r<min(H/2,p.w/2,round(h*.11));r+=2){
   let sum=0;
   for(let z=0;z<16;z++){
    let angle=(z+.5)*Math.PI/32;
    for(let dx of [-1,1])for(let dy of [-1,1]){
     const val=d=>Y[(dy===-1?y+r:H+y-r-1)*w+(dx===-1?x0+r:x1-r-1)+dy*round(Math.sin(angle)*(r+d))*w+dx*round(Math.cos(angle)*(r+d))];
     sum+=min(45,max(-15,sign*(val(-2)-val(2))))
    }
   }
   if(sum>best){rad=r;best=sum}
  }
  p.radius=rad||round(min(H,W)*.06);
 }
 return out.sort((a,b)=>a.x-b.x);
}
function cleanBase(c,panels,boxes,art=[]){
 const w=c.width,h=c.height,src=pixels(c),out=src.slice(),mask=new Uint8Array(w*h);
 function rect(p,m=0){
  for(let j=max(0,floor(p.y-m));j<min(h,ceil(p.y+p.h+m));j++)mask.fill(1,j*w+max(0,floor(p.x-m)),j*w+min(w,ceil(p.x+p.w+m)))
 }
 for(let p of panels){
  let color=p.color.match(/[0-9a-f]{2}/gi).map(a=>parseInt(a,16)),alpha=p.opacity;
  for(let j=max(0,p.y-2);j<min(h,p.y+p.h+2);j++)for(let i=max(0,p.x-2);i<min(w,p.x+p.w+2);i++){
   let rad=p.radius,xx=max(0,abs(i+.5-p.x-p.w/2)-p.w/2+rad),yy=max(0,abs(j+.5-p.y-p.h/2)-p.h/2+rad);
   let d=Math.hypot(xx,yy)-rad,k=j*w+i;
   if(d>2)continue;
   if(alpha>.94||d>=-3){mask[k]=1;continue}
   for(let z=0;z<3;z++)out[k*4+z]=(src[k*4+z]-alpha*color[z])/(1-alpha);
  }
 }
 for(let p of boxes)rect(p,p.pad??2);
 for(let l of art){
  let a=pixels(l.canvas);
  for(let j=0;j<l.h;j++)for(let i=0;i<l.w;i++)if(a[(j*l.w+i)*4+3]>8)mask[(j+l.y)*w+i+l.x]=1
 }
 let healed=out.slice(),filled=expand(mask,w,h,2);
 // 서로 다른 사진을 맞붙인 배경은 경계 양쪽에서 따로 복원
 let seam=0,best=h*.16;
 for(let x=round(w*.2);x<w*.8;x++){
  let hits=0;for(let y=0;y<h;y+=2)if(abs(light(src,y*w+x)-light(src,y*w+x-1))>55)hits++;
  if(hits>best){best=hits;seam=x}
 }
 for(let [a,b] of seam?[[0,seam],[seam,w]]:[[0,w]]){
  let width=b-a,part=new Uint8ClampedArray(width*h*4),cut=new Uint8Array(width*h);
  for(let j=0;j<h;j++){let k=j*w+a;part.set(out.subarray(k*4,(k+width)*4),j*width*4);cut.set(filled.subarray(k,k+width),j*width)}
  let result=heal(part,cut,width,h);
  for(let j=0;j<h;j++)healed.set(result.subarray(j*width*4,(j+1)*width*4),(j*w+a)*4)
 }
 return block(0,0,w,h,'배경','background',canvas(w,h,healed))
}
// 문자와 인접 배경을 따로 표집한다. 갈색 카드 위의 검정, 붉은 카드 위의 노랑처럼
// 화면 전체 밝기만으로 극성을 알 수 없는 경우에도 두 집단 간의 거리를 비교한다.
const sampleFont=make(1,1), probe=context(sampleFont);
function style(src,w,h,b){
 const x=max(0,floor(b.x)),y=max(0,floor(b.y)),R=min(w,ceil(b.x+b.w)),B=min(h,ceil(b.y+b.h));
 const W=R-x,H=B-y,text=String(b.text||'').trim();
 const fallback={color:'#171717',family:'JiniSans',weight:400,size:max(1,b.h)};
 if(W<1||H<1)return fallback;
 const hist=new Uint32Array(256),edge=new Uint32Array(256);
 let count=0;
 for(let j=max(0,y-2);j<min(h,B+2);j++)for(let i=max(0,x-2);i<min(w,R+2);i++){
  const v=light(src,j*w+i);
  if(i>=x&&j>=y&&i<R&&j<B)hist[v]++;else{edge[v]++;count++}
 }
 const q=(a,n)=>{let t=0;for(let i=0;i<256;i++){t+=a[i];if(t>n)return i}return 255};
 const bg=count?q(edge,count*.5):q(hist,W*H*.5);
 const lo=q(hist,W*H*.026),hi=q(hist,W*H*.974),dark=bg-lo>=hi-bg;
 const fg=dark?lo:hi,contrast=max(1,abs(bg-fg));
 const alpha=new Float32Array(W*H),sum=[0,0,0];
 let total=0,left=W,right=0,top=H,bottom=0;
 for(let j=0,k=0;j<H;j++)for(let i=0;i<W;i++,k++){
  const pos=(j+y)*w+x+i;
  let v=(light(src,pos)-bg)*(dark?-1:1)/contrast;
  alpha[k]=max(0,min(1,(v-.13)/.87));
  if(v>.48){left=min(left,i);right=max(right,i+1);top=min(top,j);bottom=max(bottom,j+1)}
  if(v>.93&&v<1.23){for(let a=0;a<3;a++)sum[a]+=src[pos*4+a];total++}
 }
 const width=right-left,height=bottom-top;
 if(total)fallback.color=hex(sum.map(v=>v/total));
 if(!text||contrast<15||height<5||width<3||text.length>170)return fallback;
 // 네 가지 한글 글꼴/굵기 후보를 같은 잉크 영역에 맞춰 획의 분포와 농도를 비교한다.
 const rows=min(32,height),cols=min(420,width),target=new Float32Array(rows*cols);
 let coverage=0;
 for(let j=top;j<bottom;j++)for(let i=left;i<right;i++){
  const v=alpha[j*W+i];coverage+=v;
  target[floor((j-top)*rows/height)*cols+floor((i-left)*cols/width)]+=v*rows*cols/(height*width)
 }
 coverage/=height*width;
 let best=Infinity,result=fallback;
 for(const family of ['JiniSans','JiniSerif'])for(const weight of [400,700]){
  const face=family==='JiniSans'?'"Malgun Gothic", JiniSans':'"Batang", JiniSerif';
  const font=weight+' 48px '+face;
  probe.font=font;
  const m=probe.measureText(text),inkH=m.actualBoundingBoxAscent+m.actualBoundingBoxDescent,inkW=m.actualBoundingBoxLeft+m.actualBoundingBoxRight;
  if(!(inkH>0&&inkW>0))continue;
  sampleFont.width=cols;sampleFont.height=rows;
  probe.font=font;probe.scale(cols/inkW,rows/inkH);
  probe.fillText(text,m.actualBoundingBoxLeft,m.actualBoundingBoxAscent);
  const pix=probe.getImageData(0,0,cols,rows).data;
  let mass=0,loss=0;
  for(let i=0;i<target.length;i++){
   const v=pix[i*4+3]/255;mass+=v;loss+=abs(v-min(1,target[i]))
  }
  const ratio=width/height*inkH/inkW;
  const score=loss/target.length+abs(mass/target.length-coverage)*.65+min(.5,abs(1-ratio))*.26+(family==='JiniSerif'?.024:0);
  if(score<best){
   best=score;
   result={color:fallback.color,family,weight,size:min(48*height/inkH,48*width/inkW*1.065,height*1.5)}
  }
 }
 return result
}
function figures(src,w,h,cards){
 const result=[];
 for(let p of cards){
  let bright=p.color!=='#000000',m=new Uint8Array(w*h),pad=round(p.radius*.3)+2;
  for(let j=p.y+pad;j<p.y+p.h-pad;j++)for(let i=p.x+pad;i<p.x+p.w-pad;i++){
   let k=j*w+i;
   let lum=light(src,k),s=k*4,sat=max(src[s],src[s+1],src[s+2])-min(src[s],src[s+1],src[s+2]);
   if(bright?(lum<155||sat>53&&lum<202):lum>155)m[k]=1
  }
  const groups=new Uint16Array(w*h);let n=0;
  components(expand(m,w,h,1),w,h,round(w*h*.00016),w*h,(a,arr)=>{
    if((a.r-a.x)*(a.b-a.y)<w*h*.00065||a.b-a.y<h*.028)return;
    n++;for(let z=0;z<a.count;z++)if(m[arr[z]])groups[arr[z]]=n
  });
  if(n)result.push(...separate(src,heal(src,expand(groups,w,h,2),w,h),groups,w,h,'object',true))
 }
 return result
}
// OCR 상자마다 양 끝의 번짐과 아래쪽 맞춤법 밑줄도 복원한다.
// 기울어진 상자는 회전 전후의 범위를 합치고, 화면 밖으로 나가지 않게 자른다.
function inkBounds(b,w,h){
 const angle=Number(b.rotation??b.angle??0)*Math.PI/180;
 const co=abs(Math.cos(angle)),si=abs(Math.sin(angle));
 const bleed=min(8,max(1,ceil(.08*b.h))),below=min(12,max(4,ceil(.28*b.h)));
 const dx=ceil(max(0,(b.w*co+b.h*si-b.w)/2)+bleed+si*below);
 const dy=ceil(max(0,(b.w*si+b.h*co-b.h)/2)+bleed);
 const x=max(0,floor(b.x-dx)),y=max(0,floor(b.y-dy));
 const right=min(w,ceil(b.x+b.w+dx)),bottom=min(h,ceil(b.y+b.h+dy+below));
 return {x,y,w:right-x,h:bottom-y,pad:0}
}
function removeInk(c,boxes){
 if(!boxes.length)return c;
 const bounds=boxes.map(b=>inkBounds(b,c.width,c.height)).filter(b=>b.w>0&&b.h>0);
 return cleanBase(c,[],bounds).canvas
}
async function split(s,rows,extra){
 const w=s.w,h=s.h,c=s.original,src=pixels(c);
 const boxes=rows.filter(b=>b.text&&b.w>2&&b.h>2&&b.x<w&&b.y<h&&b.x+b.w>0&&b.y+b.h>0&&(b.confidence==null||b.confidence>=32)).map(b=>({...b,x:round(b.x),y:round(b.y),w:round(b.w),h:round(b.h)}));
 let text=boxes.map(b=>{
  const t={...style(src,w,h,b),...b};
  if(!t.runs&&b.w>w*.25&&b.text.length>4){
   const half=floor(b.w/2),left=style(src,w,h,{...b,w:half}),right=style(src,w,h,{...b,x:b.x+half,w:half});
   if(abs(parseInt(left.color.slice(1,3),16)-parseInt(right.color.slice(1,3),16))>124){
    let seam=0,best=b.h*.43;
    for(let x=b.x+floor(b.w*.12);x<b.x+b.w*.88;x++){
     let votes=0;for(let y=b.y;y<b.y+b.h;y++)if(abs(light(src,y*w+x)-light(src,y*w+x-1))>56)votes++;
     if(votes>best){best=votes;seam=x}
    }
    if(seam){let z=round((seam-b.x)/b.w*b.text.length);t.runs=[{text:b.text.slice(0,z),color:left.color},{text:b.text.slice(z),color:right.color}]}
   }
  }
  return {...textLayer(t),confidence:b.confidence,needsReview:b.confidence<72||/[가-힣][A-Za-z]{2}|[A-Za-z]{2}[가-힣]/.test(b.text)}
 });
 // 글꼴과 색 추정은 여기까지 원본에서 수행한다. 이후 원본 픽셀을
 // 그림이나 배경으로 재사용하지 않고 글자를 지운 별도 캔버스만 전달한다.
 const erased=removeInk(c,[...boxes,...(extra?.erase||[])]);
 let clean=erased,cleanPixels=pixels(clean),objects=extra?.art||[];
 const cards=extra?.panels||panels(cleanPixels,w,h),plane=surface(cleanPixels,w,h);
 if(!extra&&cards.length){
  const missed=glyphs(cleanPixels,w,h,35,null);
  const ids=missed.mask,mask=expand(ids,w,h,1);
  const additions=separate(cleanPixels,heal(cleanPixels,mask,w,h),mask,w,h,'text',true);
  const pending=[];
  for(let l of additions){
   if(l.w<l.h*1.35||l.h>h*.15||l.h<4)continue;
   l.needsReview=true;pending.push(l)
  }
  if(pending.length){
   text.push(...pending);
   // 미인식 후보는 글자 획의 투명도 마스크만 사용해 주변 사진을 보존한다.
   clean=cleanBase(erased,[],[],pending).canvas;cleanPixels=pixels(clean)
  }
  objects=figures(cleanPixels,w,h,cards);
 }
 if(!cards.length&&!extra){
  const prev=await window.segment(clean,{threshold:35});
  const rest=prev.filter(l=>l.type==='text');
  for(const l of rest)l.needsReview=true;
  if(plane)return [...prev,...text];
  // 사진 배경에서는 경계가 불명확한 조각을 분리하지 않는다.
  objects=prev.filter(l=>l.type==='object'&&l.w*l.h<w*h*.14&&l.w*l.h>w*h*.003&&l.w>w*.04&&l.h>h*.05&&isolated(l,cleanPixels,w,h));
  text.push(...rest);
  if(rest.length)clean=cleanBase(clean,[],[],rest).canvas
 }
 const bg=cleanBase(clean,cards,[],objects);
 return [bg,...cards.map((p,i)=>panel(p.x,p.y,p.w,p.h,p.radius,p.color,p.opacity,'본문 패널 '+(i+1))),...objects,...text]
}
function isolated(l,src,w,h){
 const buf=pixels(l.canvas),W=l.canvas.width;let ok=0,all=0;
 for(let j=0;j<l.h;j+=2)for(let i=0;i<l.w;i+=2){
  let k=j*W+i;if(buf[k*4+3]<120)continue;
  for(let [a,b] of [[-2,0],[2,0],[0,2],[0,-2]]){
   if(buf[(k+a+b*W)*4+3]>100)continue;
   let q=(j+l.y)*w+i+l.x;
   all++;if(abs(light(src,q)-light(src,q+a+b*w))>24)ok++
  }
 }
 return all>18&&ok/all>.52
}
window.Precise={panels,panel,textLayer,split,cleanBase,style,removeInk};
})();

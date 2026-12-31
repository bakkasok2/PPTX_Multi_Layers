(()=>{
'use strict';
const {min,max,round,abs,sin,cos,ceil,PI}=Math;
// 여러 동심원의 중심을 탐색한다. 서로 떨어진 방사상 경계가 여러 각도에서 관측돼야 한다.
function center(g,w,h){
 const step=max(2,round(h/150)),rmin=round(h*.1),rmax=round(h*.477),unit=[];
 for(let a=0;a<56;a++)unit.push([cos(a*PI/28),sin(a*PI/28)]);
 const samples=[];
 for(let r=rmin;r<rmax;r+=step)samples.push(unit.map(([x,y])=>round(x*r)+round(y*r)*w));
 let best={score:0};
 function vote(x,y){
  const j=x+y*w,score=[];
  for(let r=1;r<samples.length;r++){
   let v=0,m=samples[r],u=samples[r-1];
   for(let k=0;k<m.length;k++)v+=min(45,abs(g[j+m[k]]-g[j+u[k]])||0);
   score.push(v/m.length)
  }
  let q=0;
  for(let t=0;t<6;t++){
   const val=max(...score),r=score.indexOf(val);q+=val;
   score.fill(0,max(0,r-2),r+3)
  }
  if(q>best.score)best={x,y,score:q}
 }
 const stride=round(step*2);
 for(let y=round(h*.31);y<h*.68;y+=stride)for(let x=round(w*.24);x<w*.76;x+=stride)vote(x,y);
 if(best.score>76){
  const {x,y}=best;
  for(let i=x-stride;i<=x+stride;i+=2)for(let j=y-stride;j<=y+stride;j+=2)vote(i,j)
 }
 return best
}

async function read(c,status=()=>{},corrections=[],recognize=null){
 const w=c.width,h=c.height,src=c.getContext('2d').getImageData(0,0,w,h).data,g=new Uint8Array(w*h),out={boxes:[],areas:[],dots:[]};
 for(let i=0;i<g.length;i++)g[i]=src[i*4+1];
 if(h<200||w<h*.8)return out;
 const o=center(g,w,h);
 if(o.score<148)return out;
 status('원형 안내 문구 펼쳐 읽기');
 let rowIndex=0;
 for(const sign of [-1,1]){
  const at=(r,a)=>round(o.y+sign*r*cos(a))*w+round(o.x+r*sin(a));
  const R=round(h*.39),hist=new Array(R).fill(0);
  for(let r=round(h*.168);r<R;r++){
   for(let i=-r;i<=r;i++)if(g[at(r,i/r)]<72)hist[r]++
  }
  const bands=[];
  for(let i=0;i<R;i++)if(hist[i]>=max(5,i*.038)){
   let a=i,b=i;
   while(i<R&&i<=b+2){if(hist[i]>=max(5,i*.038))b=i;i++}
   if(b-a>=h*.009&&b-a<h*.047)bands.push([a,b])
  }

  if(sign<0)bands.reverse();
  for(const [lo,hi] of bands){
   const r=round((lo+hi)/2),half=round(r*1.04),H=hi-lo+1;
   let left=0,right=0,hit=0;
   function dark(x,y){const i=at(y,x/r);return g[i]<90&&src[4*i]<122}
   function count(x){let n=0;for(let y=lo;y<=hi;y++)n+=dark(x,y);return n}
   for(const d of [-1,1]){
    let end=0;
    for(let j=0;j<=half&&j-end<H*1.2;j++){
     const cnt=count(j*d);
     if(cnt>0&&cnt<H*.96){end=j;hit++}
    }
    if(d<0)left=end;else right=end
   }
   const W=left+right+1;
   if(W<3*H||hit<W*.41||min(left,right)<W*.25)continue;
   const scale=W>240?3:min(5,ceil(50/H)),pad=3,C=Engine.make(W*scale+48,(H+pad*2)*scale+32),ctx=C.getContext('2d');
   ctx.fillStyle='#fff';ctx.fillRect(0,0,C.width,C.height);
   const im=ctx.getImageData(0,0,C.width,C.height);
   for(let y=0;y<(H+2*pad)*scale;y++){
    const R=(sign>0?lo-pad:hi+pad)-sign*(.5-(y+.5)/scale);
    for(let x=0;x<W*scale;x++){
     const a=((x+.5)/scale-left-.5)/r,u=o.x+R*sin(a),v=o.y+sign*R*cos(a),j=Math.floor(u)+Math.floor(v)*w,s=u%1,t=v%1;
     const gray=(g[j]*(1-s)+g[j+1]*s)*(1-t)+(g[j+w]*(1-s)+g[j+w+1]*s)*t;
     const k=4*((16+y)*C.width+24+x);im.data[k]=im.data[k+1]=im.data[k+2]=W>240?(gray-15)*1.45:(gray-42)*1.98;
    }
   }
   ctx.putImageData(im,0,0);
   const given=corrections?.[rowIndex];
   let rows=given?[{text:given,confidence:100}]:[];
   if(!given&&recognize){
    const flat=Engine.make(W*scale+scale*4,(H+2*pad)*scale);
    flat.getContext('2d').drawImage(C,scale*2-24,-16);
    rows=await recognize(flat);
   }
   if(!rows[0]?.text||rows[0].confidence<65)rows=await JiniOCR.read(C,7);
   const text=rows.map(l=>l.text).join(' ').trim();

   const confidence=rows.reduce((a,l)=>a+l.confidence,0)/max(1,rows.length);
   if(!text||confidence<42||!/[가-힣0-9]{2}/.test(text))continue;
   // 고리 사이의 음영을 잘못 지우지 않도록 글자 띠의 양쪽에 밝은 여백이 있는지 확인한다.
   let clear=0,total=0;
   for(let x=-left;x<=right;x++){
    if(!dark(x,lo-4)&&!dark(x,hi+4))clear++;
    total++
   }
   if(clear<total*.60)continue;
   const points=[];
   for(let x=-left-3;x<=right+3;x++)for(let y=lo-3;y<=hi+3;y++){
    const i=at(y,x/r);
    if(i>0&&i<w*h&&g[i]<117)points.push(i);
   }
   if(points.length<W*H*.08||points.length>W*H*.61)continue;
   rowIndex++;
   for(const i of points)out.dots.push(i);
   // 원호를 짧은 접선 구간으로 나눠 파워포인트 기본 회전 글상자로 저장한다.
   const line={r,H,W,left,o,sign,text,confidence};
   const result=layout(line);
   out.areas.push(...result.areas);
   out.boxes.push(...result.boxes);
  }
 }
 return out
}
function layout(line){
 const {r,H,W,left,o,sign,text,confidence}=line,out={areas:[],boxes:[]};
   const runs=[],limit=text.length<=6?text.length:max(4,round(Math.sqrt(r*H*1.3)*text.length/W));
   let start=0;
   while(start<text.length){
    let end=min(text.length,start+limit);
    if(end<text.length){
     const gap=text.lastIndexOf(' ',end);
     if(gap>start+limit*.52)end=gap+1;
    }
    if(end<text.length&&/[0-9,]/.test(text[end-1])&&/[0-9]/.test(text[end]))while(end<text.length&&/[0-9,]/.test(text[end]))end++;
    if(end<=start)end=start+1;
    runs.push(text.slice(start,end));start=end
   }
   const c0=Engine.make(1,1).getContext('2d');c0.font='20px JiniSans';
   const measure=t=>c0.measureText(t).width;
   const factor=W/measure(text);
   let p=-left;
   for(const segment of runs){
    const len=measure(segment)*factor,value=segment.trim(),width=max(3,measure(value)*factor);
    const angle=(p+measure(segment.slice(0,segment.length-segment.trimStart().length))*factor+width/2)/r;
    p+=len;if(!value)continue;
    const x=o.x+r*sin(angle),y=o.y+sign*r*cos(angle),rad=-sign*angle;
    const ww=ceil(width*abs(cos(rad))+H*abs(sin(rad)))+2,hh=ceil(width*abs(sin(rad))+H*abs(cos(rad)))+2;
    const l=Precise.textLayer({text:value,x:0,y:0,w:width,h:H,size:H,weight:W/H<15?700:500,color:'#291409'});
    const canvas=Engine.make(ww*2,hh*2),ctx=canvas.getContext('2d');
    ctx.translate(ww,hh);ctx.rotate(rad);ctx.drawImage(l.canvas,-width,-H,2*width,2*H);
    const area={x:x-ww/2,y:y-hh/2,w:ww,h:hh};
    out.areas.push(area);
    out.boxes.push({...l,arcLine:line,...area,canvas,confidence,needsReview:true,tiltBox:{w:width,h:H,ww,hh},format:{...l.format,rotation:rad*180/PI}})
   }
 return out
}
window.JiniArc=Object.freeze({read,layout});
})();
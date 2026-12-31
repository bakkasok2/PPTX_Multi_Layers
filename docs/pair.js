(()=>{
const make=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
const ctx=c=>c.getContext('2d',{willReadFrequently:true});
function compose(s,layers=s.layers){let c=make(s.w,s.h),g=ctx(c);for(const l of layers)if(!l.hidden)g.drawImage(l.canvas,l.x,l.y,l.w,l.h);return c}
function error(a,b){const w=a.width,h=a.height,d=ctx(a).getImageData(0,0,w,h).data,e=ctx(b).getImageData(0,0,w,h).data;let sum=0;for(let k=0;k<d.length;k+=4)sum+=Math.abs(d[k]-e[k])+Math.abs(d[k+1]-e[k+1])+Math.abs(d[k+2]-e[k+2]);return sum/(w*h*3)}
function match(s,ref){
 let sx=s.w/ref.w,sy=s.h/ref.h;if(Math.abs(sx/sy-1)>.055)throw Error('원본과 참고본의 슬라이드 비율이 다릅니다.');
 let ls=ref.layers.map(l=>({...l,x:Math.round(l.x*sx),y:Math.round(l.y*sy),w:Math.round(l.w*sx),h:Math.round(l.h*sy)}));
 let base=compose(s,ls.filter(l=>l.type!=='text')),a=ctx(s.original).getImageData(0,0,s.w,s.h).data,b=ctx(base).getImageData(0,0,s.w,s.h).data;
 const used=new Uint8Array(s.w*s.h);
 // 참고본의 회전 좌표에서 원본의 실제 글자 픽셀을 추출한다. 참고본의 오탈자는 전사하지 않는다.
 let out=ls.filter(l=>l.type!=='text'),no=0;
 for(const l of ls.filter(l=>l.type==='text')){
  if(!l.box){out.push(l);continue}
  let {x,y,w,h,rotation}=l.box,angle=rotation*Math.PI/180,u=Math.cos(angle),v=Math.sin(angle),cx=(x+w/2)*sx,cy=(y+h/2)*sy;
  w*=sx;h*=sy;
  const pw=Math.abs(u)*w+Math.abs(v)*h,ph=Math.abs(v)*w+Math.abs(u)*h,margin=Math.min(13,4+h*.14),x0=Math.max(0,Math.floor(cx-pw/2-margin)),y0=Math.max(0,Math.floor(cy-ph/2-margin)),x1=Math.min(s.w,Math.ceil(cx+pw/2+margin)),y1=Math.min(s.h,Math.ceil(cy+ph/2+margin));
  let W=x1-x0,H=y1-y0;if(W<=0||H<=0)continue;
  let c=make(W,H),g=ctx(c),im=g.createImageData(W,H),dest=im.data;
  let L=W,T=H,R=-1,B=-1;
  let count=0,diff=new Float32Array(W*H),hist=new Uint32Array(511),ink=0,fixed=0;
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
   const X=x0+i-cx,Y=y0+j-cy;
   if(Math.abs(u*X+v*Y)>w/2+margin||Math.abs(-v*X+u*Y)>h/2+margin)continue;
   let p=(y0+j)*s.w+x0+i;if(used[p])continue;
   let k=p*4,t=(a[k]-b[k])*.26+(a[k+1]-b[k+1])*.64+(a[k+2]-b[k+2])*.1;
   if(Math.abs(u*X+v*Y)<=w*.48&&Math.abs(-v*X+u*Y)<=h*.46&&a[k+1]<95){
    ink++;if(b[k+1]<105&&Math.abs(t)<52)fixed++;
   }
   diff[j*W+i]=t;hist[Math.round(t)+255]++;count++;
  }
  let q=f=>{let n=count*f;for(let i=0;i<511;i++)if((n-=hist[i])<=0)return i-255;return 0};
  let med=q(.5),lo=med-q(.025),hi=q(.975)-med,sgn=hi>lo?1:-1,peak=Math.max(lo,hi),noise=Math.max(5,Math.min(27,(q(.65)-q(.35))*1.35));
  // 일부 파일에는 원본에 이미 인쇄된 표찰 위에 별도의 글상자가 겹쳐 있다.
  // 가장 위의 해당 그림에서만 글씨를 떼고 원래 알파 경계를 유지한다.
  if(window.JiniCut&&fixed>10&&fixed>ink*.63&&ink>w*h*.045&&ink<w*h*.65){
   let cut=false;
   for(let j=out.length-1;j>=0;j--){
    const obj=out[j];if(obj.type==='text'||cx<obj.x||cy<obj.y||cx>=obj.x+obj.w||cy>=obj.y+obj.h)continue;
    const source=obj.canvas, tw=source.width/obj.w,th=source.height/obj.h,
     points=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([dx,dy])=>({x:(cx-obj.x+u*dx*w*.5-v*dy*h*.49)*tw,y:(cy-obj.y+v*dx*w*.5+u*dy*h*.49)*th}));
    if(ctx(source).getImageData((cx-obj.x)*tw,(cy-obj.y)*th,1,1).data[3]<240)continue;
    try{
     const r=window.JiniCut(source,points,'text'),z=r.layer,alpha=ctx(z.canvas).getImageData(0,0,z.w,z.h).data;
     let strong=0;for(let i=3;i<alpha.length;i+=4)if(alpha[i]>130)strong++;
     if(strong<w*h*tw*th*.02||strong>w*h*tw*th*.67)break;
     obj.canvas=r.canvas;
     out.push({...z,x:obj.x+Math.round(z.x/tw),y:obj.y+Math.round(z.y/th),w:Math.max(1,Math.round(z.w/tw)),h:Math.max(1,Math.round(z.h/th)),name:'원본 글자 '+(++no)});
     cut=true;
    }catch{}
    break;
   }
   if(cut)continue;
  }
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
   let t=diff[j*W+i],strength=(t-med)*sgn;if(!t||strength<noise)continue;
   let max=strength;
   for(let dy=-1;dy<2;dy++)for(let dx=-1;dx<2;dx++){let val=diff[(j+dy)*W+i+dx];if(val)max=Math.max(max,(val-med)*sgn)}
   if(max<Math.max(13,peak*.24))continue;
   let p=(y0+j)*s.w+x0+i,k=p*4,d=(j*W+i)*4;
   let alpha=Math.min(1,Math.max(.035,strength/Math.max(25,peak*.91)));
   for(let z=0;z<3;z++)alpha=Math.max(alpha,a[k+z]>b[k+z]?(a[k+z]-b[k+z])/(255-b[k+z]):(b[k+z]-a[k+z])/(b[k+z]||1));
   for(let z=0;z<3;z++)dest[d+z]=b[k+z]+(a[k+z]-b[k+z])/alpha;
   dest[d+3]=alpha*255;used[p]=1;L=Math.min(L,i);T=Math.min(T,j);R=Math.max(R,i);B=Math.max(B,j);
  }
  no++;
  if(R<L||peak<16){out.push(l);continue}
  g.putImageData(im,0,0);let tight=make(R-L+1,B-T+1);ctx(tight).drawImage(c,-L,-T);
  out.push({canvas:tight,x:x0+L,y:y0+T,w:tight.width,h:tight.height,type:'text',name:'원본 글자 '+no});
 }
 // 참조 글상자의 높이 오류나 누락을 보완한다. 밝은 바탕에 남은 고대비 획을
 // 넓이와 밀도로 검사하고, 이웃한 획만 묶어 색이 번지지 않게 역합성한다.
 if(no){
  const W=s.w,H=s.h,grid=Math.max(8,Math.round(W/104)),cols=Math.ceil(W/grid),rows=Math.ceil(H/grid),cells=new Uint16Array(cols*rows);
  const light=(d,k)=>.26*d[k]+.64*d[k+1]+.1*d[k+2];
  let dark=new Float32Array(W*H);
  for(let i=0;i<dark.length;i++){
   if(used[i])continue;
   const k=4*i,fg=light(a,k),bg=light(b,k),d=bg-fg;
   dark[i]=d;
   if(d>80&&fg<143&&bg>129)cells[Math.floor(i%W/grid)+Math.floor(i/W/grid)*cols]++;
  }
  const min=Math.max(5,grid*grid*.039);
  for(let p=0;p<cells.length;p++){
   if(cells[p]<min)continue;
   const queue=[p];let total=0,x0=W,y0=H,x1=0,y1=0;
   total+=cells[p];cells[p]=0;
   for(let n=0;n<queue.length;n++){
    let t=queue[n],X=t%cols,Y=Math.floor(t/cols);
    x0=Math.min(x0,X*grid);x1=Math.max(x1,(X+1)*grid);
    y0=Math.min(y0,Y*grid);y1=Math.max(y1,(Y+1)*grid);
    for(let yy=-1;yy<=1;yy++)for(let xx=-1;xx<=1;xx++){
     let z=t+xx+yy*cols;
     if(X+xx<0||X+xx>=cols||!(cells[z]>=min))continue;
     total+=cells[z];cells[z]=0;queue.push(z);
    }
   }
   if(queue.length<2||total<min*3||total>grid*grid*queue.length*.68)continue;
   x0=Math.max(0,x0-5);x1=Math.min(W,x1+5);y0=Math.max(0,y0-5);y1=Math.min(H,y1+5);
   const w=x1-x0,h=y1-y0,c=make(w,h),g=ctx(c),im=g.createImageData(w,h),d=im.data;
   let l=w,r=-1,t=h,bottom=-1;
   for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=(y0+y)*W+x0+x,k=i*4,str=dark[i];
    if(used[i]||str<12)continue;
    let mx=str;
    if(mx<73)for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){let n=dark[i+dy*W+dx];if(n>mx)mx=n}
    if(mx<73)continue;
    const z=4*(y*w+x);
    let alpha=Math.min(1,str/Math.max(90,light(b,k)-35));
    for(let m=0;m<3;m++)alpha=Math.max(alpha,a[k+m]>b[k+m]?(a[k+m]-b[k+m])/(255-b[k+m]):(b[k+m]-a[k+m])/(b[k+m]||1));
    for(let m=0;m<3;m++)d[z+m]=b[k+m]+(a[k+m]-b[k+m])/alpha;
    d[z+3]=alpha*255;used[i]=1;l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);bottom=Math.max(bottom,y);
   }
   if(r<l)continue;
   let tight=make(r-l+1,bottom-t+1);ctx(tight).putImageData(im,-l,-t);
   out.push({canvas:tight,name:'원본 글자 '+(++no),x:x0+l,y:y0+t,w:tight.width,h:tight.height,type:'text'});
  }
 }
 const score=error(s.original,compose(s,out));if(score>48)throw Error('참고본의 그림이 원본과 다릅니다. 같은 자료의 분리본을 선택하세요.');
 return out;
}
async function auto(s,threshold=35,progress=()=>{}){
 let best,delta=Infinity,tries=0;
 for(const t of [threshold,Math.max(0,threshold-20),Math.min(100,threshold+25)]){
  progress(++tries);
  const layers=await window.segment(s.original,{threshold:t});
  if(!layers?.length)continue;
  const d=error(s.original,compose(s,layers));
  if(!best||d<delta){delta=d;best=layers}
  if(delta<.55&&layers.length>1)break;
 }
 if(!best)throw Error('분리하지 못했습니다. 원본을 다시 확인해 주세요.');
 return {layers:best,tries,delta};
}
window.Engine={make,compose,error,match,auto};
})();

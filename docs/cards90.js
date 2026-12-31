// 사진 속 판의 네 변을 각각 추정한다. 내부 문구나 밝기 차이로 생긴 구멍은 마스크에 남기지 않는다.
(()=>{
 'use strict';
 const {min,max,abs,round,floor,ceil}=Math;
 function fit(samples,portion){
  const start=floor(samples.length*(.5-portion/2)),end=samples.length-start;
  let m=0,b=0;
  for(let pass=0;pass<3;pass++){
   let x=0,y=0,xx=0,xy=0,n=0;
   for(let i=start;i<end;i++){
    const v=samples[i];
    if(pass&&abs(v-m*i-b)>max(2,samples.length*.012/pass))continue;
    x+=i;y+=v;xx+=i*i;xy+=i*v;n++;
   }
   if(n<(end-start)*.75||n<5)return null;
   m=(xy*n-x*y)/(xx*n-x*x);b=(y-m*x)/n;
  }
  return {m,b};
 }
 function detect(c){
  const w=c.width,h=c.height,n=w*h,out=new Uint32Array(n),mask=new Uint8Array(n);
  const data=c.getContext('2d').getImageData(0,0,w,h).data;
  for(let i=0,j=0;i<n;i++,j+=4)mask[i]=data[j]>170&&data[j+1]>150&&data[j+2]>119&&data[j]-data[j+2]<104;
  let id=0;
  PixelOps.components(mask,w,h,n*.007,n*.34,(q,stack)=>{
   const W=q.r-q.x,H=q.b-q.y;
   if(W<w*.085||H<h*.055||W<H*.92||q.count<W*H*.4||q.x<3||q.y<3||q.r>w-3||q.b>h-3)return;
   const t=Array(W).fill(H),b=Array(W).fill(0),l=Array(H).fill(W),r=Array(H).fill(0);
   for(let k=0;k<q.count;k++){
    const i=stack[k],x=i%w-q.x,y=floor(i/w)-q.y;
    t[x]=min(t[x],y);b[x]=max(b[x],y);l[y]=min(l[y],x);r[y]=max(r[y],x);
   }
   const top=fit(t,.58),bottom=fit(b,.58),left=fit(l,.35)||fit(l,.18),right=fit(r,.35)||fit(r,.18);
   if(!top||!bottom||!left||!right)return;
   if(abs(top.m)>.42||abs(left.m)>.94||abs(top.m-bottom.m)>.085||abs(left.m-right.m)>.32)return;
   const height=(bottom.m-top.m)*W/2+bottom.b-top.b,width=(right.m-left.m)*H/2+right.b-left.b;
   if(height<H*.36||width<W*.5||q.count<width*height*.54)return;
   // 안쪽 밝은 면에서 바깥쪽으로 이동하며 여러 지점에서 동시에 나타나는 테두리를 찾는다.
   function extend(line,sign,vertical){
    const size=vertical?H:W,reach=ceil(min(height*.21,width*.105)),delta=max(1,round(h/400));
    let dist=0,peak=0;
    for(let d=3*delta;d<=reach;d++){
     const diffs=[];
     for(let i=-12;i<=12;i++){
      const u=round(size*.5+i*(vertical?height:width)*.027);
      const v=round(line.m*u+line.b+sign*d),x=q.x+(vertical?v:u),y=q.y+(vertical?u:v);
      if(x<delta||x>=w-delta||y<delta||y>=h-delta)continue;
      const j=4*(y*w+x),s=4*delta*(vertical?1:w);
      diffs.push(max(abs(data[j-s]-data[j+s]),abs(data[j-s+1]-data[j+s+1]),abs(data[j-s+2]-data[j+s+2])));
     }
     if(diffs.length<16)continue;
     diffs.sort((a,b)=>a-b);
     const score=diffs[floor(diffs.length*.36)];
     if(peak>29&&d>dist+delta)break;
     if(score>=max(17,peak*.75)){peak=max(peak,score);dist=d}
    }
    line.b+=sign*max(0,dist-delta+1);
   }
   extend(top,-1,false);extend(bottom,1,false);extend(left,-1,true);extend(right,1,true);
   // 비스듬히 놓인 패의 앞면과 두께 사이에 어두운 띠가 연속하면 아래 단면까지 함께 이동한다.
   if(abs(left.m+right.m)>.4){
    const dark=[];
    for(let d=0;d<=ceil(height*.078);d++){
     let hits=0;
     for(let j=-10;j<=10;j++){
      const x=round(W/2+j*width*.035),y=round(bottom.m*x+bottom.b+d);
      if(y+q.y>=h)continue;
      const k=4*((y+q.y)*w+x+q.x);
      if(data[k+1]<88&&data[k]>=data[k+1]*1.10)hits++;
     }
     if(hits>13)dark.push(d);
    }
    if(dark.length>1&&dark[0]<height*.04)bottom.b+=dark.at(-1);
   }
   const m=ceil(max(height*.35,width*.17)),rad=min(width,height)*.076;
   let inside=0;
   const pixels=[];
   for(let y=max(-q.y,-m);y<min(h-q.y,H+m);y++){
    const a=left.m*y+left.b,z=right.m*y+right.b;
    for(let x=max(-q.x,ceil(a));x<=min(w-q.x-1,floor(z));x++){
     const dy=min(y-top.m*x-top.b,bottom.m*x+bottom.b-y);
     if(dy<0)continue;
     const dx=min(x-a,z-x);
     if(max(0,rad-dx)**2+max(0,rad-dy)**2>rad*rad)continue;
     const index=(y+q.y)*w+x+q.x;
     if(out[index])continue;
     inside+=mask[index];pixels.push(index);
    }
   }
   if(inside<q.count*.92||pixels.length>q.count*2.6)return;
   id++;for(const i of pixels)out[i]=id;
  });
  return out;
 }
 window.CardRegions=Object.freeze({detect});
})();

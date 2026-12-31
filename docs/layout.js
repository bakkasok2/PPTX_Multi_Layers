(()=>{
'use strict';
const {min,max,abs,round,floor}=Math;
function plan(c,cells=[]){
 const W=c.width,H=c.height,w=640,h=round(H*w/W);
 if(h<275||h>510||cells.length>12)return;
 const g=Engine.make(w,h).getContext('2d');g.drawImage(c,0,0,w,h);
 const p=g.getImageData(0,0,w,h).data,n=w*h;
 // Find the dominant field and use contrast against it, independent of title text.
 const bins=new Map();
 for(let i=0;i<p.length;i+=16){
  const k=(p[i]>>5)*64+(p[i+1]>>5)*8+(p[i+2]>>5);
  bins.set(k,(bins.get(k)||0)+1)
 }
 const [tone,num]=[...bins].sort((a,b)=>b[1]-a[1])[0];
 if(num<n*.025)return;
 const base=[tone>>6,tone>>3&7,tone&7].map(v=>v*32+16);
 const level=new Float32Array(n),ink=new Uint8Array(n);
 for(let i=0;i<n;i++){
  const j=i*4,r=p[j]-base[0],v=p[j+1]-base[1],b=p[j+2]-base[2];
  level[i]=Math.hypot(r,v*.72,b*.72);
  ink[i]=level[i]>61?1:0
 }
 // Match paired vertical edges to repeated top and bottom rules.
 const columns=[];
 for(let x=32;x<w-32;x++){
  let start=0,end=0,runs=[];
  for(let y=floor(h*.16);y<h*.965;y++){
   if(ink[y*w+x]){if(!start)start=y;end=y}
   else if(start&&y-end>3){
    if(end-start>=h*.073&&end-start<h*.29)runs.push([start,end]);
    start=0
   }
  }
  if(runs.length>=2)columns.push({x,runs})
 }
 function rule(l,r,y){
  let best=0,pos;
  for(let j=y-11;j<=y+11;j++){
   let total=0;for(let x=l;x<=r;x++)total+=ink[j*w+x];
   if(total>best){best=total;pos=j}
  }
  return best>(r-l)*.72?pos:null
 }
 const pairs=[];
 for(const a of columns)for(const b of columns){
  const l=a.x,r=b.x;
  if(r-l<115||r-l>275||l<308&&r>332)continue;
  const rows=[];
  for(const [t,d] of a.runs){
   const match=b.runs.find(([y,z])=>abs(y-t)<12&&abs(z-d)<12);
   if(!match)continue;
   const top=rule(l,r,round((t+match[0])/2)),bot=rule(l,r,round((d+match[1])/2));
   if(top&&bot&&bot-top>=h*.096&&bot-top<.29*h&&(!rows.length||top>rows.at(-1)[1]))rows.push([top,bot])
  }
  if(rows.length<2)continue;
  const heights=rows.map(([a,b])=>b-a);
  if(min(...heights)<.65*max(...heights))continue;
  pairs.push({l,r,rows,score:rows.length*300+r-l})
 }
 pairs.sort((a,b)=>b.score-a.score);
 const left=pairs.find(a=>a.r<=332),right=pairs.find(a=>a.l>=308);
 const groups=[],ids=new Uint8Array(n);
 function region(name,l,t,r,b,predicate,fill=false){
  const id=groups.length+1;
  let count=0;
  for(let y=max(0,round(t));y<=min(h-1,round(b));y++){

   for(let x=max(0,round(l));x<=min(w-1,round(r));x++){
    const i=y*w+x;if(ids[i]||!predicate(x,y,i))continue;
    ids[i]=id;count++
   }
   
  }
  if(!count)return;
  const pixels=Uint8Array.from(ids,v=>v===id?1:0);
  PixelOps.components(pixels,w,h,1,fill?(single?18:95):15,(a,list)=>{
   if(fill&&a.count>40&&a.b-a.y>7)return;
   for(let j=0;j<a.count;j++)ids[list[j]]=0
  });
  if(!fill&&!name.startsWith('중앙')){
   let largest=0,main=0;
   const labels=PixelOps.components(pixels,w,h,1,n,a=>{if(a.count>largest){largest=a.count;main=a.id}});
   for(let i=0;i<n;i++)if(ids[i]===id&&labels[i]!==main)ids[i]=0
  }
  if(fill&&single){
   const island=Uint8Array.from(ids,v=>v===id?1:0);
   PixelOps.components(island,w,h,1,n,(a,list)=>{
    if(a.count<32){for(let k=0;k<a.count;k++)ids[list[k]]=0;return}
    const lo=new Int32Array(h).fill(w),hi=new Int32Array(h).fill(-1);
    for(let k=0;k<a.count;k++){
     const i=list[k],y=floor(i/w);
     lo[y]=min(lo[y],i%w);hi[y]=max(hi[y],i%w)
    }
    for(let y=a.y;y<a.b;y++)ids.fill(id,y*w+lo[y],y*w+hi[y]+1)
   })
  }
  if(fill&&!single)for(let y=0;y<h;y++){
   let l=w,r=-1;
   for(let x=0;x<w;x++)if(ids[y*w+x]===id){l=min(l,x);r=x}
   for(let x=l;x<=r;x++)if(!ids[y*w+x])ids[y*w+x]=id
  }
  groups.push(name)
 }
 let kind='';
 const symmetric=left&&right&&left.rows.length===right.rows.length&&left.rows.every(([a,b],i)=>abs(a-right.rows[i][0])<12&&abs(b-right.rows[i][1])<12);
 const single=!left&&right&&right.rows.length>=3;
 if(symmetric||single){
  const radial=symmetric&&left.rows.length===2&&left.rows[1][0]-left.rows[0][1]>h*.18;
  kind=single?'그림과 설명판':radial?'중앙 연결형':'좌우 비교형';
  const mid=single?round(right.l*.735):0;
  for(const col of [left,right].filter(Boolean)){
   const {l,r,rows}=col;
   for(let k=0;k<rows.length;k++){
    const [a,b]=rows[k],cy=(a+b)/2,cx=(l+r)/2;
    const t=k?floor((a+rows[k-1][1])/2)+1:a-(radial?15:8);
    const d=k+1<rows.length?floor((b+rows[k+1][0])/2):b+(radial?14:9);
    const line=single?mid:l-(radial?11:5),end=r+(col===right&&!radial?21:radial?11:5);
    region((col===left?'왼쪽 ':'오른쪽 ')+'설명판 '+(k+1),line,max(t,a-15),end,min(d,b+15),(x,y,i)=>{
      if(x>=l+4&&x<=r-4&&y>=a+3&&y<=b-3)return true;
      if(y<a-4||y>b+4){
       if(radial)return abs(x-cx)+max(a-y,y-b)<15&&level[i]>76;
       if(!single||x>=l)return y<=b+7&&y>=a-6&&x>=l&&x<=r&&level[i]>75
      }
      if(x<l-3&&single){
       if(level[i]<45)return false;
       if(level[i-2]<39&&level[i+2]<39&&level[i-3*w]>39&&level[i+3*w]>39)return false;
       return true
      }
      if(radial&&(x<l-3||x>r+3)&&abs(y-cy)>13)return false;
      return level[i]>(radial?60:39)
    },false)
   }
  }
  if(radial){
   const top=left.rows[0][0],bottom=left.rows[1][1],cy=(top+bottom)/2;
   region('중앙 구조와 연결선',left.l+65,top-19,right.r-65,bottom+22,(x,y,i)=>{
    if(Math.hypot(x-w/2,y-cy)<(right.l-left.r)*.34)return true;
    if(y<top-12&&abs(x-w/2)>28)return false;
    return level[i]>64
   })
  }
  if(single)region('주요 그림',w*.08,right.rows[0][0]-9,mid-1,h*.94,(x,y,i)=>level[i]>33,true)
 }else{
  // Dense central artwork with a continuous plinth and a narrow crown.
  let area=0,side=0,plinth=0;
  for(let y=round(h*.22);y<h*.63;y++)for(let x=0;x<w;x++)if(level[y*w+x]>103){
   if(x>w*.37&&x<w*.63)area++;if(x<w*.15||x>w*.85)side++
  }
  if(area<n*.062||side>n*.013)return;
  for(let y=round(h*.71);y<h*.92;y++){
   let total=0;for(let x=52;x<w-52;x++)total+=ink[y*w+x];
   if(total>w*.63)plinth=y
  }
  if(!plinth)return;
  kind='중앙 장식형';
  region('중앙 장식 전체',w*.09,h*.026,w*.91,plinth-1,(x,y,i)=>{
   if(y<h*.057&&abs(x-w/2)>.03*w||y<h*.092&&abs(x-w/2)>.076*w)return false;
   return level[i]>106
  },true)
 }
 if(!groups.length)return;
 const raw=ids.slice();
 for(let i=w+1;i<n-w-1;i++)if(!raw[i]){
  const k=raw[i-1]||raw[i+1]||raw[i-w]||raw[i+w];
  if(k)ids[i]=k
 }
 const mask=new Uint16Array(W*H);
 for(let y=0;y<H;y++)for(let x=0;x<W;x++)mask[y*W+x]=ids[floor(y*h/H)*w+floor(x*w/W)];
 return {mask,count:groups.length,groups,kind,photo:true,columns:[left,right]}
}
window.SceneLayout={plan};
})();
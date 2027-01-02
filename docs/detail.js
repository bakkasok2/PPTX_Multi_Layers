(()=>{
'use strict';
const {min,max,abs,round,floor,ceil}=Math;
// Find object-scale boxes from clusters of high-frequency detail. Blur and
// broad gradients have little weight even when their color is very different.
function clusters(edge,w,h,k,W,H){
 const n=w*h,out=[],stride=w+1,sum=new Uint32Array(stride*(h+1));
 for(let y=0;y<h;y++){
  let row=0;
  for(let x=0;x<w;x++){
   row+=edge[y*w+x]>104?1:0;
   sum[(y+1)*stride+x+1]=sum[y*stride+x+1]+row
  }
 }
 for(const radius of [4,8]){
  const m=new Uint8Array(n);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
   const l=max(0,x-radius),r=min(w,x+radius+1),t=max(0,y-radius)*stride,b=min(h,y+radius+1)*stride;
   m[y*w+x]=sum[b+r]-sum[t+r]-sum[b+l]+sum[t+l]>=radius*2
  }
  PixelOps.components(m,w,h,n*.007,n*.36,a=>{
   const dx=a.r-a.x,dy=a.b-a.y;
   if(min(dx,dy)<h*.085||max(dx/dy,dy/dx)>4||a.count<dx*dy*.29||dx*dy>n*.39)return;
   const pad=round(min(dx,dy)*.04);
   const box=[max(0,floor((a.x-pad)/k)),max(0,floor((a.y-pad)/k)),min(W-1,ceil((a.r+pad)/k)),min(H-1,ceil((a.b+pad)/k))];
   if(!out.some(v=>v.box.every((z,i)=>abs(z-box[i])<.1*min(dx,dy)/k)))out.push({box,points:[],cluster:true,count:a.count})
  })
 }
 return out.sort((a,b)=>b.count-a.count).slice(0,10)
}
function evaluate(a,p,W,H){
 const {x,y,w,h,data}=a;
 let total=0,texture=0,line=0,edge=0;
 const dHist=new Uint32Array(256);
 for(let j=1;j<h-1;j+=2)for(let i=1;i<w-1;i+=2){
  const z=j*w+i;
  if(!data[z])continue;
  const q=((y+j)*W+x+i)*4+1;
  const d=abs(p[q-4]-p[q+4])+abs(p[q-W*4]-p[q+W*4]);
  total++;dHist[min(255,d|0)]++;if(d>20)texture++;
  if(!data[z-1]||!data[z+1]||!data[z-w]||!data[z+w]){
   line++;if(d>19)edge++
  }
 }
 let p90=255, acc=0;
 for(let v=0;v<256;v++){acc+=dHist[v];if(acc>=total*0.90){p90=v;break}}
 const detail=texture/max(1,total),support=edge/max(1,line);
 // Reject pure blurry cast shadows (`support < 0.22 && p90 < 32`)!
 if(support<0.22&&p90<32)return false;
 const sides=+(x<=2)+(y<=2)+(x+w>=W-2)+(y+h>=H-2);
 a.rank=a.score+.17*support+.14*min(1,detail*6)+.22*Math.sqrt(a.count/(W*H))+(a.cluster?.13:0);
 return !(sides&&min(w/W,h/H)<.08&&max(w/h,h/w)>3||sides>=2&&detail<.1||sides&&detail<.023||sides>=2&&max(w/W,h/H)>.86||detail<.008&&support<.28)
}
function select(bag,c){
 const W=c.width,H=c.height,n=W*H,p=c.getContext('2d').getImageData(0,0,W,H).data;
 const keep=bag.filter(a=>a.count>n*.0032&&min(a.w,a.h)>min(W,H)*.054&&evaluate(a,p,W,H));
 // A small high-confidence part should not veto a credible enclosing mask.
 for(const a of keep){
  let best=0;
  for(const b of keep){
   if(b===a||b.w*b.h<a.w*a.h*1.28||b.w*b.h>a.w*a.h*20||b.rank<a.rank-.35)continue;
   const dx=min(a.x+a.w,b.x+b.w)-max(a.x,b.x),dy=min(a.y+a.h,b.y+b.h)-max(a.y,b.y);
   if(dx>0&&dy>0&&dx*dy>a.w*a.h*.89&&b.count>b.w*b.h*.41)best=max(best,.32)
  }
  a.score=a.rank-best
 }
 return keep
}
// Grow sparse botanical silhouettes along color and thin ridge edges.
// Require a cluster of leaf cores, bounded extent and a neutral backdrop.
function branches(m,c){
 const w=c.width,h=c.height,n=w*h,s=min(w,h),ids=m.mask;
 const p=c.getContext('2d').getImageData(0,0,w,h).data;
 const core=new Uint8Array(n),ok=new Uint8Array(n),d=max(3,round(s*.011));
 let green=0,neutral=0;
 for(let i=0;i<n;i++){
  const k=4*i,r=p[k],g=p[k+1],b=p[k+2];
  if(r>145&&abs(r-g)<32&&abs(g-b)<40)neutral++;
  if(g>r+2&&g>b+11&&g<184){core[i]=1;green++}
 }
 if(neutral<n*.38||green<n*.001||green>n*.11)return;
 for(let i=0;i<n;i++){
  const k=4*i,r=p[k],g=p[k+1],b=p[k+2],x=i%w;
  if(r-g>12)continue;
  if(core[i]||g<180&&g>=r-6&&g>b+7||g<152&&g>b+28&&r-g<=12){ok[i]=1;continue}
  if(g>194||g-b<10||r-g>10)continue;
  for(const step of [1,w]){
   if(step===1&&(x<d||x+d>=w))continue;
   if(step===w&&(i<d*w||i+d*w>=n))continue;
   if(min(p[k+1-4*d*step],p[k+1+4*d*step])>g+15){ok[i]=1;break}
  }
 }
 const seen=new Uint8Array(n),queue=new Int32Array(n),jump=2;
 for(let start=0;start<n;start++)if(core[start]&&!seen[start]){
  let l=w,t=h,r=0,b=0,tail=1,hits=0;queue[0]=start;seen[start]=1;
  const owners=new Map();
  for(let head=0;head<tail;head++){
   const i=queue[head],x=i%w,y=floor(i/w);
   l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);hits+=core[i];
   if(ids[i])owners.set(ids[i],(owners.get(ids[i])||0)+1);
   for(let dy=-jump;dy<=jump;dy++)for(let dx=-jump;dx<=jump;dx++){
    const j=i+dy*w+dx;
    if(!ok[j]||seen[j]||x+dx<0||x+dx>=w)continue;
    seen[j]=1;queue[tail++]=j
   }
  }
  const area=(r-l+1)*(b-t+1);
  if(hits<.0009*n||hits<tail*.14||area>n*.36||tail<area*.045||tail>area*.66||min(r-l,b-t)<s*.1)continue;
  let id=0,overlap=0;
  for(const [v,count] of owners)if(count>overlap){id=v;overlap=count}
  if(!id&&hits<.002*n)continue;
  if(!id)id=++m.count;
  // Several SAM prompts may have claimed different leaves on this branch.
  const related=new Set();
  for(const [v,cnt] of owners){
   if(v===id)continue;
   let size=0;
   for(let j=0;j<n&&size<cnt*2;j++)if(ids[j]===v)size++;
   if(size<cnt*2)related.add(v)
  }
  if(related.size)for(let i=0;i<n;i++)if(related.has(ids[i]))ids[i]=id;
  for(let k=0;k<tail;k++)if(!ids[queue[k]])ids[queue[k]]=id
 }
}
function group(m,c){
 branches(m,c);
 const w=c.width,h=c.height,n=w*h,ids=m.mask,parts=Array.from({length:m.count+1},(_,id)=>({id,l:w,t:h,r:0,b:0,count:0}));
 for(let i=0;i<n;i++)if(ids[i]){
  const a=parts[ids[i]],x=i%w,y=floor(i/w);
  a.l=min(a.l,x);a.r=max(a.r,x);a.t=min(a.t,y);a.b=max(a.b,y);a.count++
 }
 const parents=parts.map(a=>a.id);
 function root(i){while(i!==parents[i])i=parents[i];return i}
 const joins=[];
 for(const a of parts.slice(1))for(const b of parts.slice(1)){
  if(a.id===b.id||!a.count||!b.count)continue;
  const aw=a.r-a.l+1,bw=b.r-b.l+1,ah=a.b-a.t+1,bh=b.b-b.t+1;
  const dx=min(a.r,b.r)-max(a.l,b.l)+1,dy=min(a.b,b.b)-max(a.t,b.t)+1;
  const inside=dx>0&&dy>0&&dx*dy>.85*aw*ah&&aw*ah<bw*bh*.72;
  const close=a.t<b.t&&a.b<b.b&&dy>=-max(6,h*.022)&&dx>min(aw,bw)*.79&&abs(a.l+a.r-b.l-b.r)<.42*max(aw,bw);
  // Attach smaller fittings if both silhouettes actually meet near a corner.
  let fitting=false;
  if(aw*ah<bw*bh*.38&&max(aw/bw,ah/bh)<.68&&aw*ah>bw*bh*.035&&dx>=-3&&dy>=-3&&a.count>aw*ah*.28&&b.count>bw*bh*.48){
   const rad=max(2,round(h*.008));
   outer:for(let y=max(a.t,b.t-rad);y<=min(a.b,b.b+rad);y++)for(let x=max(a.l,b.l-rad);x<=min(a.r,b.r+rad);x++){
    if(ids[y*w+x]!==a.id)continue;
    for(let j=-rad;j<=rad;j++)for(let i=-rad;i<=rad;i++)if(x+i>=0&&x+i<w&&ids[(y+j)*w+x+i]===b.id){fitting=true;break outer}
   }
  }
  if(!inside&&!close&&!fitting)continue;
  if(close&&!inside&&min(ah,bh)>.78*max(ah,bh)&&dy<0)continue;
  if(close&&!inside&&max(aw,bw)*(b.b-a.t)>n*.34)continue;
  parents[root(a.id)]=root(b.id);joins.push([a,b])
 }
 for(let i=0;i<n;i++)if(ids[i])ids[i]=root(ids[i]);
 // Bridge short seams only between two components assigned to one parent.
 for(const [a,b] of joins){
  if(a.t>=b.t||a.b>=b.b)continue;
  const id=root(a.id);
  for(let x=max(a.l,b.l);x<=min(a.r,b.r);x++){
   let last=-1;
   for(let y=max(0,min(a.b,b.t)-round(h*.03));y<=min(h-1,max(a.b,b.t)+round(h*.03));y++){
    const i=y*w+x;
    if(ids[i]===id){
     if(last>=0&&y-last<h*.028)for(let z=last+1;z<y;z++)ids[z*w+x]=id;
     last=y
    }else if(ids[i])last=-1
   }
  }
 }
 // Remove disconnected flecks without clipping thin, connected contours.
 const sizes=new Map(),labels=PixelOps.components(ids,w,h,1,n,a=>sizes.set(a.id,a.count));
 for(let i=0;i<n;i++)if(ids[i]&&sizes.get(labels[i])<max(5,n*.000024))ids[i]=0;
 const holes=Uint8Array.from(ids,v=>v?0:1);
 PixelOps.components(holes,w,h,1,n*.00028,(a,list)=>{
  if(a.x<1||a.y<1||a.r>=w||a.b>=h)return;
  let id=0;
  for(let k=0;k<a.count;k++)for(const d of [-1,1,-w,w]){
   const v=ids[list[k]+d];if(v&&id&&v!==id)return;if(v)id=v
  }
  if(id)for(let k=0;k<a.count;k++)ids[list[k]]=id
 });
 m.refined=true;return m
}
// [v11.1 Node N3] Neural RMBG-1.4 x Joint Bilateral Matte restricted to a narrow 4px band.
// Combines local bilateral color similarity with RMBG-1.4 sub-pixel foreground probability
// when the object sits against a neural background transition, suppressing halo rims cleanly!
function edge(src,bg,ids,halo,mask,w,h,cells,replacement,fgProb=null){
 const n=w*h,r=max(3,min(6,round(min(w,h)*.005)));
 const protectedArea=new Uint8Array(n);
 for(const a of cells)for(let y=max(0,floor(a.y)-3);y<min(h,a.y+a.h+3);y++)protectedArea.fill(1,y*w+max(0,floor(a.x)-3),y*w+min(w,ceil(a.x+a.w)+3));
 const inside=Uint8Array.from(ids,(v,i)=>v&&mask[i]&&!protectedArea[i]?1:0);
 const band=new Uint8Array(n),steps=[];
 for(let y=-r;y<=r;y++)for(let x=-r;x<=r;x++)if(x*x+y*y<=r*r)steps.push([x,y,Math.exp(-2*(x*x+y*y)/(r*r))]);
 const useNeuralById=new Map();
 if(fgProb&&fgProb.length===n){
  const inSum=new Map(), inCnt=new Map(), outSum=new Map(), outCnt=new Map();
  for(let i=w+1;i<n-w-1;i++){
   const id=ids[i];
   if(!id)continue;
   if(inside[i]){ inSum.set(id,(inSum.get(id)||0)+fgProb[i]); inCnt.set(id,(inCnt.get(id)||0)+1); }
   else{ outSum.set(id,(outSum.get(id)||0)+fgProb[i]); outCnt.set(id,(outCnt.get(id)||0)+1); }
  }
  for(const [id,cIn] of inCnt){
   const mIn=(inSum.get(id)||0)/(255*max(1,cIn));
   const cOut=outCnt.get(id)||0, mOut=cOut?(outSum.get(id)||0)/(255*cOut):1;
   if(mIn>=0.48 && mIn-mOut>=0.18) useNeuralById.set(id,true);
  }
 }
 for(let i=0;i<n;i++)if(inside[i]&&(!inside[i-1]||!inside[i+1]||!inside[i-w]||!inside[i+w])){
  const x=i%w,y=floor(i/w);
  for(let j=max(0,y-r);j<=min(h-1,y+r);j++)band.fill(1,j*w+max(0,x-r),j*w+min(w,x+r+1))
 }
 for(let i=0;i<n;i++)if(ids[i]&&band[i]){
  const x=i%w,y=floor(i/w),k=4*i;
  let fg=0,all=0;
  for(const [dx,dy,weight] of steps){
   if(x+dx<0||x+dx>=w||y+dy<0||y+dy>=h)continue;
   const j=i+dy*w+dx,z=4*j;
   const d=abs(src[k]-src[z])+abs(src[k+1]-src[z+1])+abs(src[k+2]-src[z+2]);
   const v=weight/(1+d*d/3200);
   all+=v;if(inside[j]&&ids[j]===ids[i])fg+=v
  }
  let frac=fg/all;
  if(useNeuralById.get(ids[i])){
   const pFg=fgProb[i]/255;
   if(pFg<0.08&&frac<0.58) frac=0;
   else frac=0.60*frac+0.40*pFg;
  }
  const t=min(1,max(0,(frac-.18)/.64)),a=round(255*t*t*(3-2*t));
  if(!a)ids[i]=0;
  halo[i]=a;
  for(let q=k;q<k+3;q++)bg[q]=src[q]+a/255*(replacement[q]-src[q])
 }
}
window.ObjectDetail={edge,clusters,select,group};
})();
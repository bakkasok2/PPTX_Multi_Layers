(()=>{
'use strict';
const {floor,ceil,min,max,round,abs}=Math;
function intersect(a,b){return max(0,min(a.x+a.w,b.x+b.w)-max(a.x,b.x))*max(0,min(a.y+a.h,b.y+b.h)-max(a.y,b.y))}
function plan(c,strict=false){
 const w=c.width,h=c.height,n=w*h,p=c.getContext('2d').getImageData(0,0,w,h).data,L=new Uint8Array(n),m=new Uint8Array(n),s=new Float64Array((w+1)*(h+1)),u=w+1;
 for(let y=0,k=0;y<h;y++){
  let sum=0;
  for(let x=0;x<w;x++,k++){sum+=L[k]=(77*p[k*4]+150*p[k*4+1]+29*p[k*4+2])>>8;s[(y+1)*u+x+1]=s[y*u+x+1]+sum}
 }
 const r=max(5,round(h*.017));
 for(let y=0,k=0;y<h;y++){
  const T=max(0,y-r),B=min(h,y+r+1);
  for(let x=0;x<w;x++,k++){
   const a=max(0,x-r),b=min(w,x+r+1),avg=(s[B*u+b]-s[B*u+a]-s[T*u+b]+s[T*u+a])/((b-a)*(B-T));
   const d=L[k]-avg;
   m[k]=strict?(L[k]<73?1:L[k]>220&&d>20?2:0):d< -41&&L[k]<115?1:d>38&&L[k]>190?2:0;
  }
 }
 const parts=[],lines=[],small=max(2,h*.003);
 PixelOps.components(m,w,h,3,n*.01,(a)=>{
  const W=a.r-a.x,H=a.b-a.y;
  if(H<small||H>h*.13||W>h*.16||W>H*5||H>W*10||a.count<W*H*.10)return;
  parts.push({...a,H,W})
 });
 parts.sort((a,b)=>b.H-a.H||a.x-b.x);
 for(const a of parts){
  let target=null,best=1e4;
  for(const b of lines){
   if(b.c!==a.c)continue;
   const H=b.b-b.y,dy=abs(a.y+a.b-b.y-b.b)/2,dx=max(0,a.x-b.r,b.x-a.r);
   if(a.H>H*1.5||H>a.H*6||dy>H*.46||dx>H*.67||max(a.b,b.b)-min(a.y,b.y)>1.21*max(H,a.H)||a.H<H*.36&&dx>H*.30)continue;
   if(dx+dy<best){best=dx+dy;target=b}
  }
  if(!target){lines.push({...a,pieces:1});continue}
  target.x=min(a.x,target.x);target.r=max(a.r,target.r);target.y=min(a.y,target.y);target.b=max(a.b,target.b);target.pieces++;target.count+=a.count
 }
 lines.sort((a,b)=>a.x-b.x);
 for(let a of lines){
  if(a.skip)continue;
  for(const b of lines){
   if(b===a||b.skip||a.c!==b.c||b.x<a.x||b.x-a.r>max(a.b-a.y,b.b-b.y)*.78)continue;
   const H=max(a.b-a.y,b.b-b.y);
   if(max(a.b,b.b)-min(a.y,b.y)>H*1.21||min(a.b,b.b)-max(a.y,b.y)<.22*H)continue;
   a.r=max(a.r,b.r);a.y=min(a.y,b.y);a.b=max(a.b,b.b);a.count+=b.count;a.pieces+=b.pieces;b.skip=true
  }
 }
 const out=[];
 for(const a of lines){
  const H=a.b-a.y,W=a.r-a.x;
  if(a.skip||H<max(7,h*.011)||H>h*.14||W<H*1.15||a.pieces<3||a.count<W*H*.11||a.count>W*H*.62)continue;
  let strokes=0,prev=false,peak=0;
  for(let x=a.x;x<a.r;x++){
   let count=0;for(let y=a.y;y<a.b;y++)if(m[y*w+x]===a.c)count++;
   if(count>H*.49&&!prev)strokes++;prev=count>H*.49;peak=max(count,peak)
  }
  if(strokes<2||peak<.58*H)continue;
  out.push({x:a.x,y:a.y,w:W,h:H,invert:a.c===2,strokes})
 }
 if(!strict){
   const high=plan(c,true).filter(a=>a.strokes>=3&&a.w>a.h*1.7);
   for(const a of high){
    if(a.skip)continue;
    for(const b of high){
     const gap=b.x-a.x-a.w;
     if(b.skip||a===b||a.invert!==b.invert||gap<0||gap>a.h*1.15||abs(a.y-b.y)>a.h*.18||abs(a.h-b.h)>a.h*.26)continue;
     a.w=b.x+b.w-a.x;a.h=max(a.y+a.h,b.y+b.h)-min(a.y,b.y);a.y=min(a.y,b.y);a.strokes+=b.strokes;b.skip=true;
    }
   }
   return high.filter(a=>!a.skip).concat(out.filter(b=>!high.some(a=>intersect(a,b)>.45*min(a.w*a.h,b.w*b.h))))
 }
 return out.sort((a,b)=>a.y-b.y||a.x-b.x)
}

// 인식된 각 줄에 대해 배경색과 글자색 분리. 모든 줄의 획을 한 번에 복원한다.
function diffuse(p,m,W,H){
 const N=W*H;
 if(W<4||H<4||N>4500000)return PixelOps.heal(p,m,W,H);
 // Keep boundary pixels available for interpolation. Never wrap a row.
 m.fill(0,0,W);m.fill(0,N-W);
 for(let i=0;i<N;i+=W)m[i]=m[i+W-1]=0;
 // Extrapolate the surrounding colours inwards, then relax seams.
 let queue=new Int32Array(N),n=0;
 const adj=[-1,1,-W,W],q=new Float32Array(p);
 for(let i=W+1;i<N-W-1;i++)if(m[i]&&(!m[i-1]||!m[i+1]||!m[i-W]||!m[i+W])){queue[n++]=i;m[i]=2}
 for(let j=0;j<n;j++){
  let i=queue[j],a=0,b=0,c=0,k=0;
  for(let d of adj){
   let v=i+d;
   if(!m[v]||m[v]===3){k++;a+=q[v*4];b+=q[v*4+1];c+=q[v*4+2]}
   else if(m[v]===1){queue[n++]=v;m[v]=2}
  }
  m[i]=3;
  if(k){q[i*4]=a/k;q[i*4+1]=b/k;q[i*4+2]=c/k}
 }
 for(let step=0;step<32;step++)for(let j=0;j<n;j++){
  let i=queue[step%2?n-1-j:j]*4;
  for(let a=i;a<i+3;a++)q[a]+=.42*(q[a-4]+q[a+4]+q[a-W*4]+q[a+W*4]-4*q[a])
 }
 for(let j=0;j<n;j++){
  let i=queue[j]*4,r=0;
  for(let a=i;a<i+3;a++)p[a]=q[a]+r;
 }
 return p
}
// Match nearby high-frequency detail without copying text or broad colour bands.
function texture(src,out,mask,w,h){
 const n=w*h;
 const clean=new Uint8Array(n),fine=new Float32Array(n);
 for(let i=w+1;i<n-w-1;i++){
  if(mask[i]||mask[i-1]||mask[i+1]||mask[i-w]||mask[i+w])continue;
  const j=4*i+1,v=src[j],a=src[j-4],b=src[j+4],c=src[j-4*w],d=src[j+4*w];
  if(max(v,a,b,c,d)-min(v,a,b,c,d)>30)continue;
  clean[i]=1;fine[i]=v-(a+b+c+d)*.25
 }
 const stride=max(8,round(h*.018));
 for(let i=0;i<n;i++){
  if(!mask[i])continue;
  const j=i*4;
  let cost=48,delta=0;
  for(let k=1;k<=6;k++)for(const step of [w,-w,1,-1]){
   let u=i+k*stride*step;
   if(!clean[u]||abs(u%w-i%w)>stride*6)continue;
   const a=u*4,err=abs(src[a]-out[j])+abs(src[a+1]-out[j+1])+abs(src[a+2]-out[j+2])+k*3;
   if(err<cost){delta=fine[u];cost=err}
  }
  delta=max(-10,min(10,delta*1.32));
  for(let k=0;k<3;k++)out[j+k]+=delta
 }
 return out
}
// Graph: adjacent OCR lines -> surface estimate -> inspect -> local refit -> verify.
// All estimates use the untouched source. Never feed a repaired row to its neighbour.
function guardSurface(src,out,rows,W,H,audit){
 const lum=(p,i)=>(77*p[4*i]+150*p[4*i+1]+29*p[4*i+2])>>8;
 const eligible=rows.filter(a=>a.prob&&!a.angle&&!a.digit&&!a.protectedCell&&a.h>=12&&a.w>2*a.h);
 const neighbours=new Map(eligible.map(a=>[a,[]]));
 for(const a of eligible)for(const b of eligible){
  if(a===b)continue;
  const gap=max(a.y,b.y)-min(a.y+a.h,b.y+b.h);
  if(gap<min(a.h,b.h)*.22&&min(a.x+a.w,b.x+b.w)-max(a.x,b.x)>.45*min(a.w,b.w)){
   neighbours.get(a).push(b)
  }
 }
 const jobs=[];
 for(const a of eligible){
  const x=max(0,floor(a.x)),y=max(0,floor(a.y)),r=min(W,ceil(a.x+a.w)),b=min(H,ceil(a.y+a.h));
  if(r<=x||b<=y)continue;
  const values=[],base=[];
  for(let j=y;j<b;j+=2)for(let i=x;i<r;i+=2){values.push(lum(src,j*W+i));base.push(lum(out,j*W+i))}
  values.sort((a,b)=>a-b);
  base.sort((a,b)=>a-b);const q=f=>values[floor(values.length*f)],light=base[floor(base.length*.5)]>128;
  const paper=base[floor(base.length*(light?.65:.35))],ink=light?q(.08):q(.92);
  const spread=light?q(.90)-q(.65):q(.35)-q(.10);
  if(abs(paper-ink)<85||spread>63)continue;
  const dir=light?1:-1,limit=min(120,max(72,spread*2.6));
  const bad=p=>dir*(paper-p)>limit;
  const inspect=()=>{
   let n=0;
   for(let j=y+2;j<b-2;j++)for(let i=x+2;i<r-2;i++)if(bad(lum(out,j*W+i)))n++;
   return n
  };
  const before=inspect(),cap=max(12,a.w*a.h*.006);
  audit.checked++;
  if(before<cap&&!(neighbours.get(a).length&&a.h>H*.062&&before>5))continue;
  jobs.push({a,x,y,r,b,dir,paper,limit,inspect,before,cap})
 }
 for(const {a,x,y,r,b,dir,paper,limit,inspect,before,cap} of jobs){
  const pad=min(7,round(a.h*.1)),L=max(0,x-pad),R=min(W,r+pad),T=max(0,y-pad),B=min(H,b+pad);
  const stride=max(5,round(a.h*.14)),cols=ceil((R-L)/stride)+1,lines=ceil((B-T)/stride)+1;
  const grid=[];
  // Robust local surface, sampled through the gaps between strokes.
  for(let v=0;v<lines;v++)for(let u=0;u<cols;u++){
   const cx=L+u*stride,cy=T+v*stride;
   const pixels=[];
   for(let j=max(0,cy-2*stride);j<min(H,cy+2*stride);j+=2)
    for(let i=max(0,cx-2*stride);i<min(W,cx+2*stride);i+=2){
     const k=j*W+i,z=lum(src,k);
     if(abs(z-paper)<limit&&dir*(paper-z)<limit*.9)pixels.push(k)
    }
   pixels.sort((i,j)=>dir*(lum(src,i)-lum(src,j)));
   const mid=floor(pixels.length*.78),d=max(1,round(pixels.length*.19)),rgb=[0,0,0];
   let n=0;
   for(let m=max(0,mid-d);m<min(pixels.length,mid+d);m++){
    for(let c=0;c<3;c++)rgb[c]+=src[pixels[m]*4+c];
    n++
   }
   grid.push(n?rgb.map(z=>z/n):null)
  }
  if(grid.filter(Boolean).length<grid.length*.65){audit.unresolved++;continue}
  for(let pass=0;pass<cols+lines&&grid.includes(null);pass++){
   for(let k=0;k<grid.length;k++)if(!grid[k]){
    const near=[grid[k-cols],grid[k+cols],k%cols?grid[k-1]:null,(k+1)%cols?grid[k+1]:null].filter(Boolean);
    if(near.length)grid[k]=[0,1,2].map(c=>near.reduce((s,g)=>s+g[c],0)/near.length)
   }
  }
  for(let j=T;j<B;j++)for(let i=L;i<R;i++){
   const X=(i-L)/stride,Y=(j-T)/stride,k=floor(Y)*cols+floor(X),fx=X%1,fy=Y%1,p=j*W+i;
   const edge=min(i-L,R-1-i,j-T,B-1-j),mix=min(1,edge/max(1,pad));
   const blend=min(1,max(0,(dir*(paper-lum(out,p))-limit*.78)/(limit*.21)));const noise=(((Math.imul(p,1597334677)>>>16)&255)/255-.5)*4;
   for(let c=0;c<3;c++){
    const top=grid[k][c]*(1-fx)+grid[k+1][c]*fx,bot=grid[k+cols][c]*(1-fx)+grid[k+cols+1][c]*fx;
    const target=top*(1-fy)+bot*fy+noise;
    out[4*p+c]+=mix*blend*(target-out[4*p+c])
   }
  }
  audit.repaired++;
  const after=inspect();
  audit.before+=before;audit.after+=after;
  if(after>=cap)audit.unresolved++
 }
}
// Narrow bright plaques surrounded by a darker surface: restrict donors to the face.
function plaqueJobs(src,W,H,rows){
 const jobs=new Map(),lum=i=>(77*src[i*4]+150*src[i*4+1]+29*src[i*4+2])>>8;
 for(const a of rows){
  if(!a.prob||a.angle||a.protectedCell||a.h>H*.07||a.w>W*.25||a.w<2*a.h||a.h<14)continue;
  let x=floor(a.x),y=floor(a.y),r=ceil(a.x+a.w),b=ceil(a.y+a.h),pad=round(a.h*.23);
  if(y<pad||b+pad>=H||x<0||r>W)continue;
  const inside=[],outside=[];
  for(let i=x;i<r;i+=2){
   outside.push(lum((y-pad)*W+i),lum((b+pad)*W+i));
   for(let j=y;j<b;j+=2)inside.push(lum(j*W+i))
  }
  inside.sort((a,b)=>a-b);outside.sort((a,b)=>a-b);
  // [v11.1 Node T1] Real bright plaque with dark text MUST have a bright MEDIAN (`inside[0.45] >= 130`)
  // AND bright top/bottom border rows (>= 65%), preventing bright gold text on dark emerald (`Talent Journey`)
  // from being misclassified as a bright plaque and painted yellow!
  const ref=inside[floor(inside.length*.64)];
  const medIn=inside[floor(inside.length*.45)];
  if(ref<130||medIn<125||inside[floor(inside.length*.12)]>ref-65||outside[floor(outside.length*.32)]>ref-55)continue;
  let bBright=0, bTot=0;
  for(let i=x;i<r;i+=2){
   bTot+=2;
   if(lum(y*W+i)>=ref-48)bBright++;
   if(lum((b-1)*W+i)>=ref-48)bBright++;
  }
  if(!bTot||bBright/bTot<0.62)continue;
  const inset=max(2,round(a.h*.1)),top=y+inset,bot=b-inset;
  // Follow the plaque to include clipped trailing glyphs, stopping at its end cap.
  const face=i=>lum(top*W+i)>ref-77&&lum((bot-1)*W+i)>ref-77;
  let end=r;
  for(let u=r;u<min(W,r+a.h*1.25);u++){
   if(u-end>4)break;
   if(face(u))end=u
  }
  if(end-r>a.h*.55)r=end-round(a.h*.22);
  const step=max(3,round(a.h*.18)),grid=[];
  for(let i=x;i<=r+step;i+=step){
   const pts=[];
   for(let j=top;j<bot;j++)for(let u=max(x,i-2*step);u<min(r,i+2*step);u++){
    const k=j*W+u;
    if(lum(k)>ref-38&&lum(k)<ref+49)pts.push(k)
   }
   if(!pts.length){if(!grid.length)break;grid.push(grid[grid.length-1]);continue}
   grid.push([0,1,2].map(c=>pts.reduce((s,k)=>s+src[4*k+c],0)/pts.length))
  }
  if(grid.length>ceil((r-x)/step))jobs.set(a,{x,r,top,bot,grid,step})
 }
 return jobs
}
function restorePlaques(jobs,out,W,audit){
 for(const {x,r,top,bot,grid,step} of jobs.values()){
  for(let i=x;i<r;i++){
   const u=(i-x)/step,k=floor(u),f=u-k;
   for(let j=top;j<bot;j++)for(let c=0;c<3;c++){
    out[4*(j*W+i)+c]=grid[k][c]*(1-f)+grid[k+1][c]*f
   }
  }
  audit.plaques=(audit.plaques||0)+1
 }
}
// Connect adjacent light-on-dark lines. Estimate the unlettered surface
// from original pixels only, keeping continuous rules outside the fill.
function darkBands(src,W,H,rows){
 const lum=i=>(77*src[4*i]+150*src[4*i+1]+29*src[4*i+2])>>8;
 const nodes=[];
 for(const a of rows){
  if(!a.prob||a.angle||a.digit||a.manual||a.protectedCell||a.w<3*a.h||a.h<14||a.h>H*.19)continue;
  const l=max(0,floor(a.x)),r=min(W,ceil(a.x+a.w)),t=max(0,floor(a.y)),b=min(H,ceil(a.y+a.h));
  const v=[];
  for(let j=t;j<b;j+=2)for(let i=l;i<r;i+=2)v.push(lum(j*W+i));
  v.sort((a,b)=>a-b);
  const q=p=>v[floor(p*v.length)];
  if(!v.length||q(.55)>93||q(.94)-q(.4)<70||q(.4)-q(.1)>45)continue;
  nodes.push({a,l,r,t,b,base:q(.4)})
 }
 const groups=[];
 const pending=new Set(nodes);
 for(const seed of pending){
  const g=[seed];pending.delete(seed);
  for(const u of g)for(const v of pending){
   if(abs(u.base-v.base)<32&&min(u.r,v.r)-max(u.l,v.l)>.5*min(u.a.w,v.a.w)&&max(u.t,v.t)-min(u.b,v.b)<min(u.a.h,v.a.h)*.23){
    pending.delete(v);g.push(v)
   }
  }
  groups.push(g)
 }
 const jobs=new Map();
 for(const g of groups){
  const T=min(...g.map(v=>v.t)),B=max(...g.map(v=>v.b));
  for(const {a,l,r,t,b,base} of g){
   const pad=max(3,round(a.h*.14)),L=max(0,l-pad),R=min(W,r+pad);
   let top=max(0,t-pad),bot=min(H,b+pad);
   const rule=j=>{
    let run=0;
    for(let i=l;i<r;i++){
     if(lum(j*W+i)>base+39){if(++run>max(22,min(a.w*.19,a.h*1.45)))return true}
     else run=0
    }
    return false
   };
   if(t===T)for(let j=t+floor(a.h*.09);j>=top;j--)if(rule(j)){top=j+1;break}
   if(b===B)for(let j=b-1-floor(a.h*.09);j<bot;j++)if(rule(j)){bot=j;break}
   const step=max(5,round(a.h*.33)),cols=ceil((R-L)/step)+1,ny=ceil((bot-top)/step)+1;
   const grid=[];
   for(let v=0;v<ny;v++)for(let u=0;u<cols;u++){
    const x=L+u*step,y=top+v*step,pts=[];
    for(let j=max(0,y-2*step);j<min(H,y+2*step);j+=2)
     for(let i=max(0,x-2*step);i<min(W,x+2*step);i+=2){
      const k=j*W+i,z=lum(k);
      if(z<=base+28&&z>=base-26)pts.push(k)
     }
    if(pts.length<step*step*.42){grid.push(null);continue}
    pts.sort((a,b)=>lum(a)-lum(b));
    const rgb=[0,0,0],lo=floor(pts.length*.70),hi=ceil(pts.length*.87);
    for(let p=lo;p<hi;p++)for(let c=0;c<3;c++)rgb[c]+=src[4*pts[p]+c];
    grid.push(rgb.map(z=>z/(hi-lo)))
   }
   if(grid.some(z=>!z))continue;
   // Smooth the sampled field, excluding isolated shadow troughs.
   const prior=grid.slice();
   for(let k=0;k<grid.length;k++){
    const near=[prior[k],prior[k-cols],prior[k+cols],k%cols?prior[k-1]:null,(k+1)%cols?prior[k+1]:null].filter(Boolean);
    grid[k]=[0,1,2].map(c=>near.reduce((s,v)=>s+v[c],0)/near.length)
   }
   jobs.set(a,{L,R,top,bot,step,cols,grid,pad,base,l,r,t,b})
  }
 }
 return jobs
}
function restoreBands(src,out,jobs,W,audit){
 for(const {L,R,top,bot,step,cols,grid,pad,base,l,r,t,b} of jobs.values()){
  let bad=0,remain=0;
  for(let y=top;y<bot;y++)for(let x=L;x<R;x++){
   const fx=(x-L)/step,fy=(y-top)/step,k=floor(fy)*cols+floor(fx),u=fx%1,v=fy%1;
   const p=4*(y*W+x),z=(77*src[p]+150*src[p+1]+29*src[p+2])>>8;
   const edge=min(x-L,R-1-x,y-top,bot-1-y);
   const mix=min(1,edge/pad);
   if(!mix||((x<l||x>=r||y<t||y>=b)&&z>base+40))continue;
   const noise=((Math.imul(p,1597334677)>>>20)/4096-.5)*1.8;
   for(let c=0;c<3;c++){
    const ref=(1-v)*((1-u)*grid[k][c]+u*grid[k+1][c])+v*((1-u)*grid[k+cols][c]+u*grid[k+cols+1][c]);
    out[p+c]+=mix*(ref+noise-out[p+c]);
   }
   // Validate luminance against the source background distribution.
   const brightness=()=> (77*out[p]+150*out[p+1]+29*out[p+2])>>8;
   if(mix>=.8&&abs(brightness()-base)>32){
    bad++;
    for(let c=0;c<3;c++)out[p+c]=grid[k][c];
    if(abs(brightness()-base)>32)remain++
   }
  }
  audit.checked++;audit.bands=(audit.bands||0)+1;
  if(bad)audit.repaired++;
  audit.before+=bad;audit.after+=remain;
  if(remain)audit.unresolved++
 }
}
function erase(c,rows,special=[],audit={checked:0,repaired:0,before:0,after:0,unresolved:0}){const flats=[];
 const w=c.width,h=c.height,d=c.getContext('2d').getImageData(0,0,w,h).data,mask=new Uint8Array(w*h);
 const bands=darkBands(d,w,h,rows),plaques=plaqueJobs(d,w,h,rows);
 for(const a of rows){
  if(bands.has(a)||plaques.has(a))continue;
  let pad=a.protectedCell?0:max(2,min(5,round(a.h*.14))),x=max(0,floor(a.x)-pad),y=max(0,floor(a.y)-pad),r=min(w,ceil(a.x+a.w)+pad),b=min(h,ceil(a.y+a.h)+pad);
  if(x>=r||y>=b)continue;
  const samples=[];
  const lum=i=>(77*d[4*i]+150*d[4*i+1]+29*d[4*i+2])>>8;
  for(let i=x;i<r;i++)samples.push(lum(y*w+i),lum((b-1)*w+i));
  samples.sort((a,b)=>a-b);
  const base=samples[floor(samples.length/2)];
  // Fill tight text rows including shadows on low-variation surfaces.
  const range=samples[floor(samples.length*.85)]-samples[floor(samples.length*.15)];
  // On light and textured surfaces mask ink, not the enclosing paragraph.
  if(a.prob&&!a.angle&&!a.protectedCell&&base>175&&range<26&&a.w>3*a.h)flats.push({x,y,r,b}); const linked=a.prob&&!a.angle&&!a.protectedCell&&a.h>h*.045&&rows.some(z=>z!==a&&intersect(a,z)>0);
  const tones=[];
  if(linked)for(let j=y;j<b;j+=3)for(let i=x;i<r;i+=3)tones.push(lum(j*w+i));
  tones.sort((a,b)=>a-b);
  const high=tones[floor(tones.length*.75)],low=tones[floor(tones.length*.15)];
  const linePaper=linked&&high-low>95&&high>155&&base>120?high:0;
  const tight=a.prob&&!a.angle&&!a.manual&&base>=100;
  let dense=a.digit||a.verified||a.ink||a.manual||(a.confidence>=55&&range<46&&a.w>a.h&&a.h<h*.18);
  for(let j=y;j<b;j++)for(let i=x;i<r;i++){
   const k=j*w+i;
   const inner=i>=a.x-1&&i<=a.x+a.w&&j>=a.y-1&&j<=a.y+a.h;
   if(linePaper&&inner){
    if(lum(k)<linePaper-35)mask[k]=1;
    continue
   }
   if(tight&&!a.digit){
    const v=lum(k);
    const top=lum(y*w+i),bottom=lum((b-1)*w+i),fraction=(j-y)/max(1,b-y-1);
    const local=abs(top-bottom)<70?top+(bottom-top)*fraction:base;
    if(abs(v-local)>(inner?24:45))mask[k]=1;
    continue
   }
   if(dense&&inner||dense&&a.prob&&base<95&&range<32&&!a.protectedCell&&j>=a.y+a.h&&lum(k)<base+12||abs(lum(k)-base)>(inner?16:31))mask[k]=1;
  }
 }
 for(const item of special)for(const i of item.dots)mask[i]=1;
 const grow=PixelOps.expand(mask,w,h,Math.max(1,Math.min(3,Math.round(w/720))));
 const original=d.slice();
 const result=diffuse(d,grow,w,h);
 texture(original,result,grow,w,h);
 // Continue vertical fabric texture through lettering on pale paper.
 for(const {x,y,r,b} of flats){
  if(y<5||b+5>=h)continue;
  for(let i=x;i<r;i++){
   const top=(y-4)*w+i,bot=(b+3)*w+i;
   if(grow[top]||grow[bot]||abs(original[4*top+1]-original[4*bot+1])>26)continue;
   for(let j=y;j<b;j++){
    const u=j*w+i,t=(j-y+4)/(b-y+7),weight=min(1,(j-y)/4,(b-1-j)/4,(i-x)/5,(r-1-i)/5);
    const q=j<(y+b)/2?top-(j-y)*w:bot+(b-1-j)*w;
    if(q<w||q>=w*(h-1)||grow[q])continue;
    for(let k=0;k<3;k++){
     const v=4*u+k,l=4*q+k;
     const grain=original[l]-(original[l-4*w]+original[l+4*w])*.5;
     const value=original[4*top+k]*(1-t)+original[4*bot+k]*t+max(-6,min(6,grain))*.65;
     result[v]+=weight*(value-result[v])
    }
   }
  }
 }
 guardSurface(original,result,rows.filter(a=>!bands.has(a)&&!plaques.has(a)),w,h,audit);
 restoreBands(original,result,bands,w,audit);
 restorePlaques(plaques,result,w,audit);return PixelOps.canvas(w,h,result)
}
async function recover(c,rows,exclude,status){
 const all=plan(c),used=[],pending=[],add=[],g=c.getContext('2d'),w=c.width,h=c.height;
 const area=b=>b.w*b.h;
 const touches=(a,b)=>intersect(a,b)>.38*min(area(a),area(b));
 const fits=(a,t)=>intersect(a,t)>.62*area(a)&&t.h<1.42*a.h&&t.w<1.18*a.w;
 const spans=all.filter(a=>a.w>1.42*a.h&&!exclude.some(b=>touches(a,b))).sort((a,b)=>b.strokes-a.strokes);
 const originals=rows.slice();
 let tries=0;
 for(const a of spans){
  if(used.some(b=>touches(a,b)))continue;
  const hits=originals.filter(r=>!r.replaced&&touches(a,r));
  if(hits.length===1&&fits(a,hits[0])&&hits[0].confidence>=76&&hits[0].w>=.87*a.w&&hits[0].h>=a.h*.77){
   const r=hits[0];
   if(a.w>=r.w*.99&&a.h>=r.h*.98)Object.assign(r,a,{ink:true});
   used.push(a);continue
  }
  if(a.h>h*.095||a.strokes<3&&a.w<2*a.h||hits.some(r=>r.w>1.35*a.w&&r.h<=1.3*a.h&&r.confidence>75))continue;
  if(tries>=38){pending.push(a);continue}
  status('글줄 대조 및 확대 인식 '+(++tries)+' / '+min(spans.length,38));
  const crop=g.getImageData(a.x,a.y,a.w,a.h),p=crop.data,values=new Uint8Array(p.length/4),hist=new Uint32Array(256);
  for(let i=0;i<values.length;i++){values[i]=(p[4*i]*77+p[4*i+1]*150+p[4*i+2]*29)>>8;hist[values[i]]++}
  const q=f=>{let k=0;for(let i=0;i<256;i++)if((k+=hist[i])>=values.length*f)return i;return 255};
  const lo=q(.055),hi=q(.945),delta=hi-lo;
  if(delta<42)continue;
  const sub=Engine.make(a.w,a.h);
  for(let i=0;i<values.length;i++){
   const z=(a.invert?hi-values[i]:values[i]-lo)/delta;
   p[4*i]=p[4*i+1]=p[4*i+2]=min(255,max(0,round((z-.18)*420)))
  }
  sub.getContext('2d').putImageData(crop,0,0);
  const factor=min(5,52/a.h,2600/a.w),W=round(a.w*factor),H=round(a.h*factor);
  const input=Engine.make(W+60,H+44),ctx=input.getContext('2d');
  ctx.fillStyle='#fff';ctx.fillRect(0,0,input.width,input.height);
  ctx.drawImage(sub,30,22,W,H);
  let lines=[];
  try{lines=await JiniOCR.read(input,7)}catch{}
  const text=lines.map(r=>r.text).join(' ').trim(),confidence=lines.reduce((n,r)=>n+r.confidence,0)/max(1,lines.length);
  const len=Array.from(text).reduce((n,l)=>n+(/[가-힣]/.test(l)?.95:l===' '?.26:.55),0);
  const fitsText=len*a.h/a.w;
  const plausible=confidence>=(a.strokes>=8&&delta>95?32:55)&&/[가-힣0-9a-zA-Z]/.test(text)&&fitsText>.48&&fitsText<1.65&&(!/^[^가-힣0-9]+$/.test(text)||confidence>=81);
  if(!plausible||hits.length&&hits.every(r=>r.confidence>confidence+12)&&hits.some(r=>fits(a,r))){
   if(!hits.some(r=>fits(a,r)))pending.push(a);
   continue
  }
  if(hits.some(r=>r.w>1.35*a.w&&r.h<1.4*a.h&&r.confidence>=60)){pending.push(a);continue}
  if(hits.some(r=>intersect(r,a)<.45*area(r)&&r.confidence>65)){pending.push(a);continue}
  for(const r of hits)r.replaced=true;
  add.push({...a,text,confidence,ink:true});used.push(a)
 }
 const result=[...add,...originals.filter(r=>!r.replaced&&!add.some(b=>touches(r,b)))].sort((a,b)=>a.y-b.y||a.x-b.x);
 return {rows:result,pending:pending.filter(a=>!result.some(r=>fits(a,r))),more:add.length}
}
window.JiniInk={plan,intersect,erase,recover};
})();
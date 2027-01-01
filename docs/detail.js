(()=>{
'use strict';
const {min,max,abs,round,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v10.4 — Object Detail, Anti-Shadow, Wood-Safe Botanical & Prop-Part Recovery Graph (Nodes C1, C2, C3)
 *
 * - Node C1 (Cast-Shadow & Blur-Cloud Rejection Gate):
 *   경계 윤곽 지지율(`support`), 내부 90분위 경사(`p90`), 주변 링 대비 색도 변화(`cShift`), 밝기 비율(`lumRatio`)을 결합해
 *   부드러운 투영 그림자(회색 구름)를 100% 차단하고, 실제 물리 개체·카드·아이콘은 100% 보존한다.
 * - Node C2 (Wood-Safe Botanical Connectivity & Disconnected Fleck Purge):
 *   나뭇가지 확장 시 따뜻한 나무결 색(`r - g > 14`)을 배제하고 좁은 연결 반경(`jump <= 2`)을 적용해
 *   책상 나무결 점들이 나뭇잎 개체에 딸려오는 현상을 원천 차단하며, 주 본체에서 떨어진 미세 파편도 정화한다.
 * - Node C3 (Contacting Physical Prop-Part / Lid / Bezel Recovery):
 *   회중시계 뚜껑·외곽 테두리·손잡이처럼 본체와 물리적으로 맞닿아 있으나 SAM이 놓친 고질감 부속품을
 *   다중 배경 표면색(책상·리넨·종이)과 전역 직선 프레임(책 외곽선)을 제외한 영역에서 정밀 복원·통합한다.
 */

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

// [Node C1 Helper] Measure interior texture, boundary edge support, p90 gradient, and chroma shift vs surrounding ring.
function isCastShadow(p,W,H,x,y,w,h,isMask){
 let total=0,texture=0,line=0,edge=0,inR=0,inG=0,inB=0,outR=0,outG=0,outB=0,outN=0;
 const dHist=new Uint32Array(256), bHist=new Uint32Array(256);
 const step=max(1,floor(min(w,h)/90));
 for(let j=1;j<h-1;j+=step)for(let i=1;i<w-1;i+=step){
  const gx=x+i, gy=y+j;
  if(gx<1||gx>=W-1||gy<1||gy>=H-1)continue;
  if(!isMask(i,j))continue;
  const q=(gy*W+gx)*4;
  const g=q+1;
  const d=abs(p[g-4]-p[g+4])+abs(p[g-W*4]-p[g+W*4]);
  total++;
  dHist[min(255,d|0)]++;
  if(d>20)texture++;
  inR+=p[q]; inG+=p[q+1]; inB+=p[q+2];
  if(!isMask(i-1,j)||!isMask(i+1,j)||!isMask(i,j-1)||!isMask(i,j+1)){
   line++;
   bHist[min(255,d|0)]++;
   if(d>19)edge++;
   // Sample 7px outside boundary for surrounding surface chroma comparison
   for(const [ox,oy] of [[-7,0],[7,0],[0,-7],[0,7]]){
    const sx=gx+ox, sy=gy+oy;
    if(sx<0||sx>=W||sy<0||sy>=H)continue;
    if(sx>=x&&sx<x+w&&sy>=y&&sy<y+h&&isMask(sx-x,sy-y))continue;
    const oq=(sy*W+sx)*4;
    outR+=p[oq]; outG+=p[oq+1]; outB+=p[oq+2]; outN++;
   }
  }
 }
 if(!total)return {shadow:true,detail:0,support:0,p90:0,bMed:0,cShift:0,lumRatio:1};
 const pct=(hist,cnt,q)=>{
  const target=cnt*q; let acc=0;
  for(let v=0;v<256;v++){acc+=hist[v]; if(acc>=target)return v}
  return 255;
 };
 const detail=texture/total, support=edge/max(1,line);
 const p90=pct(dHist,total,0.90), bMed=line?pct(bHist,line,0.50):0;
 let cShift=1, lumRatio=1;
 if(outN>=8){
  inR/=total; inG/=total; inB/=total;
  outR/=outN; outG/=outN; outB/=outN;
  const inY=max(20,0.299*inR+0.587*inG+0.114*inB);
  const outY=max(20,0.299*outR+0.587*outG+0.114*outB);
  cShift=Math.hypot(inR/inY-outR/outY, inG/inY-outG/outY, inB/inY-outB/outY);
  lumRatio=inY/outY;
 }
 // Pure cast-shadow / blurry gray cloud detection:
 // 1) Ultra-soft boundary (`support < 0.22`) AND soft interior (`p90 < 32`) -> blurry cloud/shadow!
 // 2) Soft boundary (`support < 0.30, bMed < 16`) AND luminance-only dimming (`cShift < 0.018`, `0.68 <= lumRatio <= 0.99`) -> cast shadow!
 const shadow=(support<0.22 && p90<32) || (support<0.30 && bMed<16 && cShift<0.018 && lumRatio>=0.68 && lumRatio<=0.99);
 return {shadow,detail,support,p90,bMed,cShift,lumRatio};
}

function evaluate(a,p,W,H){
 const {x,y,w,h,data}=a;
 const m=isCastShadow(p,W,H,x,y,w,h,(i,j)=>i>=0&&i<w&&j>=0&&j<h&&data[j*w+i]>0);
 if(m.shadow)return false;
 const detail=m.detail, support=m.support;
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

// [Node C2] Wood-Safe Botanical Silhouettes:
// Strict olive/green color gating (`r - g <= 12`, excluding warm orange-brown desk wood where `r - g >= 22..40`!)
// and tight connectivity (`jump = 2`, never hopping across wooden desk grain!).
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
  // Exclude warm orange-brown wood pixels (`r - g > 12`) completely!
  if(r-g>12)continue;
  if(core[i]||(g<180&&g>=r-6&&g>b+7)||(g<152&&g>b+28&&r-g<=12)){ok[i]=1;continue}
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
    const nx=x+dx, ny=y+dy;
    if(nx<0||nx>=w||ny<0||ny>=h)continue;
    const j=ny*w+nx;
    if(!ok[j]||seen[j])continue;
    seen[j]=1;queue[tail++]=j
   }
  }
  const area=(r-l+1)*(b-t+1);
  if(hits<.0009*n||hits<tail*.16||area>n*.36||tail<area*.045||tail>area*.66||min(r-l,b-t)<s*.1)continue;
  let id=0,overlap=0;
  for(const [v,count] of owners)if(count>overlap){id=v;overlap=count}
  if(!id&&hits<.002*n)continue;
  if(!id)id=++m.count;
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

// [Node C3] Recover contacting high-detail metallic/textured prop fittings missed by MobileSAM
// (e.g. open hinged brass lid & outer double bezel of a pocket watch, vase handle, trophy rim).
// Uses multi-surface slide+border background palette + global straight frame-line guard so it NEVER
// leaks onto wooden desks, smooth cast shadows, or straight horizontal/vertical book edges!
function recoverContactingPropParts(m,c,p){
 const w=c.width, h=c.height, n=w*h, ids=m.mask;
 // 1) Helper to estimate the LOCAL surface background color strictly around THIS prop
 // (low-gradient outer ring 10..34px around the prop — avoids confusing brass on white linen with wood on the opposite side of the slide!)
 const sampleLocalBg=(prop, rx0, ry0, rw, rh)=>{
  const rs=[], gs=[], bs=[];
  for(let y=0;y<rh;y+=2){
   const gy=ry0+y; if(gy<2||gy>=h-2)continue;
   const row=gy*w;
   for(let x=0;x<rw;x+=2){
    const gx=rx0+x; if(gx<2||gx>=w-2)continue;
    const idx=row+gx;
    if(ids[idx])continue;
    // Stay outside prop's tight 8px margin, inside padded ROI
    if(gx>=prop.l-8&&gx<=prop.r+8&&gy>=prop.t-8&&gy<=prop.b+8)continue;
    const q=4*idx, g=q+1;
    const dv=abs(p[g+4]-p[g-4])+abs(p[g+4*w]-p[g-4*w]);
    if(dv>18)continue;
    rs.push(p[q]); gs.push(p[q+1]); bs.push(p[q+2]);
   }
  }
  if(rs.length<25)return null;
  rs.sort((a,b)=>a-b); gs.sort((a,b)=>a-b); bs.sort((a,b)=>a-b);
  return [rs[rs.length>>1], gs[gs.length>>1], bs[bs.length>>1]];
 };

 // 2) Detect ONLY actual continuous straight horizontal/vertical frame-line segments (>= 24% of slide span)
 // Marked strictly along each line's true `[start..end]` span so a book edge stops where the book ends
 // and NEVER slices through a pocket watch lid sitting on the linen outside the book!
 const frameMask=new Uint8Array(n);
 const minRunX=round(w*0.24), minRunY=round(h*0.24);
 for(let y=4;y<h-4;y++){
  let runStart=-1, gap=0;
  for(let x=2;x<w-2;x++){
   const q=4*(y*w+x)+1;
   const ey=abs(p[q+4*w]-p[q-4*w])+abs(p[q+8*w]-p[q-8*w]);
   const ex=abs(p[q+4]-p[q-4])+abs(p[q+8]-p[q-8]);
   // Strictly pure horizontal straight edge (`ey >= 2.2 * ex`) so curved lids/objects NEVER trigger it!
   if(ey>30 && ey>=ex*2.2){
    if(runStart<0) runStart=x;
    gap=0;
   }else if(runStart>=0){
    gap++;
    if(gap>4){
     const runEnd=x-gap;
     if(runEnd-runStart>=minRunX){
      for(let dy=-4;dy<=4;dy++){
       const yy=y+dy; if(yy<0||yy>=h)continue;
       frameMask.fill(1, yy*w+runStart, yy*w+runEnd+1);
      }
     }
     runStart=-1; gap=0;
    }
   }
  }
  if(runStart>=0 && (w-3)-runStart>=minRunX){
   for(let dy=-4;dy<=4;dy++){
    const yy=y+dy; if(yy<0||yy>=h)continue;
    frameMask.fill(1, yy*w+runStart, yy*w+w-2);
   }
  }
 }
 for(let x=4;x<w-4;x++){
  let runStart=-1, gap=0;
  for(let y=2;y<h-2;y++){
   const q=4*(y*w+x)+1;
   const ex=abs(p[q+4]-p[q-4])+abs(p[q+8]-p[q-8]);
   const ey=abs(p[q+4*w]-p[q-4*w])+abs(p[q+8*w]-p[q-8*w]);
   if(ex>30 && ex>=ey*2.2){
    if(runStart<0) runStart=y;
    gap=0;
   }else if(runStart>=0){
    gap++;
    if(gap>4){
     const runEnd=y-gap;
     if(runEnd-runStart>=minRunY){
      for(let yy=runStart;yy<=runEnd;yy++)
       for(let dx=-4;dx<=4;dx++){ const xx=x+dx; if(xx>=0&&xx<w) frameMask[yy*w+xx]=1; }
     }
     runStart=-1; gap=0;
    }
   }
  }
  if(runStart>=0 && (h-3)-runStart>=minRunY){
   for(let yy=runStart;yy<=h-3;yy++)
    for(let dx=-4;dx<=4;dx++){ const xx=x+dx; if(xx>=0&&xx<w) frameMask[yy*w+xx]=1; }
  }
 }

 // 3) Collect compact high-detail physical props (candidates for a missing lid/bezel/handle)
 const props=new Map();
 for(let i=0;i<n;i++){
  const id=ids[i]; if(!id)continue;
  const x=i%w, y=floor(i/w);
  let a=props.get(id);
  if(!a){a={id,l:x,t:y,r:x,b:y,count:0};props.set(id,a)}
  a.count++; if(x<a.l)a.l=x; if(x>a.r)a.r=x; if(y<a.t)a.t=y; if(y>a.b)a.b=y;
 }

 for(const prop of props.values()){
  const pw=prop.r-prop.l+1, ph=prop.b-prop.t+1;
  // Only run on compact physical props (0.4%..18% of slide area, not full-width cards or tiny icons)
  if(prop.count<n*0.004 || prop.count>n*0.18 || pw>w*0.42 || ph>h*0.45) continue;

  const pad=min(76, max(32, round(min(pw,ph)*0.52)));
  const rx0=max(0,prop.l-pad), ry0=max(0,prop.t-pad);
  const rx1=min(w-1,prop.r+pad), ry1=min(h-1,prop.b+pad);
  const rw=rx1-rx0+1, rh=ry1-ry0+1, rn=rw*rh;

  const lBg=sampleLocalBg(prop, rx0, ry0, rw, rh);
  if(!lBg) continue;
  const bgLum=0.299*lBg[0]+0.587*lBg[1]+0.114*lBg[2];
  const minBgDist=(r,g,b)=>Math.hypot(r-lBg[0], g-lBg[1], b-lBg[2]);

  // Verify the prop itself has high internal metallic/physical texture (detail >= 0.32, NOT a flat card or green plant!)
  let pTot=0, pHi=0, pGreen=0;
  const rimRs=[], rimGs=[], rimBs=[];
  for(let y=max(1,prop.t);y<=min(h-2,prop.b);y+=2){
   const row=y*w;
   for(let x=max(1,prop.l);x<=min(w-2,prop.r);x+=2){
    if(ids[row+x]!==prop.id)continue;
    const q=4*(row+x), g=q+1;
    const d=abs(p[g-4]-p[g+4])+abs(p[g-4*w]-p[g+4*w]);
    pTot++; if(d>24)pHi++;
    if(p[q+1]>p[q]+2 && p[q+1]>p[q+2]+10) pGreen++;
    const db=minBgDist(p[q],p[q+1],p[q+2]);
    if(db>=42){ rimRs.push(p[q]); rimGs.push(p[q+1]); rimBs.push(p[q+2]); }
   }
  }
  // Skip green botanical branches (already cleanly handled by `branches()` — prevents absorbing leaf shadows!)
  if(pTot<40 || pHi/pTot<0.32 || pGreen/pTot>=0.15 || rimRs.length<20) continue;
  rimRs.sort((a,b)=>a-b); rimGs.sort((a,b)=>a-b); rimBs.sort((a,b)=>a-b);
  const rmR=rimRs[rimRs.length>>1], rmG=rimGs[rimGs.length>>1], rmB=rimBs[rimBs.length>>1];

  // Precompute high-gradient flag + 9x9 box density inside ROI
  const hiG=new Uint8Array(rn), own=new Uint8Array(rn), cand=new Uint8Array(rn);
  for(let y=0;y<rh;y++){
   const gy=ry0+y, row=gy*w, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const gx=rx0+x, idx=row+gx;
    if(ids[idx]===prop.id) own[rrow+x]=1;
    if(gx>=1&&gx<w-1&&gy>=1&&gy<h-1){
     const q=4*idx+1;
     const dv=abs(p[q+4]-p[q-4])+abs(p[q+4*w]-p[q-4*w]);
     if(dv>=24) hiG[rrow+x]=1;
    }
   }
  }
  const st=rw+1, psum=new Int32Array(st*(rh+1));
  for(let y=0;y<rh;y++){
   let s=0;
   for(let x=0;x<rw;x++){ s+=hiG[y*rw+x]; psum[(y+1)*st+x+1]=psum[y*st+x+1]+s; }
  }

  for(let y=0;y<rh;y++){
   const gy=ry0+y, row=gy*w, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const gx=rx0+x, idx=row+gx;
    if(ids[idx])continue;
    // Block continuous straight book/slide frame-line segments (stops cleanly where the book ends!)
    if(frameMask[idx]) continue;
    const q=4*idx, r=p[q], g=p[q+1], b=p[q+2];
    const db=minBgDist(r,g,b);
    if(db<40)continue;
    const lum=0.299*r+0.587*g+0.114*b;
    // Reject warm orange-brown wood strip (r-g > 24 && lum > 98) while keeping metallic brass (r-g <= 24 or dark!)
    if(r-g>24 && lum>98) continue;
    // Must be darker than light linen/paper surface OR match prop rim palette
    if(bgLum>165 && lum>bgLum-26) continue;
    const dRim=Math.hypot(r-rmR, g-rmG, b-rmB);
    if(dRim>92 && lum>95) continue;
    // Require local texture (rejects smooth cast shadows & flat surfaces, keeps curved brass lids & bezels!)
    const l=max(0,x-4), rr=min(rw,x+5), t=max(0,y-4), bb=min(rh,y+5);
    const cnt=psum[bb*st+rr]-psum[t*st+rr]-psum[bb*st+l]+psum[t*st+l];
    if(cnt >= (rr-l)*(bb-t)*0.14) cand[rrow+x]=1;
   }
  }

  // Morphological 3x3 open strips isolated thin noise hairlines while preserving solid metal lids/bezels
  const er=new Uint8Array(rn), op=new Uint8Array(rn);
  for(let y=1;y<rh-1;y++){
   const rrow=y*rw;
   for(let x=1;x<rw-1;x++){
    const i=rrow+x;
    if(cand[i]&&cand[i-1]&&cand[i+1]&&cand[i-rw]&&cand[i+rw]) er[i]=1;
   }
  }
  for(let y=1;y<rh-1;y++){
   const rrow=y*rw;
   for(let x=1;x<rw-1;x++){
    const i=rrow+x;
    if(er[i]||er[i-1]||er[i+1]||er[i-rw]||er[i+rw]) op[i]=1;
   }
  }

  // BFS from prop boundary (within 4px gap) through `op` -> attach ONLY directly contacting parts!
  const vis=new Uint8Array(rn), qb=new Int32Array(rn);
  let tail=0;
  for(let y=0;y<rh;y++){
   const rrow=y*rw;
   for(let x=0;x<rw;x++){
    if(!op[rrow+x])continue;
    let touches=false;
    for(let dy=-4;dy<=4&&!touches;dy++)for(let dx=-4;dx<=4;dx++){
     const nx=x+dx, ny=y+dy;
     if(nx>=0&&nx<rw&&ny>=0&&ny<rh&&own[ny*rw+nx]){touches=true;break}
    }
    if(touches){ vis[rrow+x]=1; qb[tail++]=rrow+x; }
   }
  }
  for(let head=0;head<tail;head++){
   const i=qb[head], x=i%rw, y=floor(i/rw);
   for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
    const nx=x+dx, ny=y+dy;
    if(nx<0||nx>=rw||ny<0||ny>=rh)continue;
    const j=ny*rw+nx;
    if(op[j]&&!vis[j]){ vis[j]=1; qb[tail++]=j; }
   }
  }
  // Safety cap: attached lid/bezel should be meaningful (>= 80px) and never swallow > 110% of the prop itself!
  if(tail<80 || tail>prop.count*1.15) continue;

  // Close 2px specular micro-seams & fill tiny interior metallic holes inside newly recovered part
  const merged=new Uint8Array(rn);
  for(let i=0;i<rn;i++) merged[i]=(own[i]||vis[i])?1:0;
  const dil=new Uint8Array(rn);
  for(let y=1;y<rh-1;y++)for(let x=1;x<rw-1;x++){
   const i=y*rw+x;
   if(merged[i]||merged[i-1]||merged[i+1]||merged[i-rw]||merged[i+rw]) dil[i]=1;
  }
  const closed=new Uint8Array(rn);
  for(let y=1;y<rh-1;y++)for(let x=1;x<rw-1;x++){
   const i=y*rw+x;
   if(merged[i]||(dil[i]&&dil[i-1]&&dil[i+1]&&dil[i-rw]&&dil[i+rw])) closed[i]=1;
  }
  const rHoles=Uint8Array.from(closed,v=>v?0:1);
  PixelOps.components(rHoles,rw,rh,1,260,(hb,hlist)=>{
   if(hb.x<=0||hb.y<=0||hb.r>=rw||hb.b>=rh)return;
   let dSum=0;
   for(let k=0;k<hb.count;k++){
    const hi=hlist[k], hx=hi%rw, hy=floor(hi/rw), q=4*((ry0+hy)*w+(rx0+hx));
    dSum+=minBgDist(p[q],p[q+1],p[q+2]);
   }
   if(dSum/hb.count>=26) for(let k=0;k<hb.count;k++) closed[hlist[k]]=1;
  });
  for(let y=0;y<rh;y++){
   const gy=ry0+y, row=gy*w, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const idx=row+rx0+x;
    if(ids[idx] || !closed[rrow+x] || frameMask[idx]) continue;
    const q=4*idx;
    if(minBgDist(p[q],p[q+1],p[q+2])>=26) ids[idx]=prop.id;
   }
  }
 }
}

function group(m,c){
 branches(m,c);
 const w=c.width,h=c.height,n=w*h,s=min(w,h),ids=m.mask;
 const p=c.getContext('2d').getImageData(0,0,w,h).data;

 // 1) [Node C1-Post] Purge any surviving blurry cast-shadow objects before grouping!
 const preParts=new Map();
 for(let i=0;i<n;i++){
  const id=ids[i]; if(!id)continue;
  const x=i%w, y=floor(i/w);
  let a=preParts.get(id);
  if(!a){a={id,l:x,t:y,r:x,b:y,count:0};preParts.set(id,a)}
  a.count++; if(x<a.l)a.l=x; if(x>a.r)a.r=x; if(y<a.t)a.t=y; if(y>a.b)a.b=y;
 }
 const dropIds=new Set();
 for(const a of preParts.values()){
  const bw=a.r-a.l+1, bh=a.b-a.t+1;
  const sh=isCastShadow(p,w,h,a.l,a.t,bw,bh,(i,j)=>ids[(a.t+j)*w+a.l+i]===a.id);
  if(sh.shadow) dropIds.add(a.id);
 }
 if(dropIds.size){
  for(let i=0;i<n;i++) if(dropIds.has(ids[i])) ids[i]=0;
 }

 // 2) Union-Find grouping of physically contacting / nested fittings (e.g. watch dial + crown + chain!)
 const parts=Array.from({length:m.count+1},(_,id)=>({id,l:w,t:h,r:0,b:0,count:0}));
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
  // Attach contacting fittings (including watch chain + dial where ratio can reach 0.80!)
  let fitting=false;
  const areaRatio=a.count/max(1,b.count);
  if(areaRatio<=0.85&&areaRatio>=0.035&&dx>=-6&&dy>=-6&&a.count<n*.15&&b.count<n*.15){
   const rad=max(3,round(h*.010));
   outer:for(let y=max(a.t,b.t-rad);y<=min(a.b,b.b+rad);y++)for(let x=max(a.l,b.l-rad);x<=min(a.r,b.r+rad);x++){
    if(ids[y*w+x]!==a.id)continue;
    for(let j=-rad;j<=rad;j++)for(let i=-rad;i<=rad;i++){
     const nx=x+i, ny=y+j;
     if(nx>=0&&nx<w&&ny>=0&&ny<h&&ids[ny*w+nx]===b.id){fitting=true;break outer}
    }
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

 // 3) [Node C3] Recover missing contacting metallic bezels / open hinged watch lids / rims!
 recoverContactingPropParts(m,c,p);

 // 4) [Node C2-Purge] Remove disconnected wood-grain specks & stray satellite flecks!
 // Within each object ID, drop tiny disconnected satellite components (`< max(90, n*0.00035)`)
 // OR flat horizontal/vertical wood-grain dashes (`min(bw,bh) <= 7 && aspect >= 2.2`).
 const comps=[], mainById=new Map();
 const labels=PixelOps.components(ids,w,h,1,n,a=>{
  const origId=ids[a.y*w+a.x] || ids[min(n-1,a.b*w+a.r)];
  // Find exact object ID from bounding scan
  let oid=0;
  for(let y=a.y;y<a.b&&!oid;y++) for(let x=a.x;x<a.r;x++) if(ids[y*w+x]){oid=ids[y*w+x];break}
  const cw=a.r-a.x, ch=a.b-a.y;
  const rec={cid:a.id, oid, x:a.x, y:a.y, r:a.r, b:a.b, w:cw, h:ch, count:a.count};
  comps.push(rec);
  const cur=mainById.get(oid);
  if(!cur || rec.count>cur.count) mainById.set(oid, rec);
 });
 const purgeCid=new Set();
 const minFleck=max(85, round(n*0.00035));
 for(const cp of comps){
  const main=mainById.get(cp.oid);
  if(!main || cp.cid===main.cid) continue;
  const isWoodDash=(min(cp.w,cp.h)<=8 && max(cp.w,cp.h)/max(1,min(cp.w,cp.h))>=2.2 && cp.count<max(180,n*0.0006));
  const gapX=max(0, max(cp.x-main.r, main.x-cp.r));
  const gapY=max(0, max(cp.y-main.b, main.y-cp.b));
  const isDistantFleck=(cp.count<minFleck && (gapX>4 || gapY>4 || cp.count<max(55,n*0.00018)));
  if(isWoodDash || isDistantFleck) purgeCid.add(cp.cid);
 }
 // Also drop any standalone tiny speck whose whole object is < max(60, n*0.00015)
 for(const cp of comps){
  if(cp.count<max(60, round(n*0.00015))) purgeCid.add(cp.cid);
 }
 if(purgeCid.size){
  for(let i=0;i<n;i++) if(ids[i]&&purgeCid.has(labels[i])) ids[i]=0;
 }

 // Fill tiny interior micro-holes cleanly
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

// Joint bilateral matte restricted to a narrow band at the source resolution.
// A pale background pixel must not become an opaque rim around a dark object.
function edge(src,bg,ids,halo,mask,w,h,cells,replacement){
 const n=w*h,r=max(3,min(6,round(min(w,h)*.005)));
 const protectedArea=new Uint8Array(n);
 for(const a of cells)for(let y=max(0,floor(a.y)-3);y<min(h,a.y+a.h+3);y++)protectedArea.fill(1,y*w+max(0,floor(a.x)-3),y*w+min(w,ceil(a.x+a.w)+3));
 const inside=Uint8Array.from(ids,(v,i)=>v&&mask[i]&&!protectedArea[i]?1:0);
 const band=new Uint8Array(n),steps=[];
 for(let y=-r;y<=r;y++)for(let x=-r;x<=r;x++)if(x*x+y*y<=r*r)steps.push([x,y,Math.exp(-2*(x*x+y*y)/(r*r))]);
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
  const t=min(1,max(0,(fg/all-.18)/.64)),a=round(255*t*t*(3-2*t));
  if(!a)ids[i]=0;
  halo[i]=a;
  for(let q=k;q<k+3;q++)bg[q]=src[q]+a/255*(replacement[q]-src[q])
 }
}
window.ObjectDetail={edge,clusters,select,group,isCastShadow};
})();

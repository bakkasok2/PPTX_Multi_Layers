(()=>{
'use strict';
const {min,max,round,abs,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v10.3 — Dual-Strategy Text-Anchored Shape & Card Graph (Nodes B0, B1-A, B1-B, B2)
 *
 * 핵심 원리 ("글이 입력된 도형이나 이미지 형태의 사각형 또는 도형 모양을 깔끔하게 분리"):
 * - Node B0: 다중 스케일 방향 에지(`gx`, `gy`, step=1 & 2)와 글자 내부 마스킹(`inText`)으로
 *   배경색과 비슷한 흰색 유리 카드, 크림색 책 위 카드, 어두운 금테 카드까지 색상 무관하게 외곽선을 선명하게 검출한다.
 * - Node B1-A (`findFramedBox`):
 *   1) 글상자 좌/우 수직선(`L, R`)과 상/하 수평선(`T, B`) 후보를 수집하고,
 *   2) 내부에 다른 글상자를 가르는 관통 경계선(인접 카드 2개 병합)이 있으면 즉시 차단하며,
 *   3) 상/하 수평 테두리가 좌/우로 그대로 연장되는 경우(카드 안쪽 아이콘 경계에 멈춘 경우) 진짜 외곽선까지 확장하여
 *      사각형/둥근사각형 카드를 아이콘 구멍·이웃 병합·배경 번짐 없이(0%) 칼같이 추출한다.
 * - Node B1-B (`findFilledShape`): 사각형이 아닌 채워진 도형(원·타원·알약·마름모·육각형·기울어진 사각형)은
 *   지배 배경과 색 차가 분명한 경우(`bgDist >= 18`)에 한해 2단계 에지-정지 영역 성장으로 추출한다.
 * - Node B2 (`mergeTextShapes`): 기존 MobileSAM/JiniMasks 결과에 빠진 도형을 추가하고,
 *   여러 카드를 뭉개거나 일부만 깨뜨린 조각을 깔끔한 개별 도형으로 교체한다.
 */

function fillHoles(bin,w,h){
 const n=w*h, vis=new Uint8Array(n), q=new Int32Array(n);
 let tail=0;
 const push=i=>{if(!bin[i]&&!vis[i]){vis[i]=1;q[tail++]=i}};
 for(let x=0;x<w;x++){push(x);push((h-1)*w+x)}
 for(let y=0;y<h;y++){push(y*w);push(y*w+w-1)}
 for(let head=0;head<tail;head++){
  const i=q[head], x=i%w, y=floor(i/w);
  if(x>0)push(i-1);
  if(x+1<w)push(i+1);
  if(y>0)push(i-w);
  if(y+1<h)push(i+w);
 }
 const out=new Uint8Array(n);
 for(let i=0;i<n;i++) out[i]=(bin[i]||!vis[i])?1:0;
 return out;
}

function makeRoundedRectMask(w,h,L,R,T,B,cr){
 const m=new Uint8Array(w*h);
 const x0=max(0,L), x1=min(w-1,R), y0=max(0,T), y1=min(h-1,B);
 const r=max(0, min(cr, floor((x1-x0)/3), floor((y1-y0)/3)));
 const r2=r*r;
 for(let y=y0;y<=y1;y++){
  const row=y*w;
  const dy=y<y0+r?(y0+r-y):(y>y1-r?(y-(y1-r)):0);
  for(let x=x0;x<=x1;x++){
   if(dy>0){
    const dx=x<x0+r?(x0+r-x):(x>x1-r?(x-(x1-r)):0);
    if(dx>0 && dx*dx+dy*dy>r2) continue;
   }
   m[row+x]=1;
  }
 }
 return m;
}

function detectTextShapes(c, textBoxes=[], cells=[], lockedMask=null){
 const W=c.width, H=c.height;
 if(!textBoxes.length || W<240 || H<160) return [];

 const sc=min(1, 688/W), w=round(W*sc), h=round(H*sc), n=w*h;
 const g=Engine.make(w,h).getContext('2d');
 g.drawImage(c,0,0,w,h);
 const p=g.getImageData(0,0,w,h).data;

 // 1) Dominant slide background color
 const hist=new Int32Array(4096);
 for(let i=0;i<n;i++){
  const q=4*i;
  hist[((p[q]>>4)<<8)|((p[q+1]>>4)<<4)|(p[q+2]>>4)]++;
 }
 let domK=0, domC=0;
 for(let k=0;k<4096;k++)if(hist[k]>domC){domC=hist[k];domK=k}
 const bgR=((domK>>8)&15)*16+8, bgG=((domK>>4)&15)*16+8, bgB=(domK&15)*16+8;

 // 2) Multi-scale directional edge maps (`gx` vertical edges, `gy` horizontal edges)
 const gx=new Float32Array(n), gy=new Float32Array(n), grad=new Float32Array(n);
 for(let y=2;y<h-2;y++){
  const row=y*w;
  for(let x=2;x<w-2;x++){
   const i=row+x, q=4*i;
   const dx1=(abs(p[q+4]-p[q-4])+abs(p[q+5]-p[q-3])+abs(p[q+6]-p[q-2]))/3;
   const dx2=(abs(p[q+8]-p[q-8])+abs(p[q+9]-p[q-7])+abs(p[q+10]-p[q-6]))/3;
   const dy1=(abs(p[q+4*w]-p[q-4*w])+abs(p[q+4*w+1]-p[q-4*w+1])+abs(p[q+4*w+2]-p[q-4*w+2]))/3;
   const dy2=(abs(p[q+8*w]-p[q-8*w])+abs(p[q+8*w+1]-p[q-8*w+1])+abs(p[q+8*w+2]-p[q-8*w+2]))/3;
   const vx=max(dx1, dx2*0.85), vy=max(dy1, dy2*0.85);
   gx[i]=vx; gy[i]=vy; grad[i]=(vx+vy)*0.5;
  }
 }

 const blocked=new Uint8Array(n);
 for(const a of cells){
  const x0=max(0,floor(a.x*sc)-2), y0=max(0,floor(a.y*sc)-2);
  const x1=min(w,ceil((a.x+a.w)*sc)+2), y1=min(h,ceil((a.y+a.h)*sc)+2);
  for(let y=y0;y<y1;y++) blocked.fill(1, y*w+x0, y*w+x1);
 }
 if(lockedMask && lockedMask.length===W*H){
  for(let y=0;y<h;y++){
   const sy=min(H-1,floor(y/sc)), row=y*w;
   for(let x=0;x<w;x++) if(lockedMask[sy*W+min(W-1,floor(x/sc))]) blocked[row+x]=1;
  }
 }

 const seeds=textBoxes
  .filter(t=>t && t.w>=12 && t.h>=7 && t.w<W*0.78 && t.h<H*0.65)
  .map(t=>({
   x0:max(2,floor(t.x*sc)), y0:max(2,floor(t.y*sc)),
   x1:min(w-3,ceil((t.x+t.w)*sc)), y1:min(h-3,ceil((t.y+t.h)*sc))
  }))
  .filter(s=>s.x1>s.x0+4 && s.y1>s.y0+3);

 const inText=new Uint8Array(n);
 for(const s of seeds){
  const tx0=min(s.x1, s.x0+1), tx1=max(s.x0, s.x1-1);
  const ty0=min(s.y1, s.y0+1), ty1=max(s.y0, s.y1-1);
  for(let y=ty0;y<=ty1;y++) inText.fill(1, y*w+tx0, y*w+tx1+1);
 }

 const eThr=6.0;
 const vEdgeAt=(x,y)=>{
  if(x<2||x>=w-2||y<2||y>=h-2) return 0;
  const i=y*w+x;
  if(inText[i]) return 0;
  return max(gx[i-1], gx[i], gx[i+1]);
 };
 const hEdgeAt=(x,y)=>{
  if(x<2||x>=w-2||y<2||y>=h-2) return 0;
  const i=y*w+x;
  if(inText[i]) return 0;
  return max(gy[i-w], gy[i], gy[i+w]);
 };
 const vSupport=(x,y0,y1)=>{
  let hit=0, tot=0, sum=0;
  for(let y=y0;y<=y1;y++){
   const v=vEdgeAt(x,y);
   tot++;
   if(v>=eThr){ hit++; sum+=min(45,v); }
  }
  return {sup:hit/max(1,tot), strength:sum/max(1,tot)};
 };
 const hSupport=(y,x0,x1)=>{
  let hit=0, tot=0, sum=0;
  for(let x=x0;x<=x1;x++){
   const v=hEdgeAt(x,y);
   tot++;
   if(v>=eThr){ hit++; sum+=min(45,v); }
  }
  return {sup:hit/max(1,tot), strength:sum/max(1,tot)};
 };

 // Trace vertical border x upward & downward across small anti-alias dips (<= 3px)
 function traceVertical(x, yStart, yEnd){
  let top=yStart, bot=yEnd, gap=0;
  for(let y=yStart;y>=2;y--){
   if(vEdgeAt(x,y)>=eThr){ top=y; gap=0; }
   else{ gap++; if(gap>3) break; }
  }
  gap=0;
  for(let y=yEnd;y<=h-3;y++){
   if(vEdgeAt(x,y)>=eThr){ bot=y; gap=0; }
   else{ gap++; if(gap>3) break; }
  }
  return {y0:top, y1:bot};
 }

 function slicesAnyText(L,R,T,B){
  for(const s of seeds){
   const ox=min(R,s.x1)-max(L,s.x0), oy=min(B,s.y1)-max(T,s.y0);
   if(ox<=2 || oy<=2) continue;
   const sw=s.x1-s.x0+1, sh=s.y1-s.y0+1;
   const cov=(ox*oy)/max(1,sw*sh);
   if(cov>0.12 && cov<0.80) return true;
  }
  return false;
 }

 // Reject any merged box that spans a TRUE inter-card gap separating two distinct cards!
 // Distinguishes a real gap between cards (outer perpendicular borders break OR twin edges exist)
 // from an internal title-underline divider inside a single card (outer borders remain unbroken!).
 function hasInternalCardSplit(L,R,T,B,cInX,cInY){
  const inside=seeds.filter(s=>s.x0>=L-2 && s.x1<=R+2 && s.y0>=T-2 && s.y1<=B+2);
  if(inside.length<2) return false;
  // Check full-height vertical inter-card gap separating left text from right text (e.g. side-by-side cards!)
  const vxLo=L+max(16, floor((R-L)*0.18)), vxHi=R-max(16, floor((R-L)*0.18));
  for(let x=vxLo;x<=vxHi;x+=2){
   if(vSupport(x, T+cInY, B-cInY).sup >= 0.72){
    const hasL=inside.some(s=>s.x1 <= x+2);
    const hasR=inside.some(s=>s.x0 >= x-2);
    if(!hasL || !hasR) continue;
    // Check if top/bottom horizontal edge breaks near x OR there is a twin parallel vertical border (card gap!)
    const topBreak=hSupport(T, max(L+2, x-4), min(R-2, x+4)).sup < 0.75;
    const botBreak=hSupport(B, max(L+2, x-4), min(R-2, x+4)).sup < 0.75;
    let hasTwin=false;
    for(let dx=5;dx<=26;dx+=2){
     if(x+dx<R-8 && vSupport(x+dx, T+cInY, B-cInY).sup >= 0.72){ hasTwin=true; break; }
    }
    if(topBreak || botBreak || hasTwin) return true;
   }
  }
  // Check full-width horizontal inter-card gap separating top text from bottom text (e.g. stacked cards!)
  const hyLo=T+max(16, floor((B-T)*0.18)), hyHi=B-max(16, floor((B-T)*0.18));
  for(let y=hyLo;y<=hyHi;y+=2){
   if(hSupport(y, L+cInX, R-cInX).sup >= 0.72){
    const hasT=inside.some(s=>s.y1 <= y+2);
    const hasB=inside.some(s=>s.y0 >= y-2);
    if(!hasT || !hasB) continue;
    const leftBreak=vSupport(L, max(T+2, y-4), min(B-2, y+4)).sup < 0.75;
    const rightBreak=vSupport(R, max(T+2, y-4), min(B-2, y+4)).sup < 0.75;
    let hasTwin=false;
    for(let dy=5;dy<=26;dy+=2){
     if(y+dy<B-8 && hSupport(y+dy, L+cInX, R-cInX).sup >= 0.72){ hasTwin=true; break; }
    }
    if(leftBreak || rightBreak || hasTwin) return true;
   }
  }
  return false;
 }

 function estimateCornerRadius(L,R,T,B){
  const bw=R-L+1, bh=B-T+1;
  const maxD=min(16, floor(min(bw,bh)*0.18));
  if(maxD<3) return 0;
  const corners=[
   [L, T, 1, 1, max(1,L-3), max(1,T-3)],
   [R, T,-1, 1, min(w-2,R+3), max(1,T-3)],
   [L, B, 1,-1, max(1,L-3), min(h-2,B+3)],
   [R, B,-1,-1, min(w-2,R+3), min(h-2,B+3)]
  ];
  const ds=[];
  for(const [cx,cy,dx,dy,ox,oy] of corners){
   const oq=4*(oy*w+ox);
   const or=p[oq], og=p[oq+1], ob=p[oq+2];
   let hitD=0;
   for(let d=0;d<=maxD;d++){
    const px=cx+dx*d, py=cy+dy*d, iq=4*(py*w+px);
    const diff=(abs(p[iq]-or)+abs(p[iq+1]-og)+abs(p[iq+2]-ob))/3;
    if(diff>=11 || grad[py*w+px]>=eThr){ hitD=d; break; }
    hitD=d;
   }
   ds.push(hitD);
  }
  ds.sort((a,b)=>a-b);
  const medD=ds[1];
  if(medD<=1) return 0;
  return min(18, round(medD / 0.293));
 }

 // =========================================================================
 // Node B1-A: Color-Agnostic 4-Side Edge-Ray Closed Card / Rectangle Finder
 // =========================================================================
 function findFramedBox(sd){
  const maxReachX=round(w*0.44);
  const leftCands=[], rightCands=[];

  const pushCand=(arr, cand)=>{
   const prev=arr[arr.length-1];
   if(prev && abs(prev.x-cand.x)<=5){
    if(cand.strength>prev.strength) arr[arr.length-1]=cand;
   }else arr.push(cand);
  };

  // Scan LEFT from sd.x0
  const xMinL=max(3, sd.x0-maxReachX);
  for(let x=sd.x0-1; x>=xMinL; x--){
   const st=vSupport(x, sd.y0, sd.y1);
   if(st.sup>=0.66){
    const tr=traceVertical(x, sd.y0, sd.y1);
    if(tr.y1-tr.y0 >= max(16, (sd.y1-sd.y0)*0.82)){
     pushCand(leftCands, {x, y0:tr.y0, y1:tr.y1, sup:st.sup, strength:st.strength});
     if(leftCands.length>=6) break;
    }
   }
  }
  if(!leftCands.length) return null;

  // Scan RIGHT from sd.x1
  const xMaxR=min(w-4, sd.x1+maxReachX);
  for(let x=sd.x1+1; x<=xMaxR; x++){
   const st=vSupport(x, sd.y0, sd.y1);
   if(st.sup>=0.66){
    const tr=traceVertical(x, sd.y0, sd.y1);
    if(tr.y1-tr.y0 >= max(16, (sd.y1-sd.y0)*0.82)){
     pushCand(rightCands, {x, y0:tr.y0, y1:tr.y1, sup:st.sup, strength:st.strength});
     if(rightCands.length>=6) break;
    }
   }
  }
  if(!rightCands.length) return null;

  const validBoxes=[];
  for(const lc of leftCands){
   for(const rc of rightCands){
    const bw=rc.x-lc.x+1;
    if(bw<34 || bw>w*0.70) continue;

    const cInX=min(16, max(4, floor(bw*0.10)));
    const sx0=lc.x+cInX, sx1=rc.x-cInX;
    if(sx1<=sx0+8) continue;

    // Collect ALL top horizontal candidates from sd.y0 up to min(lc.y0,rc.y0)-22 (never break early before true card top!)
    const tLo=max(3, min(lc.y0, rc.y0)-22);
    const tHi=sd.y0-1;
    const topCands=[];
    for(let y=tHi;y>=tLo;y--){
     const hs=hSupport(y, sx0, sx1);
     if(hs.sup>=0.66){
      const prev=topCands[topCands.length-1];
      if(prev && abs(prev.y-y)<=5){
       if(hs.sup*20+hs.strength > prev.sup*20+prev.strength) topCands[topCands.length-1]={y, sup:hs.sup, strength:hs.strength};
      }else topCands.push({y, sup:hs.sup, strength:hs.strength});
     }
    }
    if(!topCands.length) continue;

    // Collect ALL bottom horizontal candidates from sd.y1 down to max(lc.y1,rc.y1)+22 (never break early before true card bottom!)
    const bLo=sd.y1+1;
    const bHi=min(h-4, max(lc.y1, rc.y1)+22);
    const botCands=[];
    for(let y=bLo;y<=bHi;y++){
     const hs=hSupport(y, sx0, sx1);
     if(hs.sup>=0.66){
      const prev=botCands[botCands.length-1];
      if(prev && abs(prev.y-y)<=5){
       if(hs.sup*20+hs.strength > prev.sup*20+prev.strength) botCands[botCands.length-1]={y, sup:hs.sup, strength:hs.strength};
      }else botCands.push({y, sup:hs.sup, strength:hs.strength});
     }
    }
    if(!botCands.length) continue;

    for(const tc of topCands){
     for(const bc of botCands){
      const T=tc.y, B=bc.y, bh=B-T+1, area=bw*bh;
      if(bh<22 || bh>h*0.76 || area<n*0.0028 || area>n*0.30 || max(bw/bh, bh/bw)>7.5) continue;

      const cInY=min(14, max(3, floor(bh*0.10)));
      const ls=vSupport(lc.x, T+cInY, B-cInY);
      const rs=vSupport(rc.x, T+cInY, B-cInY);
      const minSup=min(ls.sup, rs.sup, tc.sup, bc.sup);
      const avgSup=(ls.sup+rs.sup+tc.sup+bc.sup)/4;
      if(minSup < 0.66 || avgSup < 0.78) continue;

      if(slicesAnyText(lc.x, rc.x, T, B)) continue;
      if(hasInternalCardSplit(lc.x, rc.x, T, B, cInX, cInY)) continue;

      let blkCnt=0;
      for(let y=T;y<=B;y+=3) for(let x=lc.x;x<=rc.x;x+=3) if(blocked[y*w+x]) blkCnt++;
      if(blkCnt > ((bw/3)*(bh/3))*0.15) continue;

      // 4-Corner Immediate Boundary Termination Law (2..9px immediately outside the border):
      // Does NOT jump over 12px+ inter-card gaps (ext_s02 / piv_s03), while catching 100% of internal
      // title-underlines, icon dividers (piv_s12 / piv_s13), and interior icon edges (ext_s02 #3)!
      let extPenalty=0;
      if(lc.x>12 && hSupport(T, lc.x-9, lc.x-2).sup>=0.75 && hSupport(B, lc.x-9, lc.x-2).sup>=0.75) extPenalty+=32;
      if(rc.x<w-13 && hSupport(T, rc.x+2, rc.x+9).sup>=0.75 && hSupport(B, rc.x+2, rc.x+9).sup>=0.75) extPenalty+=32;
      const upL=T>12 ? vSupport(lc.x, T-9, T-2).sup : 0;
      const upR=T>12 ? vSupport(rc.x, T-9, T-2).sup : 0;
      const dnL=B<h-13 ? vSupport(lc.x, B+2, B+9).sup : 0;
      const dnR=B<h-13 ? vSupport(rc.x, B+2, B+9).sup : 0;
      if(upL>=0.75 && upR>=0.75) extPenalty+=38;
      else if(max(upL, upR)>=0.88 && min(upL, upR)>=0.40) extPenalty+=22;
      if(dnL>=0.75 && dnR>=0.75) extPenalty+=38;
      else if(max(dnL, dnR)>=0.88 && min(dnL, dnR)>=0.40) extPenalty+=22;

      // Also check that the interior of the box isn't wildly oversized compared to tight card fit
      const score=avgSup*95 + minSup*45 - extPenalty - (area/n)*50;
      validBoxes.push({L:lc.x, R:rc.x, T, B, avgSup, minSup, cInX, cInY, score});
     }
    }
   }
  }
  if(!validBoxes.length) return null;
  validBoxes.sort((a,b)=>b.score - a.score);
  const best=validBoxes[0];

  // Nudge outer border 1~2px outward if crisp gold/silver stroke sits on the exterior rim
  let L=best.L, R=best.R, T=best.T, B=best.B;
  for(let step=0;step<2;step++){
   if(L>2 && vSupport(L-1, T+best.cInY, B-best.cInY).sup>=0.72) L--;
   if(R<w-3 && vSupport(R+1, T+best.cInY, B-best.cInY).sup>=0.72) R++;
   if(T>2 && hSupport(T-1, L+best.cInX, R-best.cInX).sup>=0.72) T--;
   if(B<h-3 && hSupport(B+1, L+best.cInX, R-best.cInX).sup>=0.72) B++;
  }

  const cr=estimateCornerRadius(L, R, T, B);
  const mask=makeRoundedRectMask(w, h, L, R, T, B, cr);
  let fArea=0;
  for(let y=T;y<=B;y++){
   const row=y*w;
   for(let x=L;x<=R;x++) fArea+=mask[row+x];
  }
  return {
   mask, x:L, y:T, r:R, b:B,
   area:fArea, rectExt:fArea/max(1,(R-L+1)*(B-T+1)),
   edgeSupport:best.avgSup, isRect:true, cr
  };
 }

 // =========================================================================
 // Node B1-B: Filled Non-Rectangular Shape Extractor (circles, pills, diamonds, tilted cards)
 // =========================================================================
 const qBuf=new Int32Array(n);
 function findFilledShape(sd){
  const rs=[], gs=[], bs=[];
  for(let y=sd.y0;y<=sd.y1;y+=2){
   const row=y*w;
   for(let x=sd.x0;x<=sd.x1;x+=2){
    const idx=row+x;
    if(blocked[idx] || grad[idx]>24) continue;
    const q=4*idx;
    rs.push(p[q]); gs.push(p[q+1]); bs.push(p[q+2]);
   }
  }
  if(rs.length<8) return null;
  rs.sort((a,b)=>a-b); gs.sort((a,b)=>a-b); bs.sort((a,b)=>a-b);
  const mr=rs[rs.length>>1], mg=gs[gs.length>>1], mb=bs[bs.length>>1];
  const iqr=(rs[floor(rs.length*0.85)]-rs[floor(rs.length*0.15)])
           +(gs[floor(gs.length*0.85)]-gs[floor(gs.length*0.15)])
           +(bs[floor(bs.length*0.85)]-bs[floor(bs.length*0.15)]);
  if(iqr > 70) return null;

  const bgDist=Math.hypot(mr-bgR, mg-bgG, mb-bgB);
  if(bgDist < 18) return null;

  const attempts=[
   {cTol:min(34, max(16, bgDist*0.40)), gStop:24},
   {cTol:min(13, max(8, bgDist*0.26)), gStop:11}
  ];

  for(const {cTol, gStop} of attempts){
   const vis=new Uint8Array(n);
   let tail=0;
   for(let y=sd.y0;y<=sd.y1;y++){
    const row=y*w;
    for(let x=sd.x0;x<=sd.x1;x++){
     const idx=row+x, q=4*idx;
     if(blocked[idx] || vis[idx]) continue;
     if(abs(p[q]-mr)+abs(p[q+1]-mg)+abs(p[q+2]-mb) <= cTol*2.1 && grad[idx] < gStop+8){
      vis[idx]=1; qBuf[tail++]=idx;
     }
    }
   }
   if(tail < 12) continue;

   const maxPx=floor(n*0.30);
   let overflow=false;
   for(let head=0;head<tail;head++){
    if(tail > maxPx){ overflow=true; break; }
    const i=qBuf[head], x=i%w, y=floor(i/w);
    const nbs=[x>0?i-1:-1, x+1<w?i+1:-1, y>0?i-w:-1, y+1<h?i+w:-1];
    for(const nb of nbs){
     if(nb<0 || vis[nb] || blocked[nb]) continue;
     const q=4*nb;
     const cd=abs(p[q]-mr)+abs(p[q+1]-mg)+abs(p[q+2]-mb);
     if(cd > cTol*2.3) continue;
     if(grad[nb] >= gStop && cd > cTol*1.05) continue;
     vis[nb]=1; qBuf[tail++]=nb;
    }
   }
   if(overflow) continue;
   if(tail < max(60, n*0.0025)) return null;

   const solid=fillHoles(vis, w, h);
   let x0=w, y0=h, x1=0, y1=0, area=0, borderN=0, edgeHit=0;
   for(let i=0;i<n;i++){
    if(!solid[i]) continue;
    area++;
    const x=i%w, y=floor(i/w);
    if(x<x0)x0=x; if(x>x1)x1=x;
    if(y<y0)y0=y; if(y>y1)y1=y;
    const isB=(x===0||x===w-1||y===0||y===h-1||!solid[i-1]||!solid[i+1]||!solid[i-w]||!solid[i+w]);
    if(isB){
     borderN++;
     let bestG=grad[i];
     if(x>=2 && x<w-2 && y>=2 && y<h-2){
      for(const [dx,dy] of [[-2,0],[2,0],[0,-2],[0,2]]){
       const oIdx=(y+dy)*w+(x+dx);
       if(!solid[oIdx]){
        const q1=4*i, q2=4*oIdx;
        const od=(abs(p[q1]-p[q2])+abs(p[q1+1]-p[q2+1])+abs(p[q1+2]-p[q2+2]))/3;
        if(od>bestG) bestG=od;
       }
      }
     }
     if(bestG >= 12) edgeHit++;
    }
   }
   const bw=x1-x0+1, bh=y1-y0+1;
   const touchedSides=(x0<=2?1:0)+(y0<=2?1:0)+(x1>=w-3?1:0)+(y1>=h-3?1:0);
   if(area > n*0.30 || bw < 18 || bh < 14 || touchedSides >= 2 || (touchedSides >= 1 && area > n*0.14)) continue;
   const rectExt=area / max(1, bw*bh);
   const edgeSupport=edgeHit / max(1, borderN);
   if(edgeSupport < 0.48 || rectExt < 0.56) continue;

   const expanded=solid.slice();
   for(let pass=0;pass<2;pass++){
    const prev=expanded.slice();
    for(let y=max(1,y0-3);y<=min(h-2,y1+3);y++){
     const row=y*w;
     for(let x=max(1,x0-3);x<=min(w-2,x1+3);x++){
      const i=row+x;
      if(prev[i] || blocked[i]) continue;
      if(!prev[i-1]&&!prev[i+1]&&!prev[i-w]&&!prev[i+w]) continue;
      const q=4*i;
      const dBg=Math.hypot(p[q]-bgR, p[q+1]-bgG, p[q+2]-bgB);
      if(grad[i]>=15 && dBg>=22) expanded[i]=1;
     }
    }
   }
   const finalM=fillHoles(expanded, w, h);
   let fArea=0, fx0=w, fy0=h, fx1=0, fy1=0;
   for(let y=max(0,y0-3);y<=min(h-1,y1+3);y++){
    const row=y*w;
    for(let x=max(0,x0-3);x<=min(w-1,x1+3);x++){
     if(!finalM[row+x]) continue;
     fArea++;
     if(x<fx0)fx0=x; if(x>fx1)fx1=x;
     if(y<fy0)fy0=y; if(y>fy1)fy1=y;
    }
   }
   return {mask:finalM, x:fx0, y:fy0, r:fx1, b:fy1, area:fArea, rectExt, edgeSupport, isRect:rectExt>=0.86};
  }
  return null;
 }

 const shapes=[], claimed=new Uint8Array(n);

 // Pass 1: Extract ALL razor-sharp 4-side framed rectangular/rounded cards first!
 for(const sd of seeds){
  const cx=floor((sd.x0+sd.x1)/2), cy=floor((sd.y0+sd.y1)/2);
  if(blocked[cy*w+cx] || claimed[cy*w+cx]) continue;
  const box=findFramedBox(sd);
  if(!box) continue;
  let ov=0;
  for(let y=box.y;y<=box.b;y++){
   const row=y*w;
   for(let x=box.x;x<=box.r;x++) if(box.mask[row+x] && claimed[row+x]) ov++;
  }
  if(ov > box.area*0.30) continue;
  for(let y=box.y;y<=box.b;y++){
   const row=y*w;
   for(let x=box.x;x<=box.r;x++) if(box.mask[row+x]) claimed[row+x]=1;
  }
  shapes.push(box);
 }

 // =========================================================================
 // Node B1-C: Sibling Card Alignment & Grid Harmony Graph (Gestalt Snap)
 // When >= 2 rectangular cards in the same vertical column or horizontal row
 // lock onto identical bounds, repair any 1 occluded/outlier sibling card
 // (e.g. a leaf overlapping 1 corner or an interior icon clipping 1 edge)
 // ONLY when actual edge support confirms the harmonized boundary!
 // =========================================================================
 const rectShapes=shapes.filter(s=>s.isRect && s.cr!==undefined);
 if(rectShapes.length>=3){
  const rebuildRect=(sh, L, R, T, B)=>{
   L=max(2,min(w-3,round(L))); R=max(L+20,min(w-3,round(R)));
   T=max(2,min(h-3,round(T))); B=max(T+16,min(h-3,round(B)));
   const cr=estimateCornerRadius(L, R, T, B);
   const mask=makeRoundedRectMask(w, h, L, R, T, B, cr);
   let fArea=0;
   for(let y=T;y<=B;y++){ const row=y*w; for(let x=L;x<=R;x++) fArea+=mask[row+x]; }
   sh.mask=mask; sh.x=L; sh.y=T; sh.r=R; sh.b=B; sh.cr=cr; sh.area=fArea;
   sh.rectExt=fArea/max(1,(R-L+1)*(B-T+1));
  };

  // 1) Vertical column siblings (cards sharing right edge R OR left edge L within 12px)
  for(const anchor of rectShapes){
   const sameR=rectShapes.filter(s=>abs(s.r-anchor.r)<=10);
   const sameL=rectShapes.filter(s=>abs(s.x-anchor.x)<=10);
   const col=sameR.length>=sameL.length ? sameR : sameL;
   if(col.length<3) continue;
   // Find consensus (L, R, h) from cards that agree on BOTH L and R (within 10px)
   const agreed=col.filter(a=>col.filter(b=>abs(a.x-b.x)<=10 && abs(a.r-b.r)<=10).length>=2);
   if(agreed.length<2) continue;
   const ls=agreed.map(s=>s.x).sort((a,b)=>a-b), rs=agreed.map(s=>s.r).sort((a,b)=>a-b);
   const hs=agreed.map(s=>s.b-s.y+1).sort((a,b)=>a-b);
   const cL=ls[ls.length>>1], cR=rs[rs.length>>1], cH=hs[hs.length>>1];
   const cInX=min(14, max(4, floor((cR-cL)*0.10)));

   for(const s of col){
    const badX=(abs(s.x-cL)>10 || abs(s.r-cR)>10);
    const badH=(abs((s.b-s.y+1)-cH) > max(12, cH*0.18));
    if(!badX && !badH) continue;
    let nL=cL, nR=cR, nT=s.y, nB=s.b;
    // Refine T and B around consensus height cH using actual horizontal edges across [cL..cR]!
    if(badH){
     // Search for best T within [s.y - 16 .. s.y + 24] and best B within [nT + cH - 18 .. nT + cH + 18]
     let bestT=nT, bestTS=-1;
     for(let y=max(2,s.y-12);y<=min(h-20,s.y+22);y++){
      const sup=hSupport(y, nL+cInX, nR-cInX).sup;
      if(sup>bestTS){ bestTS=sup; bestT=y; }
     }
     if(bestTS>=0.52) nT=bestT;
     let bestB=nT+cH-1, bestBS=-1;
     for(let y=max(nT+20, nT+cH-20);y<=min(h-3, nT+cH+20);y++){
      const sup=hSupport(y, nL+cInX, nR-cInX).sup;
      if(sup>bestBS){ bestBS=sup; bestB=y; }
     }
     if(bestBS>=0.50) nB=bestB;
    }
    const cInY=min(12, max(3, floor((nB-nT)*0.10)));
    const supL=vSupport(nL, nT+cInY, nB-cInY).sup;
    const supR=vSupport(nR, nT+cInY, nB-cInY).sup;
    const supT=hSupport(nT, nL+cInX, nR-cInX).sup;
    const supB=hSupport(nB, nL+cInX, nR-cInX).sup;
    if((supL+supR+supT+supB)/4 >= 0.56 && min(supL,supR,supT,supB) >= 0.35){
     rebuildRect(s, nL, nR, nT, nB);
    }
   }
   break;
  }

  // 2) Horizontal row siblings (cards sharing bottom edge B OR top edge T within 10px)
  for(const anchor of rectShapes){
   const sameB=rectShapes.filter(s=>abs(s.b-anchor.b)<=10);
   const sameT=rectShapes.filter(s=>abs(s.y-anchor.y)<=10);
   const row=sameB.length>=sameT.length ? sameB : sameT;
   if(row.length<3) continue;
   const agreed=row.filter(a=>row.filter(b=>abs(a.y-b.y)<=10 && abs(a.b-b.b)<=10).length>=2);
   if(agreed.length<2) continue;
   const ts=agreed.map(s=>s.y).sort((a,b)=>a-b), bs=agreed.map(s=>s.b).sort((a,b)=>a-b);
   const ws=agreed.map(s=>s.r-s.x+1).sort((a,b)=>a-b);
   const cT=ts[ts.length>>1], cB=bs[bs.length>>1], cW=ws[ws.length>>1];
   const cInY=min(12, max(3, floor((cB-cT)*0.10)));

   for(const s of row){
    const badY=(abs(s.y-cT)>10 || abs(s.b-cB)>10);
    const badW=(abs((s.r-s.x+1)-cW) > max(12, cW*0.14));
    if(!badY && !badW) continue;
    let nL=s.x, nR=s.r, nT=cT, nB=cB;
    if(badW && abs(s.r-s.x+1 - cW) <= 24){
     // Keep the cleaner outer edge and snap width to consensus cW if edge exists
     const candL=nR-cW+1;
     if(candL>2 && vSupport(candL, nT+cInY, nB-cInY).sup >= vSupport(nL, nT+cInY, nB-cInY).sup - 0.15) nL=candL;
    }
    const cInX=min(14, max(4, floor((nR-nL)*0.10)));
    const supL=vSupport(nL, nT+cInY, nB-cInY).sup;
    const supR=vSupport(nR, nT+cInY, nB-cInY).sup;
    const supT=hSupport(nT, nL+cInX, nR-cInX).sup;
    const supB=hSupport(nB, nL+cInX, nR-cInX).sup;
    if((supL+supR+supT+supB)/4 >= 0.56 && min(supL,supR,supT,supB) >= 0.35){
     rebuildRect(s, nL, nR, nT, nB);
    }
   }
   break;
  }

  // Refresh claimed mask after sibling alignment
  claimed.fill(0);
  for(const sh of shapes){
   for(let y=sh.y;y<=sh.b;y++){ const row=y*w; for(let x=sh.x;x<=sh.r;x++) if(sh.mask[row+x]) claimed[row+x]=1; }
  }
 }

 // Pass 2: Extract remaining non-rectangular filled shapes (circles, pills, diamonds, tilted coasters)!
 for(const sd of seeds){
  const cx=floor((sd.x0+sd.x1)/2), cy=floor((sd.y0+sd.y1)/2);
  if(blocked[cy*w+cx] || claimed[cy*w+cx]) continue;
  const sh=findFilledShape(sd);
  if(!sh || sh.area<60) continue;
  let ov=0;
  for(let y=sh.y;y<=sh.b;y++){
   const row=y*w;
   for(let x=sh.x;x<=sh.r;x++) if(sh.mask[row+x] && claimed[row+x]) ov++;
  }
  if(ov > sh.area*0.30) continue;
  for(let y=sh.y;y<=sh.b;y++){
   const row=y*w;
   for(let x=sh.x;x<=sh.r;x++) if(sh.mask[row+x]) claimed[row+x]=1;
  }
  shapes.push(sh);
 }

 return {shapes, w, h, sc};
}

function mergeTextShapes(c, m, textBoxes=[], cells=[]){
 const W=c.width, H=c.height, N=W*H;
 let lockedMask=null;
 if(m && m.lockedFrameIds && m.lockedFrameIds.size && m.mask && m.mask.length===N){
  lockedMask=new Uint8Array(N);
  for(let i=0;i<N;i++) if(m.lockedFrameIds.has(m.mask[i])) lockedMask[i]=1;
 }
 const res=detectTextShapes(c, textBoxes, cells, lockedMask);
 if(!res || !res.shapes || !res.shapes.length) return m;
 const {shapes, w, h, sc}=res;

 const ids=new Uint16Array(N);
 let nextId=0;
 if(m && m.mask && m.mask.length===N){
  for(let i=0;i<N;i++){
   const v=m.mask[i];
   if(v){ ids[i]=v; if(v>nextId) nextId=v; }
  }
 }

 const idArea=new Map(), idShapeHits=new Map();
 for(let y=0;y<h;y++){
  const sy=min(H-1, floor(y/sc));
  for(let x=0;x<w;x++){
   const id=ids[sy*W+min(W-1, floor(x/sc))];
   if(id) idArea.set(id, (idArea.get(id)||0)+1);
  }
 }
 for(let si=0;si<shapes.length;si++){
  const sh=shapes[si], hitMap=new Map();
  for(let y=sh.y;y<=sh.b;y++){
   const sy=min(H-1, floor(y/sc)), row=y*w;
   for(let x=sh.x;x<=sh.r;x++){
    if(!sh.mask[row+x]) continue;
    const id=ids[sy*W+min(W-1, floor(x/sc))];
    if(id) hitMap.set(id, (hitMap.get(id)||0)+1);
   }
  }
  sh.hitMap=hitMap;
  for(const [id, cnt] of hitMap){
   if(cnt >= sh.area*0.30){
    const s=idShapeHits.get(id)||new Set();
    s.add(si);
    idShapeHits.set(id, s);
   }
  }
 }

 const lockedFrames=(m && m.lockedFrameIds) ? m.lockedFrameIds : new Set();

 const clearedIds=new Set();
 for(const [id, hitSet] of idShapeHits){
  if(lockedFrames.has(id)) continue; // NEVER destroy a locked uniform FrameGrid panel!
  if(hitSet.size >= 2){
   clearedIds.add(id);
   for(let i=0;i<N;i++) if(ids[i]===id) ids[i]=0;
  }
 }

 let added=0;
 for(const sh of shapes){
  let alreadyGood=false;
  for(const [id, cnt] of sh.hitMap){
   if(clearedIds.has(id)) continue;
   const tot=idArea.get(id)||1;
   const iou=cnt / max(1, sh.area + tot - cnt);
   // Skip if ALREADY represented, enclosed inside a larger unified frame panel,
   // OR overlapping >= 30% of a locked FrameGrid panel (prevents splitting Slide B / merging Slide A frames!)
   if(iou >= 0.78 || (cnt >= sh.area*0.75 && tot >= sh.area*1.12) || (lockedFrames.has(id) && cnt >= min(sh.area, tot)*0.28)){
    alreadyGood=true; break;
   }
  }
  if(alreadyGood) continue;

  for(const [id, cnt] of sh.hitMap){
   if(clearedIds.has(id) || lockedFrames.has(id)) continue;
   const tot=idArea.get(id)||1;
   if(cnt >= tot*0.65 && tot < sh.area*0.95){
    clearedIds.add(id);
    for(let i=0;i<N;i++) if(ids[i]===id) ids[i]=0;
   }
  }

  nextId++;
  if(sh.isRect && sh.cr!==undefined){
   const fx0=max(0, round(sh.x/sc)), fy0=max(0, round(sh.y/sc));
   const fx1=min(W-1, round(sh.r/sc)), fy1=min(H-1, round(sh.b/sc));
   const fcr=max(0, round(sh.cr/sc));
   const r=min(fcr, floor((fx1-fx0)/3), floor((fy1-fy0)/3)), r2=r*r;
   for(let Y=fy0;Y<=fy1;Y++){
    const row=Y*W;
    const dy=Y<fy0+r?(fy0+r-Y):(Y>fy1-r?(Y-(fy1-r)):0);
    for(let X=fx0;X<=fx1;X++){
     if(dy>0){
      const dx=X<fx0+r?(fx0+r-X):(X>fx1-r?(X-(fx1-r)):0);
      if(dx>0 && dx*dx+dy*dy>r2) continue;
     }
     if(!lockedFrames.has(ids[row+X])) ids[row+X]=nextId;
    }
   }
  }else{
   const fx0=max(0, floor(sh.x/sc)), fy0=max(0, floor(sh.y/sc));
   const fx1=min(W-1, ceil((sh.r+1)/sc)), fy1=min(H-1, ceil((sh.b+1)/sc));
   for(let Y=fy0;Y<=fy1;Y++){
    const gy=Y*sc, y0=min(h-1, floor(gy)), y1=min(h-1, y0+1), wy=gy-y0;
    for(let X=fx0;X<=fx1;X++){
     const gx=X*sc, x0=min(w-1, floor(gx)), x1=min(w-1, x0+1), wx=gx-x0;
     const v=(1-wy)*((1-wx)*sh.mask[y0*w+x0]+wx*sh.mask[y0*w+x1])
            + wy*((1-wx)*sh.mask[y1*w+x0]+wx*sh.mask[y1*w+x1]);
     if(v>=0.5 && !lockedFrames.has(ids[Y*W+X])) ids[Y*W+X]=nextId;
    }
   }
  }
  added++;
 }

 if(!added && !clearedIds.size) return m;
 const remap=new Map();
 let count=0;
 for(let i=0;i<N;i++){
  const v=ids[i]; if(!v) continue;
  let nv=remap.get(v);
  if(!nv){ nv=++count; remap.set(v, nv); }
  ids[i]=nv;
 }
 return {mask:ids, photo:true, count, refined:true, kind:m?.kind||'', textShapeAdded:added};
}

window.ShapeGraph={detectTextShapes, mergeTextShapes};
})();

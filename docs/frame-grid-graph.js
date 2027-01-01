(()=>{
'use strict';
const {min,max,round,abs,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v10.5 — Unified Structural Frame-Grid Graph (Nodes F0, F1, F2)
 *
 * 핵심 원리 ("통일된 규칙·규격을 기준으로 2열·3열·4열 사각형 프레임 개체를 동일 규격으로 깔끔 분리"):
 * - Node F0: 다중 스케일 방향 에지(`gx`, `gy`)로 슬라이드 외곽 장식 테두리(4.5% 마진)를 제외한
 *   내부 수평 레일(`hProf`)과 수직 레일(`vBand`) 구조를 색상과 무관하게 추출한다.
 * - Node F1 (`detectFrameGrid`):
 *   수평 레일 쌍 `[T, B]` 안에서 `N`개(`2 <= N <= 4`)의 대칭 사각형 프레임(좌/우 수직 레일 `>= 78%`,
 *   상/하 수평 레일 `>= 78%`, 너비 균일도 `minW/maxW >= 0.84`)을 자동 탐색한다.
 *   - 텍스트가 없는 그림 액자(예: 2열 좌/우 금색 액자 `Sprawling City` / `Compact & Network City`)도
 *     4면 프레임 구조 자체로 100% 동일 규격 추출!
 *   - 내부 중간 구분선이 있는 세로 긴 프레임(예: 3열 `일본` / `독일` / `프랑스/EU`)도
 *     외곽 수직 레일이 끝까지 이어지는 전체 높이 `[T, B]`로 통일 추출!
 *   - 4면 외곽 몰딩(최대 10px)까지 깔끔하게 포함하고 `N`개 패널의 `T, B, 너비`를 정밀 균일화한다.
 * - Node F2 (`applyFrameGrid`):
 *   검출된 통일 규격 프레임 내부의 들쭉날쭉한 SAM 조각을 정리하고, 동일한 규격의 `N`개 사각형 개체로
 *   깔끔하게 교체한다. (외곽 테두리 위 제목 명판·하단 설명 카드는 그대로 보존!)
 */

function detectFrameGrid(c, textBoxes=[], cells=[]){
 const W=c.width, H=c.height;
 if(W<240 || H<160) return null;

 const sc=min(1, 688/W), w=round(W*sc), h=round(H*sc), n=w*h;
 const g=Engine.make(w,h).getContext('2d');
 g.drawImage(c,0,0,w,h);
 const p=g.getImageData(0,0,w,h).data;

 // 1) Multi-scale directional edge maps (`gx` vertical edges, `gy` horizontal edges)
 const gx=new Float32Array(n), gy=new Float32Array(n);
 for(let y=2;y<h-2;y++){
  const row=y*w;
  for(let x=2;x<w-2;x++){
   const i=row+x, q=4*i;
   const dx1=(abs(p[q+4]-p[q-4])+abs(p[q+5]-p[q-3])+abs(p[q+6]-p[q-2]))/3;
   const dx2=(abs(p[q+8]-p[q-8])+abs(p[q+9]-p[q-7])+abs(p[q+10]-p[q-6]))/3;
   const dy1=(abs(p[q+4*w]-p[q-4*w])+abs(p[q+4*w+1]-p[q-4*w+1])+abs(p[q+4*w+2]-p[q-4*w+2]))/3;
   const dy2=(abs(p[q+8*w]-p[q-8*w])+abs(p[q+8*w+1]-p[q-8*w+1])+abs(p[q+8*w+2]-p[q-8*w+2]))/3;
   gx[i]=max(dx1, dx2*0.85);
   gy[i]=max(dy1, dy2*0.85);
  }
 }

 const blocked=new Uint8Array(n);
 for(const a of cells){
  const x0=max(0,floor(a.x*sc)-2), y0=max(0,floor(a.y*sc)-2);
  const x1=min(w,ceil((a.x+a.w)*sc)+2), y1=min(h,ceil((a.y+a.h)*sc)+2);
  for(let y=y0;y<y1;y++) blocked.fill(1, y*w+x0, y*w+x1);
 }

 const tBoxes=textBoxes
  .filter(t=>t && t.w>=12 && t.h>=7)
  .map(t=>({x0:floor(t.x*sc), y0:floor(t.y*sc), x1:ceil((t.x+t.w)*sc), y1:ceil((t.y+t.h)*sc)}));

 const eThr=10.5;
 const vEdge=(x,y)=>{
  if(x<2||x>=w-2||y<2||y>=h-2) return 0;
  const i=y*w+x;
  return max(gx[i-1], gx[i], gx[i+1]);
 };
 const hEdge=(x,y)=>{
  if(x<2||x>=w-2||y<2||y>=h-2) return 0;
  const i=y*w+x;
  return max(gy[i-w], gy[i], gy[i+w]);
 };
 const vSup=(x,y0,y1)=>{
  let hit=0, tot=0;
  for(let y=y0;y<=y1;y++){ tot++; if(vEdge(x,y)>=eThr) hit++; }
  return hit/max(1,tot);
 };
 const hSup=(y,x0,x1)=>{
  let hit=0, tot=0;
  for(let x=x0;x<=x1;x++){ tot++; if(hEdge(x,y)>=eThr) hit++; }
  return hit/max(1,tot);
 };

 // 2) Find strong global horizontal rail candidates (inside outer 4.5% frame margin)
 const mx=max(12, round(w*0.045)), my=max(10, round(h*0.045));
 const hProf=new Float32Array(h);
 for(let y=max(my, round(h*0.12)); y<=min(h-my, round(h*0.95)); y++){
  let hit=0, tot=0;
  for(let x=round(w*0.07); x<=round(w*0.93); x++){
   tot++;
   if(hEdge(x,y)>=eThr) hit++;
  }
  hProf[y]=hit/max(1,tot);
 }
 const hPeaks=[];
 for(let y=max(my, round(h*0.12)); y<=min(h-my, round(h*0.95)); y++){
  if(hProf[y]<0.36) continue;
  let isMax=true;
  for(let dy=-5;dy<=5;dy++){
   if(y+dy>=0&&y+dy<h&&hProf[y+dy]>hProf[y]){ isMax=false; break; }
  }
  if(!isMax) continue;
  const prev=hPeaks[hPeaks.length-1];
  if(prev && y-prev.y<=7){
   if(hProf[y]>prev.v) hPeaks[hPeaks.length-1]={y, v:hProf[y]};
  }else hPeaks.push({y, v:hProf[y]});
 }
 if(hPeaks.length<2) return null;

 // Helper: does border `(L,R,T,B)` slice through the middle of any text box?
 const slicesText=(L,R,T,B)=>{
  for(const s of tBoxes){
   const ox=min(R,s.x1)-max(L,s.x0), oy=min(B,s.y1)-max(T,s.y0);
   if(ox<=2||oy<=2) continue;
   const cov=(ox*oy)/max(1,(s.x1-s.x0+1)*(s.y1-s.y0+1));
   if(cov>0.14 && cov<0.78) return true;
  }
  return false;
 };

 // 3) Evaluate candidate vertical bands `[T, B]` to discover N-column uniform rectangular frame grids (`2 <= N <= 4`)
 let bestGrid=null;
 const vBand=new Float32Array(w);

 for(let ti=0; ti<hPeaks.length; ti++){
  for(let bi=ti+1; bi<hPeaks.length; bi++){
   const T=hPeaks[ti].y, B=hPeaks[bi].y, bh=B-T+1;
   if(bh < h*0.24 || bh > h*0.74) continue;
   const cInY=min(10, max(3, floor(bh*0.07)));

   // Vertical rail profile inside `[T+cInY .. B-cInY]`
   vBand.fill(0);
   for(let x=mx; x<=w-mx; x++){
    vBand[x]=vSup(x, T+cInY, B-cInY);
   }

   // Extract wide low-rail INTERIOR spans (`vBand[x] < 0.80`) bounded on both sides by strong vertical rails (`>= 0.80`)!
   // Architectural pillars between frames have continuous vertical fluting (`vBand >= 0.82`) so they naturally separate interiors!
   const rawPanels=[];
   let x=mx;
   while(x<=w-mx){
    // Skip rail / pillar zone
    while(x<=w-mx && vBand[x]>=0.78) x++;
    const iStart=x;
    // Walk across panel interior (allow thin internal vertical strokes <= 5px wide inside artwork/icons!)
    while(x<=w-mx){
     if(vBand[x]<0.78){ x++; continue; }
     // Check if this is a narrow interior graphic line (<= 5px) or a genuine frame rail/pillar
     let rLen=0;
     while(x+rLen<=w-mx && vBand[x+rLen]>=0.78) rLen++;
     // If right after a narrow vertical stroke (<=3px) there's no crisp gap, wait — a true thin 2px gold frame border IS <=3px!
     // So stop at ANY continuous rail `vBand >= 0.80`!
     break;
    }
    const iEnd=x-1;
    const iw=iEnd-iStart+1;
    if(iw < w*0.14 || iw > w*0.46) continue;

    // Must have strong vertical rails immediately on LEFT (`iStart-1`) and RIGHT (`iEnd+1`)!
    let L=iStart-1, R=iEnd+1;
    if(L<mx || R>w-mx) continue;
    if(vBand[L]<0.80 || vBand[R]<0.80) continue;

    // Expand L/R outward to capture crisp double-line gold border molding while stopping cleanly before shared pillars!
    let lRailW=0;
    while(L-lRailW>=mx && vBand[L-lRailW]>=0.78 && lRailW<32) lRailW++;
    let rRailW=0;
    while(R+rRailW<=w-mx && vBand[R+rRailW]>=0.78 && rRailW<32) rRailW++;
    const absorbL=(lRailW<=16) ? lRailW-1 : min(11, floor(lRailW*0.38));
    const absorbR=(rRailW<=16) ? rRailW-1 : min(11, floor(rRailW*0.38));
    L=max(mx, L-absorbL);
    R=min(w-mx, R+absorbR);

    const bw=R-L+1;
    if(bw<w*0.15 || bw>w*0.48) continue;

    // Verify strong horizontal top & bottom edges strictly along THIS panel `[L+cInX .. R-cInX]`!
    const cInX=min(14, max(4, floor(bw*0.08)));
    const supT=hSup(T, L+cInX, R-cInX);
    const supB=hSup(B, L+cInX, R-cInX);
    const supL=max(vBand[L], vBand[min(w-mx, L+absorbL)]);
    const supR=max(vBand[R], vBand[max(mx, R-absorbR)]);
    if(min(supT, supB, supL, supR) < 0.78) continue;
    const avgSup=(supT+supB+supL+supR)/4;
    if(avgSup < 0.85) continue;

    // Must not overlap blocked table cells or slice text
    if(slicesText(L, R, T, B)) continue;
    let blk=0;
    for(let yy=T;yy<=B;yy+=4) for(let xx=L;xx<=R;xx+=4) if(blocked[yy*w+xx]) blk++;
    if(blk > ((bw/4)*(bh/4))*0.15) continue;

    rawPanels.push({L, R, T, B, bw, bh, supT, supB, supL, supR, avgSup});
   }

   if(rawPanels.length<2 || rawPanels.length>4) continue;

   // Check width uniformity across all N panels (`minW / maxW >= 0.84`)
   const ws=rawPanels.map(a=>a.bw);
   const minW=min(...ws), maxW=max(...ws);
   if(minW/maxW < 0.84) continue;
   const totW=ws.reduce((a,b)=>a+b,0);
   if(totW < w*0.45) continue;

   // Check symmetric horizontal spacing if N >= 3
   if(rawPanels.length>=3){
    const gaps=[];
    for(let k=0;k<rawPanels.length-1;k++) gaps.push(rawPanels[k+1].L - rawPanels[k].R);
    const minG=min(...gaps), maxG=max(...gaps);
    if(minG < 4 || maxG - minG > max(18, w*0.04)) continue;
   }

   // Penalize stopping early at an internal horizontal divider (like Slide B's title ribbon at y=61%!)
   // If ALL N panels' vertical rails continue unbroken straight UP past T or DOWN past B -> penalize heavily!
   let contUp=0, contDn=0;
   for(const rp of rawPanels){
    if(T>my+12 && vSup(rp.L, T-12, T-3)>=0.78 && vSup(rp.R, T-12, T-3)>=0.78) contUp++;
    if(B<h-my-12 && vSup(rp.L, B+3, B+12)>=0.78 && vSup(rp.R, B+3, B+12)>=0.78) contDn++;
   }
   const contPen=(contUp>=rawPanels.length?45:0) + (contDn>=rawPanels.length?45:0);

   // Expand T/B outward by up to 4px if crisp double-line gold horizontal molding sits right outside
   let fT=T, fB=B;
   for(let step=0;step<4;step++){
    if(fT>my && rawPanels.every(rp=>hSup(fT-1, rp.L+8, rp.R-8)>=0.76)) fT--;
    if(fB<h-my && rawPanels.every(rp=>hSup(fB+1, rp.L+8, rp.R-8)>=0.76)) fB++;
   }

   const meanSup=rawPanels.reduce((a,b)=>a+b.avgSup,0)/rawPanels.length;
   const areaFrac=(totW*(fB-fT+1))/n;
   const score=meanSup*100 + areaFrac*70 + (rawPanels.length===3?6:0) - contPen;

   if(!bestGrid || score>bestGrid.score){
    bestGrid={panels:rawPanels, T:fT, B:fB, N:rawPanels.length, score, meanSup};
   }
  }
 }

 if(!bestGrid) return null;

 // 4) Enforce UNIFORM SPEC across all N panels (identical T, identical B, harmonized width within ±3px!)
 const medW=bestGrid.panels.map(a=>a.bw).sort((a,b)=>a-b)[bestGrid.N>>1];
 const uniformPanels=bestGrid.panels.map(rp=>{
  const cx=(rp.L+rp.R)/2;
  let L=rp.L, R=rp.R;
  if(abs(rp.bw-medW)>3){
   L=max(mx, round(cx - medW/2));
   R=min(w-mx, L + medW - 1);
  }
  return {L, R, T:bestGrid.T, B:bestGrid.B, w:R-L+1, h:bestGrid.B-bestGrid.T+1};
 });

 return {panels:uniformPanels, N:bestGrid.N, w, h, sc, meanSup:bestGrid.meanSup};
}

/**
 * Node F2: Applies the Unified N-Column Structural Frame-Grid into mask `m`.
 * - Clears any fragmented/inconsistent SAM pieces trapped inside the N frames.
 * - Preserves separate intact plaques/cards cleanly OUTSIDE the N frames (e.g. Slide A's bottom text cards & top plaques!).
 * - Drops tiny decorative outer-corner border slivers (`< 0.8%` area inside outer 12% corners) that clutter `개체만` view.
 */
function applyFrameGrid(c, m, textBoxes=[], cells=[]){
 const W=c.width, H=c.height, Npx=W*H;
 const grid=detectFrameGrid(c, textBoxes, cells);
 if(!grid || !grid.panels.length) return m;

 const {panels, sc}=grid;
 const ids=new Uint16Array(Npx);
 let nextId=0;
 if(m && m.mask && m.mask.length===Npx){
  for(let i=0;i<Npx;i++){
   const v=m.mask[i];
   if(v){ ids[i]=v; if(v>nextId) nextId=v; }
  }
 }

 // Full-res uniform panel boxes
 const fullPanels=panels.map(p=>({
  x0:max(0, round(p.L/sc)), y0:max(0, round(p.T/sc)),
  x1:min(W-1, round(p.R/sc)), y1:min(H-1, round(p.B/sc))
 }));

 // Measure existing IDs: clear fragmented objects mostly inside any frame OR stray tiny outer-corner slivers!
 if(nextId>0){
  const stats=new Map();
  for(let i=0;i<Npx;i++){
   const id=ids[i]; if(!id) continue;
   const x=i%W, y=floor(i/W);
   let st=stats.get(id);
   if(!st){st={id,l:x,t:y,r:x,b:y,tot:0,inFrame:0};stats.set(id,st)}
   st.tot++;
   if(x<st.l)st.l=x; if(x>st.r)st.r=x; if(y<st.t)st.t=y; if(y>st.b)st.b=y;
   for(const fp of fullPanels){
    if(x>=fp.x0-4 && x<=fp.x1+4 && y>=fp.y0-4 && y<=fp.y1+4){ st.inFrame++; break; }
   }
  }
  const clearIds=new Set();
  for(const st of stats.values()){
   // Preserve compact header plaque sitting ON TOP of a frame (e.g. `Sprawling City` / `Compact & Network City`)!
   const bw=st.r-st.l+1, bh=st.b-st.t+1;
   const isTopPlaque=(bh < H*0.12 && bw > bh*2.4 && st.t < fullPanels[0].y0 - 4 && st.inFrame < st.tot*0.55);
   if(isTopPlaque) continue;

   // Clear any fragmented/partial object overlapping >= 30% with the uniform frames (or pillar bases next to frames!)
   if(st.inFrame >= st.tot*0.30){ clearIds.add(st.id); continue; }

   // Clear tiny outer-corner decorative border slivers (e.g. top-left / top-right diagonal gold strips!)
   const inOuterCorner=((st.r < W*0.16 || st.l > W*0.84) && (st.b < H*0.24 || st.t > H*0.76));
   if(inOuterCorner && st.tot < Npx*0.012){ clearIds.add(st.id); continue; }

   // Clear tiny pillar-base chunks sitting right between uniform panels at the bottom edge
   const bwP=fullPanels[0].x1-fullPanels[0].x0;
   if(st.tot < Npx*0.015 && st.t >= fullPanels[0].y1 - H*0.18 && st.b <= fullPanels[0].y1 + H*0.08 && bw < bwP*0.35){
    clearIds.add(st.id);
   }
  }
  if(clearIds.size){
   for(let i=0;i<Npx;i++) if(clearIds.has(ids[i])) ids[i]=0;
  }
 }

 // Paint all N uniform-spec rectangular frames cleanly (never overwriting an intact top header plaque!)
 const lockedFrameIds=new Set();
 for(const fp of fullPanels){
  nextId++;
  lockedFrameIds.add(nextId);
  for(let Y=fp.y0; Y<=fp.y1; Y++){
   const row=Y*W;
   for(let X=fp.x0; X<=fp.x1; X++){
    if(!ids[row+X]) ids[row+X]=nextId;
   }
  }
 }

 // Purge tiny stray leftover edge speckles (< max(48, Npx*0.00012)) from cleared SAM borders
 const minKeep=max(48, round(Npx*0.00012));
 const idCounts=new Map();
 for(let i=0;i<Npx;i++){ const v=ids[i]; if(v) idCounts.set(v, (idCounts.get(v)||0)+1); }
 for(let i=0;i<Npx;i++){ const v=ids[i]; if(v && idCounts.get(v)<minKeep) ids[i]=0; }

 // Compact IDs cleanly & record which compacted IDs are locked uniform frame panels
 const remap=new Map(), lockedOut=new Set();
 let count=0;
 for(let i=0;i<Npx;i++){
  const v=ids[i]; if(!v) continue;
  let nv=remap.get(v);
  if(!nv){ nv=++count; remap.set(v, nv); if(lockedFrameIds.has(v)) lockedOut.add(nv); }
  ids[i]=nv;
 }
 return {mask:ids, photo:true, count, refined:true, kind:'', frameGridN:grid.N, lockedFrameIds:lockedOut};
}

window.FrameGridGraph={detectFrameGrid, applyFrameGrid};
})();

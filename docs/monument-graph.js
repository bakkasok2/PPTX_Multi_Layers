(()=>{
'use strict';
const {min,max,round,abs,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v10.2 — Browser-Native Whole-Monument Closure & Hollow Background Transparency Graph (Nodes U0, U1, U2)
 *
 * 핵심 원리:
 * 1) 지배 배경의 색상(Opponent Chroma: R-G, (R+G)/2-B) 불변 판별로 어두운 배경과 스포트라이트 밝은 배경을 모두 배경으로 인식
 * 2) 얇은 1~3px 배경 설계도·외곽 프레임 선을 제거하고 굵은 연결 조형물(깔때기·트로피·기어·아치·기둥)을 단일 포락선(`env`)으로 통합
 * 3) [Node U2] 포락선 내부의 배경색과 같은 속빈 창문(Step 1/2/3 초록 영역, 기어 살 사이, 기둥 사이 틈)은 모두 투명(0)으로 천공하고,
 *    실제 금색/전경 조형물(보·선반·동전·아이콘·기어·볼·기둥)만 깔끔하게 남겨 어떤 배경 위로 옮겨도 본체만 투명하게 살아남음!
 */

function dilateErode(src,w,h,r,isDilate){
 const tmp=new Uint8Array(w*h), out=new Uint8Array(w*h);
 for(let y=0;y<h;y++){
  const row=y*w;
  let acc=0;
  for(let x=0;x<min(w,r);x++) acc+=src[row+x];
  for(let x=0;x<w;x++){
   if(x+r<w) acc+=src[row+x+r];
   if(x-r-1>=0) acc-=src[row+x-r-1];
   const len=min(w-1,x+r)-max(0,x-r)+1;
   tmp[row+x]=isDilate?(acc>0?1:0):(acc===len?1:0);
  }
 }
 for(let x=0;x<w;x++){
  let acc=0;
  for(let y=0;y<min(h,r);y++) acc+=tmp[y*w+x];
  for(let y=0;y<h;y++){
   if(y+r<h) acc+=tmp[(y+r)*w+x];
   if(y-r-1>=0) acc-=tmp[(y-r-1)*w+x];
   const len=min(h-1,y+r)-max(0,y-r)+1;
   out[y*w+x]=isDilate?(acc>0?1:0):(acc===len?1:0);
  }
 }
 return out;
}

function morphOpen(src,w,h,r){return dilateErode(dilateErode(src,w,h,r,false),w,h,r,true)}
function morphClose(src,w,h,r){return dilateErode(dilateErode(src,w,h,r,true),w,h,r,false)}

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

function extractMonuments(c, cells=[]){
 const W=c.width, H=c.height;
 const sc=min(1, 688/W), w=round(W*sc), h=round(H*sc), n=w*h;
 const g=Engine.make(w,h).getContext('2d');
 g.drawImage(c,0,0,w,h);
 const p=g.getImageData(0,0,w,h).data;

 // 1) Dominant background color via 4-bit quantized RGB histogram + refined mean
 const hist=new Int32Array(4096);
 for(let i=0;i<n;i++){
  const q=4*i, k=((p[q]>>4)<<8)|((p[q+1]>>4)<<4)|(p[q+2]>>4);
  hist[k]++;
 }
 let domK=0, domC=0;
 for(let k=0;k<4096;k++)if(hist[k]>domC){domC=hist[k];domK=k}
 if(domC < n*0.08) return {monuments:[], w, h, sc};
 let br=((domK>>8)&15)*16+8, bg=((domK>>4)&15)*16+8, bb=(domK&15)*16+8;
 let sr=0, sg=0, sb=0, sn=0;
 for(let i=0;i<n;i++){
  const q=4*i;
  if(Math.hypot(p[q]-br, (p[q+1]-bg)*0.85, (p[q+2]-bb)*0.85) < 28){
   sr+=p[q]; sg+=p[q+1]; sb+=p[q+2]; sn++;
  }
 }
 if(sn>=300){ br=sr/sn; bg=sg/sn; bb=sb/sn; }

 // Opponent chromaticity of dominant background (hue-invariant under spotlight gradients!)
 const bgY=0.299*br+0.587*bg+0.114*bb;
 const bgRG=br-bg, bgYB=0.5*(br+bg)-bb;
 const bgChromaMag=Math.hypot(bgRG, bgYB);
 const isColoredBg=(bgChromaMag >= 14);
 const bgDen=max(40, bgY+24);
 const bgNRG=bgRG/bgDen, bgNYB=bgYB/bgDen;

 // 2) Classify hue-invariant background (`isBgLike`) vs foreground artwork (`isFgPx`, `fgStrong`)
 const dist=new Float32Array(n);
 const isBgLike=new Uint8Array(n), isFgPx=new Uint8Array(n), fgStrong=new Uint8Array(n);
 for(let i=0;i<n;i++){
  const q=4*i, r=p[q], gv=p[q+1], b=p[q+2];
  const d=Math.hypot(r-br, (gv-bg)*0.85, (b-bb)*0.85);
  dist[i]=d;
  if(isColoredBg){
   const yv=0.299*r+0.587*gv+0.114*b;
   const den=max(40, yv+24);
   const nrg=(r-gv)/den, nyb=(0.5*(r+gv)-b)/den;
   // Normalized hue-chroma distance from dominant background (immune to spotlight brightness shifts!)
   const hDist=Math.hypot(nrg-bgNRG, (nyb-bgNYB)*0.85);
   const cDist=Math.hypot((r-gv)-bgRG, (0.5*(r+gv)-b)-bgYB);
   if((hDist <= 0.28 || cDist <= 22) && abs(yv-bgY) <= 82){
    isBgLike[i]=1;
   }else{
    if(d>=48 || cDist>=30) isFgPx[i]=1;
    if(d>=64 || cDist>=36) fgStrong[i]=1;
   }
  }else{
   if(d<44) isBgLike[i]=1;
   else{
    if(d>=48) isFgPx[i]=1;
    if(d>=64) fgStrong[i]=1;
   }
  }
 }
 // Exclude detected table cells
 for(const a of cells){
  const x0=max(0,floor(a.x*sc)), y0=max(0,floor(a.y*sc));
  const x1=min(w,ceil((a.x+a.w)*sc)), y1=min(h,ceil((a.y+a.h)*sc));
  for(let y=y0;y<y1;y++){
   fgStrong.fill(0, y*w+x0, y*w+x1);
   isFgPx.fill(0, y*w+x0, y*w+x1);
  }
 }

 // 3) Strip thin 1~3px background blueprint lines & outer page frame hairlines (radius 2 -> 5x5 open)
 const fgThick=morphOpen(fgStrong, w, h, 2);
 const mx=max(8, round(w*0.042)), my=max(6, round(h*0.042));
 for(let y=0;y<my;y++) fgThick.fill(0, y*w, y*w+w);
 for(let y=0;y<h;y++){
  fgThick.fill(0, y*w, y*w+mx);
  fgThick.fill(0, y*w+w-mx, y*w+w);
 }

 // 4) Bridge narrow bevel seams + tight 4px crisp rim capture (rejects distant blueprint glow lines!)
 const fgConn=morphClose(fgThick, w, h, 4);
 const fgHalo=dilateErode(fgConn, w, h, 4, true);
 const fgUnion=new Uint8Array(n);
 for(let i=0;i<n;i++){
  const x=i%w, y=floor(i/w);
  if(y<my || x<mx || x>=w-mx) continue;
  if(fgConn[i] || (fgHalo[i] && isFgPx[i] && dist[i]>=54)) fgUnion[i]=1;
 }

 // 5) Connected components -> Spatial Envelope `env` -> Node U2 Hollow Background Perforation `art`!
 const monuments=[];
 PixelOps.components(fgUnion, w, h, round(n*0.035), round(n*0.78), (box, list)=>{
  const bw=box.r-box.x+1, bh=box.b-box.y+1;
  if(bw > w*0.88 || bw*bh > n*0.78) return;
  const cm=new Uint8Array(n);
  let thickArea=0;
  for(let k=0;k<box.count;k++){
   const idx=list[k]; cm[idx]=1;
   if(fgThick[idx]) thickArea++;
  }
  if(thickArea < n*0.025) return;

  // Spatial envelope `env` (used to gather enclosed coins/icons & absorb partial SAM pieces)
  const filled=fillHoles(cm, w, h);
  const envRaw=filled.slice();
  const bx1=min(w-1, box.r-1), by1=min(h-1, box.b-1);
  for(let y=box.y; y<=by1; y++){
   const row=y*w;
   let xl=-1, xr=-1;
   for(let x=box.x; x<=bx1; x++) if(filled[row+x]){ if(xl<0) xl=x; xr=x; }
   if(xl<0) continue;
   const span=xr-xl+1;
   if(span>=18){
    const cap=min(16, max(4, floor(span/3)));
    let lw=0, rw=0;
    for(let x=xl; x<xl+cap; x++) lw+=filled[row+x];
    for(let x=xr-cap+1; x<=xr; x++) rw+=filled[row+x];
    if(lw>=3 && rw>=3) envRaw.fill(1, row+xl, row+xr+1);
   }
  }
  const env=fillHoles(morphClose(envRaw, w, h, 2), w, h);
  let envArea=0;
  for(let i=0;i<n;i++) envArea+=env[i];
  if(envArea > n*0.70) return;

  // [Node U2] Hollow Interior Background-Pocket Transparency:
  // Inside `env`, keep ONLY genuine non-background artwork pixels (`isFgPx && !isBgLike`)!
  const artRaw=new Uint8Array(n);
  for(let i=0;i<n;i++) if(env[i] && isFgPx[i] && !isBgLike[i]) artRaw[i]=1;
  const art=morphClose(artRaw, w, h, 1);

  // Fill ONLY tiny dark metallic micro-holes (<= 75px at 688w) or non-background recesses;
  // leave ALL large hollow background pockets (green Step chambers, gear spokes, pillar slots) TRANSPARENT!
  const holes=new Uint8Array(n);
  for(let i=0;i<n;i++) if(env[i] && !art[i]) holes[i]=1;
  PixelOps.components(holes, w, h, 1, envArea, (hb, hlist)=>{
   let bgCnt=0;
   for(let k=0;k<hb.count;k++) bgCnt+=isBgLike[hlist[k]];
   if(hb.count <= 75 || bgCnt < hb.count*0.35){
    for(let k=0;k<hb.count;k++) art[hlist[k]]=1;
   }
  });
  // Drop tiny floating specks (< 12px at 688w) inside hollow windows
  PixelOps.components(art, w, h, 1, 11, (sb, slist)=>{
   for(let k=0;k<sb.count;k++) art[slist[k]]=0;
  });

  let artArea=0, ax0=w, ay0=h, ax1=0, ay1=0;
  for(let y=box.y; y<=by1; y++){
   const row=y*w;
   for(let x=box.x; x<=bx1; x++) if(art[row+x]){
    artArea++;
    if(x<ax0)ax0=x; if(x>ax1)ax1=x;
    if(y<ay0)ay0=y; if(y>ay1)ay1=y;
   }
  }
  if(artArea < n*0.035) return;
  const cmRectExt=thickArea / max(1, (bx1-box.x+1)*(by1-box.y+1));
  const hollowFrac=1 - artArea / max(1, envArea);
  // Strict Sculptural Monument Guard: NEVER swallow plain solid rectangular cards (`cmRectExt >= 0.72` & `hollowFrac < 0.12`)!
  // Only genuine complex sculptural monuments (funnels, arches, trophies, gears) qualify!
  if(cmRectExt >= 0.72 && hollowFrac < 0.12) return;

  monuments.push({
   mask: art, env, thick: fgThick, cm,
   x: ax0, y: ay0, r: ax1, b: ay1,
   thickArea, fillArea: envArea, artArea, hollowFrac
  });
 });

 monuments.sort((a,b)=>b.artArea - a.artArea);
 return {monuments, w, h, sc};
}

/**
 * Node U1 + U2: Audits `m` (from MobileSAM / ObjectDetail.group) against thick connected monuments.
 * Promotes severed/shattered monuments into 1 single HOLLOW-TRANSPARENT object (gold/artwork only!).
 */
function unifySeveredStructures(c, m, cells=[]){
 const W=c.width, H=c.height, N=W*H;
 const {monuments, w, h, sc}=extractMonuments(c, cells);
 if(!monuments.length) return m;

 const ids=new Uint16Array(N);
 let nextId=0;
 if(m && m.mask && m.mask.length===N){
  for(let i=0;i<N;i++){
   const v=m.mask[i];
   if(v){ ids[i]=v; if(v>nextId) nextId=v; }
  }
 }
 let changed=false;
 const promotedNames=[];

 const idTotal=new Map();
 for(let y=0;y<h;y++){
  const sy=min(H-1, floor(y/sc));
  for(let x=0;x<w;x++){
   const id=ids[sy*W+min(W-1, floor(x/sc))];
   if(id) idTotal.set(id, (idTotal.get(id)||0)+1);
  }
 }

 for(const mon of monuments){
  const ovThickById=new Map(), ovEnvById=new Map();
  let coveredThick=0;
  for(let y=mon.y; y<=mon.b; y++){
   const sy=min(H-1, floor(y/sc)), row=y*w;
   for(let x=mon.x; x<=mon.r; x++){
    const idx=row+x;
    if(!mon.env[idx]) continue;
    const id=ids[sy*W+min(W-1, floor(x/sc))];
    if(!id) continue;
    ovEnvById.set(id, (ovEnvById.get(id)||0)+1);
    if(mon.cm[idx] && mon.thick[idx]){
     coveredThick++;
     ovThickById.set(id, (ovThickById.get(id)||0)+1);
    }
   }
  }
  const covRatio=coveredThick / max(1, mon.thickArea);
  const overlappingIds=[];
  for(const [id, envOv] of ovEnvById){
   const tOv=ovThickById.get(id)||0;
   const tot=idTotal.get(id)||1;
   if(tOv >= mon.thickArea*0.05 || envOv/tot >= 0.45) overlappingIds.push(id);
  }

  const isSevered=(covRatio >= 0.12 && covRatio <= 0.82 && overlappingIds.length >= 1 && mon.fillArea >= w*h*0.18 && (mon.r-mon.x+1) >= w*0.35 && (mon.b-mon.y+1) >= h*0.40);
  const isMissedHero=(overlappingIds.length === 0 && nextId === 0 && mon.fillArea >= w*h*0.22 && mon.thickArea >= w*h*0.09 && mon.hollowFrac >= 0.15);
  if(!isSevered && !isMissedHero) continue;

  const absorbSet=new Set();
  for(const id of overlappingIds){
   const envOv=ovEnvById.get(id)||0, tot=idTotal.get(id)||1;
   const tOv=ovThickById.get(id)||0;
   if(envOv/tot >= 0.25 || tOv >= mon.thickArea*0.05) absorbSet.add(id);
  }
  if(absorbSet.size){
   for(let i=0;i<N;i++) if(absorbSet.has(ids[i])) ids[i]=0;
  }

  // Paint hollow-perforated artwork mask (`mon.mask`) cleanly at full slide resolution!
  nextId++;
  const fx0=max(0, floor(mon.x/sc)-1), fy0=max(0, floor(mon.y/sc)-1);
  const fx1=min(W-1, ceil((mon.r+1)/sc)+1), fy1=min(H-1, ceil((mon.b+1)/sc)+1);
  for(let Y=fy0; Y<=fy1; Y++){
   const gy=Y*sc, y0=min(h-1, floor(gy)), y1=min(h-1, y0+1), wy=gy-y0;
   for(let X=fx0; X<=fx1; X++){
    const gx=X*sc, x0=min(w-1, floor(gx)), x1=min(w-1, x0+1), wx=gx-x0;
    const v=(1-wy)*((1-wx)*mon.mask[y0*w+x0] + wx*mon.mask[y0*w+x1])
           + wy*((1-wx)*mon.mask[y1*w+x0] + wx*mon.mask[y1*w+x1]);
    if(v>=0.5) ids[Y*W+X]=nextId;
   }
  }
  changed=true;
  promotedNames.push('투명 통합 조형물');
 }

 if(!changed) return m;
 const remap=new Map();
 let count=0;
 for(let i=0;i<N;i++){
  const v=ids[i];
  if(!v) continue;
  let nv=remap.get(v);
  if(!nv){ nv=++count; remap.set(v, nv); }
  ids[i]=nv;
 }
 return {mask:ids, photo:true, count, refined:true, unifiedMonument:true, kind:m?.kind || (promotedNames.length?'투명 통합 조형물':'')};
}

window.MonumentGraph={extractMonuments, unifySeveredStructures};
})();

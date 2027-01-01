(()=>{
'use strict';
const {min,max,round,abs,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v10.1 — Browser-Native Whole-Monument Structural Closure Graph (Nodes U0, U1, U2)
 *
 * 핵심 규칙 ("어디서부터 어디까지 분리할지 모호하거나 연결 구조물이 절단된 경우 전체를 하나의 개체로 통합"):
 * 1) 지배 배경색 대비(`dist >= 52`)에서 얇은 1~3px 배경 설계도·외곽 프레임 선을 형태학적 열림으로 제거
 * 2) 굵은 연결 구조물(깔때기·트로피·기어·아치·기둥·3D 조형물)을 연결 그래프로 묶고
 *    내부 구획(예: 깔때기 안 Step 1/2/3 공간)을 행별 벽면 폐쇄 + 외곽 이중 베벨 테두리 포착으로 완성
 * 3) MobileSAM 부분 분할(`m`)이 연결 조형물 `C_k`를 10%~85%만 잘라내고 나머지를 배경에 남겼거나
 *    3개 이상 파편으로 쪼갠 경우, `C_k` 전체를 단일 온전 개체로 통합 승격!
 */

function dilateErode(src,w,h,r,isDilate){
 // Fast separable 1D box-approx morphological open/close on Uint8Array(0/1)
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
 // Flood-fill exterior 0s from image borders; anything unreached becomes 1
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
 // Work at fast normalized resolution (max width 688) then upsample cleanly to W x H!
 const sc=min(1, 688/W), w=round(W*sc), h=round(H*sc), n=w*h;
 const g=Engine.make(w,h).getContext('2d');
 g.drawImage(c,0,0,w,h);
 const p=g.getImageData(0,0,w,h).data;

 // 1) Dominant background color via 4-bit quantized RGB histogram
 const hist=new Int32Array(4096);
 for(let i=0;i<n;i++){
  const q=4*i, k=((p[q]>>4)<<8)|((p[q+1]>>4)<<4)|(p[q+2]>>4);
  hist[k]++;
 }
 let domK=0, domC=0;
 for(let k=0;k<4096;k++)if(hist[k]>domC){domC=hist[k];domK=k}
 if(domC < n*0.08) return {monuments:[], w, h, sc};
 const br=((domK>>8)&15)*16+8, bg=((domK>>4)&15)*16+8, bb=(domK&15)*16+8;

 // 2) Perceptual contrast from dominant background
 const dist=new Float32Array(n), fgRaw=new Uint8Array(n);
 for(let i=0;i<n;i++){
  const q=4*i, dr=p[q]-br, dg=(p[q+1]-bg)*0.85, db=(p[q+2]-bb)*0.85;
  const d=Math.hypot(dr,dg,db);
  dist[i]=d;
  if(d>=64) fgRaw[i]=1;
 }
 // Exclude detected table cells
 for(const a of cells){
  const x0=max(0,floor(a.x*sc)), y0=max(0,floor(a.y*sc));
  const x1=min(w,ceil((a.x+a.w)*sc)), y1=min(h,ceil((a.y+a.h)*sc));
  for(let y=y0;y<y1;y++) fgRaw.fill(0, y*w+x0, y*w+x1);
 }

 // 3) Strip thin 1~3px background blueprint lines & outer page frame hairlines (radius 2 -> 5x5 open at 688px!)
 const rOpen=max(1, round(2*sc*(W/688)));
 const fgThick=morphOpen(fgRaw, w, h, 2);
 const mx=max(8, round(w*0.042)), my=max(6, round(h*0.042));
 for(let y=0;y<my;y++) fgThick.fill(0, y*w, y*w+w);
 for(let y=0;y<h;y++){
  fgThick.fill(0, y*w, y*w+mx);
  fgThick.fill(0, y*w+w-mx, y*w+w);
 }

 // 4) Bridge narrow bevel/highlight seams + re-attach outer parallel double-bevel rails (up to 5px)
 const fgConn=morphClose(fgThick, w, h, 4);
 const fgHalo=dilateErode(fgConn, w, h, 5, true);
 const fgUnion=new Uint8Array(n);
 for(let i=0;i<n;i++){
  const x=i%w, y=floor(i/w);
  if(y<my || x<mx || x>=w-mx) continue;
  if(fgConn[i] || (fgHalo[i] && dist[i]>=46 && fgRaw[i])) fgUnion[i]=1;
 }

 // 5) Connected components + enclosed-chamber row closure!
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

  const filled=fillHoles(cm, w, h);
  const closed=filled.slice();
  for(let y=box.y; y<=box.b; y++){
   const row=y*w;
   let xl=-1, xr=-1;
   for(let x=box.x; x<=box.r; x++) if(filled[row+x]){ if(xl<0) xl=x; xr=x; }
   if(xl<0) continue;
   const span=xr-xl+1;
   if(span>=18){
    const cap=min(16, max(4, floor(span/3)));
    let lw=0, rw=0;
    for(let x=xl; x<xl+cap; x++) lw+=filled[row+x];
    for(let x=xr-cap+1; x<=xr; x++) rw+=filled[row+x];
    if(lw>=3 && rw>=3) closed.fill(1, row+xl, row+xr+1);
   }
  }
  const smooth=fillHoles(morphClose(closed, w, h, 2), w, h);
  let fillArea=0;
  for(let i=0;i<n;i++) fillArea+=smooth[i];
  if(fillArea > n*0.70) return;

  monuments.push({
   mask: smooth, thick: fgThick, cm,
   x: box.x, y: box.y, r: box.r, b: box.b,
   thickArea, fillArea
  });
 });

 monuments.sort((a,b)=>b.fillArea - a.fillArea);
 return {monuments, w, h, sc};
}

/**
 * Node U1: Audits `m` (from MobileSAM / ObjectDetail.group) against thick connected monuments.
 * If `m` severed a connected structural monument (covering 10%..85% of it) or shattered it into 3+ pieces,
 * OR missed a dominant central monument completely, promotes the whole connected monument into 1 clean object!
 */
function unifySeveredStructures(c, m, cells=[]){
 const W=c.width, H=c.height, N=W*H;
 const {monuments, w, h, sc}=extractMonuments(c, cells);
 if(!monuments.length) return m;

 const ids=(m && m.mask && m.mask.length===N)? m.mask : new Uint16Array(N);
 let nextId=(m && m.count)? m.count : 0;
 let changed=false;
 const promotedNames=[];

 // Compute area of each existing object id at low-res scale
 const idTotal=new Map();
 for(let y=0;y<h;y++){
  const sy=min(H-1, floor(y/sc));
  for(let x=0;x<w;x++){
   const id=ids[sy*W+min(W-1, floor(x/sc))];
   if(id) idTotal.set(id, (idTotal.get(id)||0)+1);
  }
 }

 for(const mon of monuments){
  const ovThickById=new Map(), ovFillById=new Map();
  let coveredThick=0;
  for(let y=mon.y; y<=mon.b; y++){
   const sy=min(H-1, floor(y/sc)), row=y*w;
   for(let x=mon.x; x<=mon.r; x++){
    const idx=row+x;
    if(!mon.mask[idx]) continue;
    const id=ids[sy*W+min(W-1, floor(x/sc))];
    if(!id) continue;
    ovFillById.set(id, (ovFillById.get(id)||0)+1);
    if(mon.cm[idx] && mon.thick[idx]){
     coveredThick++;
     ovThickById.set(id, (ovThickById.get(id)||0)+1);
    }
   }
  }
  const covRatio=coveredThick / max(1, mon.thickArea);
  const overlappingIds=[];
  for(const [id, fillOv] of ovFillById){
   const tOv=ovThickById.get(id)||0;
   const tot=idTotal.get(id)||1;
   if(tOv >= mon.thickArea*0.06 || fillOv/tot >= 0.55) overlappingIds.push(id);
  }

  const isSevered=(covRatio >= 0.10 && covRatio <= 0.86 && overlappingIds.length >= 1);
  const isShattered=(overlappingIds.length >= 2 && covRatio >= 0.35);
  const isMissedHero=(overlappingIds.length === 0 && mon.fillArea >= w*h*0.14 && mon.thickArea >= w*h*0.06);
  if(!isSevered && !isShattered && !isMissedHero) continue;

  // Absorb partial fragments belonging primarily to this monument (removes stray side triangles/bowls!)
  const absorbSet=new Set();
  for(const id of overlappingIds){
   const fillOv=ovFillById.get(id)||0, tot=idTotal.get(id)||1;
   const tOv=ovThickById.get(id)||0;
   if(fillOv/tot >= 0.25 || tOv >= mon.thickArea*0.05) absorbSet.add(id);
  }
  if(absorbSet.size){
   for(let i=0;i<N;i++) if(absorbSet.has(ids[i])) ids[i]=0;
  }

  // Paint unified monument into full-res `ids` mask (with clean bilinear threshold so edges are smooth!)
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
  promotedNames.push('통합 구조물');
 }

 if(!changed) return m;
 // Re-pack IDs contiguously 1..K and mark `refined: true` so Joint Bilateral Edge Matting polishes the outer rim!
 const remap=new Map();
 let count=0;
 for(let i=0;i<N;i++){
  const v=ids[i];
  if(!v) continue;
  let nv=remap.get(v);
  if(!nv){ nv=++count; remap.set(v, nv); }
  ids[i]=nv;
 }
 return {mask:ids, photo:true, count, refined:true, unifiedMonument:true, kind:m?.kind || (promotedNames.length?'통합 구조물':'')};
}

window.MonumentGraph={extractMonuments, unifySeveredStructures};
})();

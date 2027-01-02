(()=>{
'use strict';
const {min,max,round,abs,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v11.0 — Neural Foreground Consensus Graph (Nodes N0, N1, N2)
 *
 * 100% 신경망 기반(RMBG-1.4 Q8 44MB + MobileSAM 45MB) 합의 그래프:
 * - Node N0 (`proposalsFromFg`): RMBG-1.4 신경망 전경 맵에서 독립 전경 덩어리의 박스 프롬프트를 추출해
 *   MobileSAM에 공급한다 (기존 색상 휴리스틱이 놓치던 어두운 액자·복합 조형물 탐색 보강).
 * - Node N1 (신경망 투영 그림자·배경 파편 거부): MobileSAM 개체의 평균 신경망 전경 확률이 `meanFg < 0.22`이면
 *   투영 그림자(회색 구름)·외곽 장식 파편으로 판정해 제거하고, 본체에서 떨어진 저확률 점 파편(나무결 등)도 정화한다.
 * - Node N2A (속빈 복합 조형물 복원): RMBG-1.4가 검출한 속빈 조형물(예: 금색 깔때기+트로피)을
 *   MobileSAM이 일부만 잘랐거나 놓친 경우, RMBG-1.4의 정확한 속빈 투명 실루엣으로 단일 통합한다.
 * - Node N2B (맞닿은 고확률 부속품 복원): 고질감 물리 소품(예: 회중시계)에 직접 맞닿아 있는
 *   RMBG-1.4 고확률(`>= 155`) 어두운 부속품(열린 뚜껑·테두리)을 종이/책 배경 번짐 없이 본체에 결합한다.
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

// Node N0: Generate clean neural box prompts from RMBG-1.4 foreground components (`0.4% .. 48%` of slide)
function proposalsFromFg(fgProb,W,H){
 if(!fgProb || fgProb.length!==W*H) return [];
 const k=min(1, 480/W, 360/H), w=round(W*k), h=round(H*k), n=w*h;
 const bin=new Uint8Array(n);
 for(let y=0;y<h;y++){
  const sy=min(H-1, floor(y/k))*W, row=y*w;
  for(let x=0;x<w;x++) if(fgProb[sy+min(W-1, floor(x/k))]>=115) bin[row+x]=1;
 }
 const out=[];
 PixelOps.components(bin,w,h,round(n*0.004),round(n*0.48),a=>{
  const bw=a.r-a.x, bh=a.b-a.y;
  if(min(bw,bh)<min(w,h)*0.05 || bw*bh>n*0.58) return;
  const pad=max(3, round(min(bw,bh)*0.04));
  const box=[
   max(0, round((a.x-pad)/k)),
   max(0, round((a.y-pad)/k)),
   min(W-1, round((a.r+pad)/k)),
   min(H-1, round((a.b+pad)/k))
  ];
  out.push({box, points:[], neural:true, count:a.count});
 });
 return out.sort((a,b)=>b.count-a.count).slice(0,8);
}

// Node G0: Detect whether RMBG-1.4 is classifying a giant flat container/book-page as foreground
function isContainerFgMap(p,fgProb,W,H){
 let hiCnt=0, loCnt=0, flatHi=0;
 let hiR=0, hiG=0, hiB=0, loR=0, loG=0, loB=0;
 for(let y=1;y<H-1;y+=2){
  const row=y*W;
  for(let x=1;x<W-1;x+=2){
   const i=row+x, k=4*i;
   if(fgProb[i]>=95){
    hiCnt++; hiR+=p[k]; hiG+=p[k+1]; hiB+=p[k+2];
    const g=abs(p[k+1-4]-p[k+1+4])+abs(p[k+1-4*W]-p[k+1+4*W]);
    if(g<14) flatHi++;
   }else{
    loCnt++; loR+=p[k]; loG+=p[k+1]; loB+=p[k+2];
   }
  }
 }
 const samp=max(1,hiCnt+loCnt);
 const cDist=(hiCnt&&loCnt)?(abs(hiR/hiCnt-loR/loCnt)+abs(hiG/hiCnt-loG/loCnt)+abs(hiB/hiCnt-loB/loCnt))/3:0;
 return (hiCnt/samp>0.45 && flatHi/samp>0.25 && cDist>42);
}

// Nodes N1 & N2: Fuse MobileSAM mask `m` with RMBG-1.4 neural foreground probability `fgProb`
function fuse(c,m,fgProb){
 const W=c.width, H=c.height, N=W*H;
 if(!fgProb || fgProb.length!==N) return m;

 const p=c.getContext('2d').getImageData(0,0,W,H).data;
 const containerMode=isContainerFgMap(p,fgProb,W,H);
 const botIds=m?.botanicalIds || new Set();
 const ids=new Uint16Array(N);
 let nextId=0;
 if(m && m.mask && m.mask.length===N){
  for(let i=0;i<N;i++){
   const v=m.mask[i];
   if(v){ ids[i]=v; if(v>nextId) nextId=v; }
  }
 }

 let vetoed=0, specks=0, promoted=0, attached=0;

 // -------------------------------------------------------------------------
 // Node N1: Neural Cast-Shadow & Background-Artifact Veto (Botanical & Container Safe!)
 // -------------------------------------------------------------------------
 if(nextId>0){
  const sumFg=new Float64Array(nextId+1), cntId=new Uint32Array(nextId+1);
  const hiTex=new Uint32Array(nextId+1), totTex=new Uint32Array(nextId+1);
  for(let y=1;y<H-1;y++){
   const row=y*W;
   for(let x=1;x<W-1;x++){
    const i=row+x, id=ids[i];
    if(!id) continue;
    sumFg[id]+=fgProb[i]; cntId[id]++;
    if(((x|y)&1)===0){
     const g=4*i+1;
     totTex[id]++;
     if(abs(p[g-4]-p[g+4])+abs(p[g-4*W]-p[g+4*W])>20) hiTex[id]++;
    }
   }
  }
  const drop=new Set();
  for(let id=1;id<=nextId;id++){
   if(!cntId[id] || botIds.has(id)) continue;
   const meanFg=sumFg[id]/(255*cntId[id]);
   // Veto blurry cast shadows, wood-table blobs & outer decorative bars (`meanFg < 0.22`).
   // Botanical branches (`botIds`) are already protected above so leaves & thin stems over wood are NEVER dropped!
   if(meanFg < 0.22){ drop.add(id); vetoed++; }
  }
  if(drop.size){
   for(let i=0;i<N;i++) if(drop.has(ids[i])) ids[i]=0;
  }

  // Purge tiny disconnected wood-grain / background specks whose neural foreground probability is low (< 0.38)
  // NEVER purge botanical stem/bud components (`botIds`)!
  const minFleck=max(90, round(N*0.00035));
  const comps=[], mainById=new Map();
  const labels=PixelOps.components(ids,W,H,1,N,a=>{
   let oid=0;
   for(let y=a.y;y<a.b&&!oid;y++) for(let x=a.x;x<a.r;x++) if(ids[y*W+x]){oid=ids[y*W+x];break}
   const rec={cid:a.id, oid, x:a.x, y:a.y, r:a.r, b:a.b, count:a.count};
   comps.push(rec);
   const cur=mainById.get(oid);
   if(!cur || rec.count>cur.count) mainById.set(oid, rec);
  });
  const purgeCid=new Set();
  for(const cp of comps){
   if(botIds.has(cp.oid)) continue;
   const main=mainById.get(cp.oid);
   if(!main || cp.cid===main.cid) continue;
   if(cp.count < minFleck){
    let sFg=0, cPx=0;
    for(let y=cp.y;y<cp.b;y++) for(let x=cp.x;x<cp.r;x++){
     const i=y*W+x;
     if(labels[i]===cp.cid){ sFg+=fgProb[i]; cPx++; }
    }
    if(cPx && sFg/(255*cPx) < 0.38){ purgeCid.add(cp.cid); specks++; }
   }
  }
  if(purgeCid.size){
   for(let i=0;i<N;i++) if(ids[i]&&purgeCid.has(labels[i])) ids[i]=0;
  }
 }

 // -------------------------------------------------------------------------
 // Node N2A: Neural Hollow-Monument Completion (e.g. Ren S05 Golden Funnel+Trophy)
 // Skip on container/book scenes where RMBG-1.4 segments the entire book page!
 // -------------------------------------------------------------------------
 const sc=min(1, 512/W), sw=round(W*sc), sh=round(H*sc), sn=sw*sh;
 if(!containerMode){
 const fgBin=new Uint8Array(sn);
 for(let y=0;y<sh;y++){
  const sy=min(H-1, floor(y/sc))*W, row=y*sw;
  for(let x=0;x<sw;x++) if(fgProb[sy+min(W-1, floor(x/sc))]>=120) fgBin[row+x]=1;
 }
 PixelOps.components(fgBin,sw,sh,round(sn*0.04),round(sn*0.42),(a,list)=>{
  const cm=new Uint8Array(sn);
  for(let k=0;k<a.count;k++) cm[list[k]]=1;
  const filled=fillHoles(cm,sw,sh);
  let fillCnt=0;
  for(let i=0;i<sn;i++) fillCnt+=filled[i];
  // Strictly hollow complex sculptural monuments (filled area >= 1.18x artwork area)
  if(fillCnt < a.count*1.18 || fillCnt > sn*0.65) return;

  // Check how much of this neural hollow monument was covered by MobileSAM
  let cov=0;
  const hitIds=new Map();
  for(let k=0;k<a.count;k++){
   const idx=list[k], x=idx%sw, y=floor(idx/sw);
   const id=ids[min(H-1, floor(y/sc))*W + min(W-1, floor(x/sc))];
   if(id){ cov++; hitIds.set(id, (hitIds.get(id)||0)+1); }
  }
  const covRatio=cov/max(1,a.count);
  const existingObjs=new Set();
  for(let i=0;i<N;i++) if(ids[i]) existingObjs.add(ids[i]);
  const isSevered=(covRatio>=0.08 && covRatio<=0.84);
  const isMissed=(covRatio<0.08 && existingObjs.size<=2);
  if(!isSevered && !isMissed) return;

  // Clear partial fragments inside this monument's envelope
  const clearSet=new Set();
  for(const [id, cnt] of hitIds) if(cnt >= a.count*0.04) clearSet.add(id);
  if(clearSet.size) for(let i=0;i<N;i++) if(clearSet.has(ids[i])) ids[i]=0;

  // Paint exact full-resolution RMBG-1.4 hollow neural silhouette!
  nextId++;
  const fx0=max(0, floor(a.x/sc)-2), fy0=max(0, floor(a.y/sc)-2);
  const fx1=min(W-1, ceil(a.r/sc)+2), fy1=min(H-1, ceil(a.b/sc)+2);
  for(let Y=fy0;Y<=fy1;Y++){
   const row=Y*W, gy=min(sh-1, floor(Y*sc))*sw;
   for(let X=fx0;X<=fx1;X++){
    if(filled[gy+min(sw-1, floor(X*sc))] && fgProb[row+X]>=115) ids[row+X]=nextId;
   }
  }
  promoted++;
 });
 }

 // -------------------------------------------------------------------------
 // Node N2B: Neural Missing Contacting Prop-Part Attachment (e.g. Pocket Watch Open Lid!)
 // -------------------------------------------------------------------------
 // Estimate slide bright paper/linen luminance so we NEVER bleed from a prop onto a bright open book page
 let brightCnt=0;
 for(let i=0;i<N;i+=8){
  const q=4*i;
  if(0.299*p[q]+0.587*p[q+1]+0.114*p[q+2] > 195) brightCnt++;
 }
 const hasBrightPaper=(brightCnt > (N/8)*0.22);

 const props=new Map();
 for(let i=0;i<N;i++){
  const id=ids[i]; if(!id || botIds.has(id)) continue;
  const x=i%W, y=floor(i/W);
  let a=props.get(id);
  if(!a){a={id,l:x,t:y,r:x,b:y,count:0};props.set(id,a)}
  a.count++; if(x<a.l)a.l=x; if(x>a.r)a.r=x; if(y<a.t)a.t=y; if(y>a.b)a.b=y;
 }
 for(const prop of props.values()){
  const pw=prop.r-prop.l+1, ph=prop.b-prop.t+1;
  if(prop.count<N*0.004 || prop.count>N*0.14 || pw>W*0.38 || ph>H*0.42) continue;
  // Require high physical detail (metallic/textured prop, not a smooth card or green leaf!)
  let tot=0, hi=0, green=0;
  for(let y=max(1,prop.t);y<=min(H-2,prop.b);y+=2){
   const row=y*W;
   for(let x=max(1,prop.l);x<=min(W-2,prop.r);x+=2){
    if(ids[row+x]!==prop.id) continue;
    const q=4*(row+x), g=q+1;
    tot++;
    if(abs(p[g-4]-p[g+4])+abs(p[g-4*W]-p[g+4*W])>24) hi++;
    if(p[q+1]>p[q]+2 && p[q+1]>p[q+2]+10) green++;
   }
  }
  if(tot<40 || hi/tot<0.30 || green/tot>=0.15) continue;

  const pad=min(64, max(28, round(min(pw,ph)*0.48)));
  const rx0=max(0,prop.l-pad), ry0=max(0,prop.t-pad);
  const rx1=min(W-1,prop.r+pad), ry1=min(H-1,prop.b+pad);
  const rw=rx1-rx0+1, rh=ry1-ry0+1, rn=rw*rh;
  const own=new Uint8Array(rn), cand=new Uint8Array(rn);
  for(let y=0;y<rh;y++){
   const gy=ry0+y, row=gy*W, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const idx=row+rx0+x;
    if(ids[idx]===prop.id){ own[rrow+x]=1; continue; }
    if(ids[idx]) continue;
    // Must be strong neural foreground (`fgProb >= 155`) AND not bright white book paper!
    if(fgProb[idx]<155) continue;
    const q=4*idx, lum=0.299*p[q]+0.587*p[q+1]+0.114*p[q+2];
    if(hasBrightPaper && lum>172) continue;
    cand[rrow+x]=1;
   }
  }
  // Morphological 3x3 open strips thin 1-3px straight book-edge hairlines while keeping solid lids/bezels!
  const er=new Uint8Array(rn), op=new Uint8Array(rn);
  for(let y=1;y<rh-1;y++)for(let x=1;x<rw-1;x++){
   const i=y*rw+x;
   if(cand[i]&&cand[i-1]&&cand[i+1]&&cand[i-rw]&&cand[i+rw]) er[i]=1;
  }
  for(let y=1;y<rh-1;y++)for(let x=1;x<rw-1;x++){
   const i=y*rw+x;
   if(er[i]||er[i-1]||er[i+1]||er[i-rw]||er[i+rw]) op[i]=1;
  }
  // BFS strictly from pixels touching `own` within 4px through `op`
  const vis=new Uint8Array(rn), qb=new Int32Array(rn);
  let tail=0;
  for(let y=0;y<rh;y++){
   const rrow=y*rw;
   for(let x=0;x<rw;x++){
    if(!op[rrow+x]) continue;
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
    if(nx<0||nx>=rw||ny<0||ny>=rh) continue;
    const j=ny*rw+nx;
    if(op[j]&&!vis[j]){ vis[j]=1; qb[tail++]=j; }
   }
  }
  if(tail>=80 && tail<=prop.count*0.95){
   for(let k=0;k<tail;k++){
    const ri=qb[k], x=ri%rw, y=floor(ri/rw);
    ids[(ry0+y)*W+(rx0+x)]=prop.id;
   }
   attached++;
  }
 }

 if(!vetoed && !specks && !promoted && !attached) return m?{...m, fgProb}:m;

 // Compact IDs cleanly & attach `fgProb` for Node H0 (clean background heal) and Node N3 (neural edge matting)!
 const remap=new Map();
 let count=0;
 for(let i=0;i<N;i++){
  const v=ids[i]; if(!v) continue;
  let nv=remap.get(v);
  if(!nv){ nv=++count; remap.set(v, nv); }
  ids[i]=nv;
 }
 return {mask:ids, photo:true, count, refined:true, kind:m?.kind||'', fgProb, neuralStats:{vetoed, specks, promoted, attached}};
}

window.NeuralGraph={proposalsFromFg, fuse};
})();

(()=>{
'use strict';
const {min,max,round,abs,floor,ceil}=Math;

/**
 * PPTX Multi Layers Studio v10.0 — Browser-Native Graph Engineering Module
 * - Node S0: Mirror-Symmetry Sub-Pixel Watermark Cloner (left-bottom <-> right-bottom scrollwork)
 * - Node P0/P1: Bevel-Locked Metallic Plaque Interior 1D Sheen Restorer
 */

function tryMirrorCornerClone(canvas, match){
 const w=canvas.width, h=canvas.height;
 const {x,y,k}=match;
 const pad=max(4, round(k*4));
 const rx0=max(0, x-pad), ry0=max(0, y-pad);
 const rx1=min(w, x+round(98*k)+pad), ry1=min(h, y+round(12*k)+pad);
 const rw=rx1-rx0, rh=ry1-ry0;
 if(rw<24 || rh<10 || rx0 < w*0.72 || ry0 < h*0.82) return null;

 // Measure mirror NCC on a clean surround band ABOVE and LEFT of the watermark!
 const ctx=canvas.getContext('2d');
 const src=ctx.getImageData(0,0,w,h).data;
 const luma=(px,py)=>{
  const q=4*(min(h-1,max(0,py))*w+min(w-1,max(0,px)));
  return 0.299*src[q]+0.587*src[q+1]+0.114*src[q+2];
 };

 let bestDx=0, bestNcc=-1;
 const sy0=max(0, ry0-max(22, round(rh*1.5))), sy1=ry0-2;
 const sx0=max(round(w*0.70), rx0-24), sx1=rx1;
 if(sy1<=sy0+6 || sx1<=sx0+20) return null;

 for(let dx=-4; dx<=4; dx++){
  let sA=0, sB=0, sAA=0, sBB=0, sAB=0, cnt=0;
  for(let py=sy0; py<sy1; py+=2){
   for(let px=sx0; px<sx1; px+=2){
    const mx=(w-1-px)+dx;
    if(mx<0 || mx>=w) continue;
    const a=luma(px,py), b=luma(mx,py);
    sA+=a; sB+=b; sAA+=a*a; sBB+=b*b; sAB+=a*b; cnt++;
   }
  }
  if(cnt<40) continue;
  const mA=sA/cnt, mB=sB/cnt;
  const vA=sAA/cnt-mA*mA, vB=sBB/cnt-mB*mB;
  if(vA<36 || vB<36) continue;
  const ncc=(sAB/cnt-mA*mB)/Math.sqrt(vA*vB);
  if(ncc>bestNcc){ bestNcc=ncc; bestDx=dx; }
 }
 if(bestNcc < 0.70) return null;

 // Clone mirrored corner pixels with 2px feathered border!
 const out=Engine.make(w,h), g=out.getContext('2d');
 g.drawImage(canvas,0,0);
 const dstImg=g.getImageData(rx0,ry0,rw,rh), d=dstImg.data;
 for(let py=0; py<rh; py++){
  for(let px=0; px<rw; px++){
   const gx=rx0+px, gy=ry0+py;
   const mx=min(w-1, max(0, (w-1-gx)+bestDx));
   const sq=4*(gy*w+mx), dq=4*(py*rw+px);
   const edgeDist=min(px+1, rw-px, py+1, rh-py);
   const alpha=min(1, edgeDist/3);
   d[dq]  =round(d[dq]*(1-alpha)+src[sq]*alpha);
   d[dq+1]=round(d[dq+1]*(1-alpha)+src[sq+1]*alpha);
   d[dq+2]=round(d[dq+2]*(1-alpha)+src[sq+2]*alpha);
  }
 }
 g.putImageData(dstImg, rx0, ry0);
 return out;
}

/**
 * Node P0/P1 Browser Port: Restores horizontal 3D-bevelled metallic plaques cleanly
 * when text sits inside a double-bevel framed plaque, locking outer 4px bevel & endcaps!
 */
function healMetallicPlaquesOnBg(slide){
 const bgLayer=slide?.layers?.find(l=>l.type==='background' && l.canvas);
 const orig=slide?.original;
 if(!bgLayer || !orig) return 0;
 const W=orig.width, H=orig.height;
 if(W<480 || H<240) return 0;
 const textLayers=slide.layers.filter(l=>l.type==='text' && l.text && !l.text.includes('\n'));
 if(!textLayers.length) return 0;

 const oData=orig.getContext('2d').getImageData(0,0,W,H).data;
 const bCtx=bgLayer.canvas.getContext('2d');
 const bImg=bCtx.getImageData(0,0,W,H), bData=bImg.data;
 const luma=(arr,x,y)=>{
  const q=4*(min(H-1,max(0,y))*W+min(W-1,max(0,x)));
  return 0.299*arr[q]+0.587*arr[q+1]+0.114*arr[q+2];
 };

 let healed=0;
 for(const tl of textLayers){
  const tx=round(tl.x), ty=round(tl.y), tw=round(tl.w), th=round(tl.h);
  if(tw<36 || tw>W*0.36 || th<12 || th>52) continue;
  // Find horizontal top/bottom bevel lines via row-wise vertical gradient |Gy|
  const t0=max(3, ty-20), t1=min(H-4, ty+3);
  const b0=max(3, ty+th-3), b1=min(H-4, ty+th+20);
  let yTop=-1, yBot=-1, maxT=0, maxB=0;
  const rowGy=y=>{
   let s=0, n=0;
   for(let x=max(1,tx); x<min(W-1,tx+tw); x+=2){
    s+=abs(luma(oData,x,y+1)-luma(oData,x,y-1)); n++;
   }
   return n? s/n : 0;
  };
  for(let y=t0; y<=t1; y++){ const v=rowGy(y); if(v>maxT){maxT=v; yTop=y;} }
  for(let y=b0; y<=b1; y++){ const v=rowGy(y); if(v>maxB){maxB=v; yBot=y;} }
  const ph=yBot-yTop+1;
  if(maxT<18 || maxB<18 || ph<22 || ph>84) continue;
  // Verify double-bevel inner rim & dark exterior contrast
  let inTop=0, inBot=0, outL=0, outN=0, bodyVals=[];
  for(let y=yTop+2; y<min(yBot,yTop+6); y++) inTop+=rowGy(y);
  for(let y=max(yTop,yBot-5); y<yBot-1; y++) inBot+=rowGy(y);
  if(min(inTop, inBot) < 42) continue;
  for(let x=max(0,tx); x<min(W,tx+tw); x+=3){
   outL+=luma(oData,x,max(0,yTop-7))+luma(oData,x,min(H-1,yBot+7)); outN+=2;
   for(let y=yTop+4; y<=yBot-4; y+=3) bodyVals.push(luma(oData,x,y));
  }
  if(!outN || bodyVals.length<20) continue;
  bodyVals.sort((a,b)=>a-b);
  const plL=bodyVals[floor(bodyVals.length*0.75)];
  const bodySpan=bodyVals[floor(bodyVals.length*0.92)]-bodyVals[floor(bodyVals.length*0.45)];
  if(plL<120 || plL-(outL/outN)<55 || bodySpan<10) continue;

  // Lock top 4px & bottom 4px bevel borders from original `oData` and restore interior via 1D row median!
  const px0=max(0, tx-14), px1=min(W-1, tx+tw+14);
  for(let y=yTop; y<=yBot; y++){
   const isRim=(y<yTop+4 || y>yBot-4);
   if(isRim){
    for(let x=px0; x<=px1; x++){
     const q=4*(y*W+x);
     bData[q]=oData[q]; bData[q+1]=oData[q+1]; bData[q+2]=oData[q+2];
    }
    continue;
   }
   // Sample clean bright metallic gold pixels along row y
   const rs=[], gs=[], bs=[];
   for(let x=px0; x<=px1; x++){
    const lv=luma(oData,x,y);
    if(lv>=plL-28){ const q=4*(y*W+x); rs.push(oData[q]); gs.push(oData[q+1]); bs.push(oData[q+2]); }
   }
   if(rs.length<6) continue;
   rs.sort((a,b)=>a-b); gs.sort((a,b)=>a-b); bs.sort((a,b)=>a-b);
   const mr=rs[rs.length>>1], mg=gs[gs.length>>1], mb=bs[bs.length>>1];
   for(let x=max(px0+4, tx-3); x<=min(px1-4, tx+tw+3); x++){
    const lv=luma(oData,x,y);
    if(lv<plL-18){
     const q=4*(y*W+x);
     bData[q]=mr; bData[q+1]=mg; bData[q+2]=mb;
    }
   }
  }
  healed++;
 }
 if(healed>0) bCtx.putImageData(bImg,0,0);
 return healed;
}

window.PlaqueGraph={tryMirrorCornerClone, healMetallicPlaquesOnBg};
})();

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
function evaluate(a,p,W,H,paperTone=null){
 const {x,y,w,h,data}=a;
 let total=0,texture=0,line=0,edge=0,flatPaper=0,edgePaper=0,edgeTot=0;
 const dHist=new Uint32Array(256);
 const bandH=max(8,round(h*0.14));
 for(let j=1;j<h-1;j+=2)for(let i=1;i<w-1;i+=2){
  const z=j*w+i;
  if(!data[z])continue;
  const q=((y+j)*W+x+i)*4;
  const d=abs(p[q+1-4]-p[q+1+4])+abs(p[q+1-W*4]-p[q+1+W*4]);
  total++;dHist[min(255,d|0)]++;if(d>20)texture++;
  if(paperTone){
   const isPap=(d<18 && abs(p[q]-paperTone[0])+abs(p[q+1]-paperTone[1])+abs(p[q+2]-paperTone[2])<62);
   if(isPap)flatPaper++;
   if(j<bandH || j>=h-bandH){ edgeTot++; if(isPap)edgePaper++; }
  }
  if(!data[z-1]||!data[z+1]||!data[z-w]||!data[z+w]){
   line++;if(d>19)edge++
  }
 }
 let p90=255, acc=0;
 for(let v=0;v<256;v++){acc+=dHist[v];if(acc>=total*0.90){p90=v;break}}
 const detail=texture/max(1,total),support=edge/max(1,line);
 // Reject pure blurry cast shadows (`support < 0.22 && p90 < 32`)!
 if(support<0.22&&p90<32)return false;
 // [v11.2 Node G1] Reject full-height background page/canvas slabs (e.g. open book left/right pages)
 // that cover >= 80% of slide height & are predominantly smooth light paper/canvas tone!
 if(paperTone && h>H*0.80 && w>W*0.16 && a.count>W*H*0.12){
  const fp=flatPaper/max(1,total), ep=edgePaper/max(1,edgeTot);
  if(fp>0.30 || ep>0.40 || (w>W*0.30 && fp>0.18)) return false;
 }
 const sides=+(x<=2)+(y<=2)+(x+w>=W-2)+(y+h>=H-2);
 a.rank=a.score+.17*support+.14*min(1,detail*6)+.22*Math.sqrt(a.count/(W*H))+(a.cluster?.13:0);
 return !(sides&&min(w/W,h/H)<.08&&max(w/h,h/w)>3||sides>=2&&detail<.1||sides&&detail<.023||sides>=2&&max(w/W,h/H)>.86||detail<.008&&support<.28)
}
function select(bag,c){
 const W=c.width,H=c.height,n=W*H,p=c.getContext('2d').getImageData(0,0,W,H).data;
 // Detect dominant smooth bright/neutral paper canvas tone for Node G1 page-slab rejection
 const bins=new Map();
 let smoothTot=0;
 for(let y=2;y<H-2;y+=2)for(let x=2;x<W-2;x+=2){
  const q=(y*W+x)*4;
  if(abs(p[q+1-4]-p[q+1+4])+abs(p[q+1-4*W]-p[q+1+4*W])>=14)continue;
  smoothTot++;
  const k=(p[q]>>5)*64+(p[q+1]>>5)*8+(p[q+2]>>5);
  let b=bins.get(k); if(!b){b=[0,0,0,0];bins.set(k,b)}
  b[0]+=p[q];b[1]+=p[q+1];b[2]+=p[q+2];b[3]++;
 }
 let paperTone=null;
 if(bins.size){
  const top=[...bins.values()].sort((a,b)=>b[3]-a[3])[0];
  if(top[3]>(n/4)*0.08){
   const r=top[0]/top[3], g=top[1]/top[3], b=top[2]/top[3];
   const lum=0.299*r+0.587*g+0.114*b;
   if(lum>170 && abs(r-b)<38) paperTone=[r,g,b];
  }
 }
 const keep=bag.filter(a=>a.count>n*.0032&&min(a.w,a.h)>min(W,H)*.054&&evaluate(a,p,W,H,paperTone));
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
// [v11.2 Node B0] Deterministic Botanical Branch + Thin Stem + Flower Bud Extractor.
// 100% independent of MobileSAM probe randomness or book interior layout:
// - Warm chlorophyll leaf core (`r >= b + 4`) cleanly separates foliage from cold teal UI bars (`b > r`) & brown wood (`g - r <= -14`).
// - 4px erosion strips thin book edges/diagram lines; bounded 7px leaf recovery + pinhole fill gives crisp solid leaves.
// - Dark-surround compact white flower bud attachment (`안개꽃`) & oriented 9px diagonal tubular stem tracker (immune to 0° horizontal wood grain & 90° vertical book edge!).
function branches(m,c){
 const W=c.width,H=c.height,N=W*H,s=min(W,H),ids=m.mask;
 const p=c.getContext('2d').getImageData(0,0,W,H).data;
 const leafRaw=new Uint8Array(N), lum=new Uint8Array(N);
 let rawCnt=0;
 for(let i=0;i<N;i++){
  const k=4*i, r=p[k], g=p[k+1], b=p[k+2];
  lum[i]=round(0.299*r+0.587*g+0.114*b);
  if(g>=r-2 && g>=b+12 && r>=b+4 && g>=60 && g<=188 && r<=184){ leafRaw[i]=1; rawCnt++; }
 }
 // Skip dark-emerald / all-green background slides (`rawCnt > 14%`) or slides without foliage (`< 0.1%`)
 if(rawCnt>N*0.14 || rawCnt<N*0.001) return;

 const w2=W>>1, h2=H>>1, n2=w2*h2;
 let cur=new Uint8Array(n2);
 for(let y=0;y<h2;y++) for(let x=0;x<w2;x++) cur[y*w2+x]=leafRaw[(y*2)*W+(x*2)];
 // 2x erosion at half-res (= 4px full-res) eliminates thin book edges, diagram spokes, & card borders
 for(let it=0;it<2;it++){
  const nxt=new Uint8Array(n2);
  for(let y=1;y<h2-1;y++){
   const row=y*w2;
   for(let x=1;x<w2-1;x++){
    const i=row+x;
    if(cur[i]&&cur[i-1]&&cur[i+1]&&cur[i-w2]&&cur[i+w2]) nxt[i]=1;
   }
  }
  cur=nxt;
 }
 const seeds2=new Uint8Array(n2), boxes=[];
 PixelOps.components(cur,w2,h2,18,n2,(a,list)=>{
  const bw=a.r-a.x, bh=a.b-a.y, fill=a.count/(bw*bh);
  // Reject axis-aligned solid UI rectangles (chart bars, headers)
  if(fill>0.72 && min(bw,bh)>=10){
   let tc=0,bc=0,lc=0,rc=0;
   for(let x=a.x;x<a.r;x++){
    if(cur[a.y*w2+x]||cur[min(h2-1,a.y+1)*w2+x]) tc++;
    if(cur[(a.b-1)*w2+x]||cur[max(0,a.b-2)*w2+x]) bc++;
   }
   for(let y=a.y;y<a.b;y++){
    if(cur[y*w2+a.x]||cur[y*w2+min(w2-1,a.x+1)]) lc++;
    if(cur[y*w2+a.r-1]||cur[y*w2+max(0,a.r-2)]) rc++;
   }
   if((tc>bw*0.70 && bc>bw*0.70) || (lc>bh*0.70 && rc>bh*0.70)) return;
  }
  for(let k=0;k<a.count;k++) seeds2[list[k]]=1;
  boxes.push({x0:a.x*2, y0:a.y*2, x1:min(W-1,a.r*2), y1:min(H-1,a.b*2), count:a.count*4});
 });
 if(!boxes.length) return;

 // Cluster nearby organic leaves within `16%` of min(W,H) (~120px)
 const par=boxes.map((_,i)=>i);
 const find=i=>{while(par[i]!==i){par[i]=par[par[i]];i=par[i]}return i};
 const bridge=round(s*0.16), b2=bridge*bridge;
 for(let i=0;i<boxes.length;i++) for(let j=i+1;j<boxes.length;j++){
  const A=boxes[i], B=boxes[j];
  const dx=max(0,max(A.x0,B.x0)-min(A.x1,B.x1));
  const dy=max(0,max(A.y0,B.y0)-min(A.y1,B.y1));
  if(dx*dx+dy*dy<=b2) par[find(i)]=find(j);
 }
 const clusters=new Map();
 for(let i=0;i<boxes.length;i++){
  const rt=find(i), A=boxes[i];
  let cl=clusters.get(rt);
  if(!cl){ cl={x0:A.x0,y0:A.y0,x1:A.x1,y1:A.y1,count:0,idxs:[]}; clusters.set(rt,cl); }
  cl.x0=min(cl.x0,A.x0); cl.y0=min(cl.y0,A.y0);
  cl.x1=max(cl.x1,A.x1); cl.y1=max(cl.y1,A.y1);
  cl.count+=A.count; cl.idxs.push(i);
 }

 const dil1=(src,rw,rh)=>{
  const dst=new Uint8Array(src);
  for(let y=0;y<rh;y++){
   const row=y*rw;
   for(let x=0;x<rw;x++) if(src[row+x]){
    if(x>0)dst[row+x-1]=1; if(x+1<rw)dst[row+x+1]=1;
    if(y>0)dst[row-rw+x]=1; if(y+1<rh)dst[row+rw+x]=1;
   }
  }
  return dst;
 };
 const dilR=(src,rw,rh,rad)=>{
  const tmp=new Uint8Array(rw*rh), dst=new Uint8Array(rw*rh);
  for(let y=0;y<rh;y++){
   let sum=0; const row=y*rw;
   for(let x=-rad;x<rw;x++){
    if(x+rad<rw) sum+=src[row+x+rad];
    if(x>rad) sum-=src[row+x-rad-1];
    if(x>=0) tmp[row+x]=sum>0?1:0;
   }
  }
  for(let x=0;x<rw;x++){
   let sum=0;
   for(let y=-rad;y<rh;y++){
    if(y+rad<rh) sum+=tmp[(y+rad)*rw+x];
    if(y>rad) sum-=tmp[(y-rad-1)*rw+x];
    if(y>=0) dst[y*rw+x]=sum>0?1:0;
   }
  }
  return dst;
 };

 const angles=[42,58,72,108,122,138].map(deg=>{
  const rad=deg*Math.PI/180, ux=Math.cos(rad), uy=Math.sin(rad), px=-uy, py=ux;
  const pts=[];
  for(const t of [-4,-2,0,2,4]){
   pts.push([round(ux*t), round(uy*t), round(ux*t+px*4.5), round(uy*t+py*4.5), round(ux*t-px*4.5), round(uy*t-py*4.5)]);
  }
  return pts;
 });

 m.botanicalIds=m.botanicalIds||new Set();
 for(const cl of clusters.values()){
  if(cl.count<N*0.0025) continue;
  const cw=cl.x1-cl.x0+1, ch=cl.y1-cl.y0+1;
  if(cw*ch>N*0.30) continue;

  const pad=round(s*0.18);
  const rx0=max(0,cl.x0-pad), ry0=max(0,cl.y0-pad);
  const rx1=min(W-1,cl.x1+pad), ry1=min(H-1,cl.y1+pad);
  const rw=rx1-rx0+1, rh=ry1-ry0+1, rn=rw*rh;

  const rLum=new Uint8Array(rn), rSoft=new Uint8Array(rn), rWarm=new Uint8Array(rn), rBE=new Uint8Array(rn);
  for(let y=0;y<rh;y++){
   const gy=ry0+y, grow=gy*W, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const gx=rx0+x, gi=grow+gx, ri=rrow+x, k=4*gi;
    const r=p[k], g=p[k+1], b=p[k+2];
    rLum[ri]=lum[gi];
    if(g>=r-5 && g>=b+9 && r>=b+2 && g>=46 && g<=194 && r<=190) rSoft[ri]=1;
    if(r-b>=18 && g-b>=10 && r-g<=36 && lum[gi]>=58 && lum[gi]<185) rWarm[ri]=1;
    // Wide vertical & horizontal book-edge blocker (prevents stems/leaves leaking along stacked book edge!)
    if(g-r<4){
     for(const sp of [12,20]){
      if(gx>=sp && gx+sp<W){
       const lk=4*(grow+gx-sp), rk=4*(grow+gx+sp);
       const lp=lum[grow+gx-sp]>192, rwo=lum[grow+gx+sp]<168 && p[rk]-p[rk+1]>=11;
       const rp=lum[grow+gx+sp]>192, lwo=lum[grow+gx-sp]<168 && p[lk]-p[lk+1]>=11;
       if((lp&&rwo)||(rp&&lwo)){ rBE[ri]=1; break; }
      }
      if(gy>=sp && gy+sp<H){
       const tk=4*((gy-sp)*W+gx), bk=4*((gy+sp)*W+gx);
       const tp=lum[(gy-sp)*W+gx]>192, bwo=lum[(gy+sp)*W+gx]<168 && p[bk]-p[bk+1]>=11;
       const bp=lum[(gy+sp)*W+gx]>192, two=lum[(gy-sp)*W+gx]<168 && p[tk]-p[tk+1]>=11;
       if((tp&&bwo)||(bp&&two)){ rBE[ri]=1; break; }
      }
     }
    }
   }
  }

  // 1) Bounded 7px leaf recovery from eroded organic cores
  let leaf=new Uint8Array(rn);
  for(const ci of cl.idxs){
   const B=boxes[ci];
   for(let y=max(0,B.y0-ry0);y<=min(rh-1,B.y1-ry0);y++){
    const gy=ry0+y, sy=min(h2-1,gy>>1)*w2, rrow=y*rw;
    for(let x=max(0,B.x0-rx0);x<=min(rw-1,B.x1-rx0);x++){
     const gx=rx0+x;
     if(seeds2[sy+min(w2-1,gx>>1)]) leaf[rrow+x]=1;
    }
   }
  }
  for(let it=0;it<7;it++){
   const d=dil1(leaf,rw,rh);
   for(let i=0;i<rn;i++) if(d[i]&&rSoft[i]) leaf[i]=1;
  }
  // Attach nearby green buds/sepals within 34px (excluding book edge)
  const near34=dilR(leaf,rw,rh,34);
  for(let y=0;y<rh;y++){
   const gy=ry0+y, grow=gy*W, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const ri=rrow+x;
    if(!near34[ri]||rBE[ri]||leaf[ri]) continue;
    const k=4*(grow+rx0+x), r=p[k], g=p[k+1], b=p[k+2];
    if(g>=r-2 && g>=b+13 && r>=b+4 && g>=52 && g<=184) leaf[ri]=1;
   }
  }
  for(let it=0;it<3;it++){
   const d=dil1(leaf,rw,rh);
   for(let i=0;i<rn;i++) if(d[i]&&rSoft[i]&&!rBE[i]&&near34[i]) leaf[i]=1;
  }
  // Fill small sunlit pinholes inside leaves (`<= 600px`)
  const lInv=Uint8Array.from(leaf,v=>v?0:1);
  PixelOps.components(lInv,rw,rh,1,600,(a,list)=>{
   if(a.x<1||a.y<1||a.r>=rw||a.b>=rh) return;
   for(let k=0;k<a.count;k++) leaf[list[k]]=1;
  });

  // 2) Compact white flower buds (안개꽃) sitting on dark surroundings (wood/leaves, NEVER white book crease!)
  const near24=dilR(leaf,rw,rh,24);
  const bright=new Uint8Array(rn);
  for(let y=0;y<rh;y++){
   const gy=ry0+y, grow=gy*W, rrow=y*rw;
   for(let x=0;x<rw;x++){
    const ri=rrow+x, k=4*(grow+rx0+x);
    if(rLum[ri]>186 && p[k]>178 && p[k+1]>178 && p[k+2]>140) bright[ri]=1;
   }
  }
  let flowers=new Uint8Array(rn);
  PixelOps.components(bright,rw,rh,8,2600,(a,list)=>{
   if(a.r-a.x>95 || a.b-a.y>95) return;
   let hitNear=false;
   for(let k=0;k<a.count;k++) if(near24[list[k]]){ hitNear=true; break; }
   if(!hitNear) return;
   // Check surrounding 3px ring luminance: flowers over wood/leaves have dark surround (`meanLum < 172`), NOT bright paper!
   let rSum=0, rCnt=0;
   for(let y=max(0,a.y-3);y<min(rh,a.b+3);y++) for(let x=max(0,a.x-3);x<min(rw,a.r+3);x++){
    const ri=y*rw+x;
    if(!bright[ri]){ rSum+=rLum[ri]; rCnt++; }
   }
   if(rCnt && rSum/rCnt>=172) return;
   for(let k=0;k<a.count;k++) flowers[list[k]]=1;
  });
  let hasFl=false; for(let i=0;i<rn;i++) if(flowers[i]){hasFl=true;break}
  if(hasFl) flowers=dil1(flowers,rw,rh);

  // 3) Oriented 9px Diagonal Tubular Stem Filter (strictly steep angles 42..138° -> ZERO 0° wood grain & ZERO 90° book edge!)
  const stemCand=new Uint8Array(rn);
  const padM=9;
  for(const pts of angles){
   for(let y=padM;y<rh-padM;y++){
    const rrow=y*rw;
    for(let x=padM;x<rw-padM;x++){
     const ri=rrow+x;
     if(!rWarm[ri]||rBE[ri]||stemCand[ri]) continue;
     let cSum=0, lSum=0, rSum=0;
     for(let k=0;k<5;k++){
      const [ox,oy,lx,ly,rx,ry]=pts[k];
      cSum+=rLum[(y+oy)*rw+(x+ox)];
      lSum+=rLum[(y+ly)*rw+(x+lx)];
      rSum+=rLum[(y+ry)*rw+(x+rx)];
     }
     const cm=cSum/5, lm=lSum/5, rm=rSum/5;
     const sMin=min(lm,rm), sDiff=abs(lm-rm);
     if(sMin-cm>=12 && sMin-rLum[ri]>=13 && sDiff<24) stemCand[ri]=1;
    }
   }
  }
  // Connected BFS stem trace starting strictly from `leaf | flowers` (bridges <= 3px gaps, ignores existing non-botanical thick props)
  const comb=new Uint8Array(rn), vis=new Uint8Array(rn), q=new Int32Array(rn);
  let tail=0;
  for(let i=0;i<rn;i++) if(leaf[i]||flowers[i]){ comb[i]=1; vis[i]=1; q[tail++]=i; }
  for(let head=0;head<tail;head++){
   const i=q[head], x=i%rw, y=floor(i/rw);
   for(let dy=-3;dy<=3;dy++){
    const ny=y+dy; if(ny<0||ny>=rh) continue;
    for(let dx=-3;dx<=3;dx++){
     const nx=x+dx; if(nx<0||nx>=rw) continue;
     const j=ny*rw+nx;
     if(!vis[j] && stemCand[j]){ vis[j]=1; comb[j]=1; q[tail++]=j; }
    }
   }
  }
  // 1px smooth dilate on traced stems into warm stem edge pixels
  const stemsOnly=new Uint8Array(rn);
  for(let i=0;i<rn;i++) if(comb[i]&&!leaf[i]&&!flowers[i]) stemsOnly[i]=1;
  const stDil=dil1(stemsOnly,rw,rh);
  for(let i=0;i<rn;i++) if(stDil[i]&&rWarm[i]&&!rBE[i]) comb[i]=1;

  // 4) Replace inconsistent/partial MobileSAM leaf fragments cleanly with ONE deterministic Botanical ID!
  const ovMap=new Map(), idTot=new Map();
  let combTot=0;
  for(let y=0;y<rh;y++){
   const grow=(ry0+y)*W, rrow=y*rw;
   for(let x=0;x<rw;x++) if(comb[rrow+x]){
    combTot++;
    const oid=ids[grow+rx0+x];
    if(oid) ovMap.set(oid,(ovMap.get(oid)||0)+1);
   }
  }
  if(combTot<N*0.003) continue;
  for(let i=0;i<N;i++){ const oid=ids[i]; if(oid && ovMap.has(oid)) idTot.set(oid,(idTot.get(oid)||0)+1); }
  const replaceIds=new Set();
  for(const [oid,ov] of ovMap){
   const tot=idTot.get(oid)||1;
   // Replace any SAM object that is primarily a partial leaf/branch fragment (or glued wood/book-edge around leaves)
   if(ov>=tot*0.32) replaceIds.add(oid);
  }
  if(replaceIds.size){
   for(let i=0;i<N;i++) if(replaceIds.has(ids[i])) ids[i]=0;
  }
  const newId=++m.count;
  m.botanicalIds.add(newId);
  for(let y=0;y<rh;y++){
   const grow=(ry0+y)*W, rrow=y*rw;
   for(let x=0;x<rw;x++) if(comb[rrow+x] && !ids[grow+rx0+x]) ids[grow+rx0+x]=newId;
  }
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
  if(m.botanicalIds&&(m.botanicalIds.has(a.id)||m.botanicalIds.has(b.id)))continue;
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
 // Remove disconnected flecks without clipping thin, connected contours (preserve delicate botanical buds/stems).
 const sizes=new Map(),labels=PixelOps.components(ids,w,h,1,n,a=>sizes.set(a.id,a.count));
 for(let i=0;i<n;i++)if(ids[i]&&!(m.botanicalIds&&m.botanicalIds.has(ids[i]))&&sizes.get(labels[i])<max(5,n*.000024))ids[i]=0;
 const holes=Uint8Array.from(ids,v=>v?0:1);
 PixelOps.components(holes,w,h,1,n*.0012,(a,list)=>{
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
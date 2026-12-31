(()=>{
'use strict';
const {max,min,round,abs}=Math;
// 오른쪽 아래의 작은 심벌과 문자 획을 따로 대조한다.
const symbol=['....######....','...#########..','..###.....###.','.########..##.','.####.####..##','#####...###.##','#######..##.##','###...##.##.##','##.....#..#.##','##.....##.#.##'];
const word=['###....##','####...##','####...##','#####..##','##.##..##','##..##.##','##..#####','##...####','##....###','##....###'];
function find(c,known=false){
 const w=c.width,h=c.height;
 if(w<460||h<230)return null;
 const sx=round(w*.84),sy=round(h*.89),W=w-sx,H=h-sy;
 const d=c.getContext('2d').getImageData(sx,sy,W,H).data,L=new Float32Array(W*H);
 for(let i=0;i<L.length;i++)L[i]=d[i*4]*.3+d[i*4+1]*.6+d[i*4+2]*.1;
 function contrast(x,y,k,pattern){
  let a=0,b=0,n=0,m=0;
  for(let j=0;j<10;j++)for(let t=0;t<pattern[j].length;t++){
   const v=L[(y+Math.floor((j+.5)*k))*W+x+Math.floor((t+.5)*k)];
   if(pattern[j][t]==='#'){a+=v;n++}else{b+=v;m++}
  }
  return a/n-b/m
 }
 let best=null,score=0;
 const f=w/1376;
 for(let scale of [1,.96,1.04,.9,1.1,.8,1.2,1.3]){
  const k=f*scale;
  for(let x=max(0,W-round(118*k));x<=W-Math.ceil(96*k);x++)
   for(let y=max(0,H-round(35*k));y<=H-Math.ceil(11*k);y++){
    const a=contrast(x,y,k,symbol);
    if(abs(a)<42)continue;
    const b=contrast(x+round(19*k),y,k,word);
    if(!known&&(a*b<=0||abs(b)<32))continue;
    const s=abs(a)+(known?0:abs(b));
    if(s>score){score=s;best={x:sx+x,y:sy+y,k,score}}
   }
 }
 return best
}
function restore(c,match){
 // [v10.0 Node S0] Try Mirror-Symmetry Sub-Pixel Corner Cloning first (Art-Deco scrollwork 100% sharp!)
 if(window.PlaqueGraph){
  const sym=window.PlaqueGraph.tryMirrorCornerClone(c,match);
  if(sym)return sym;
 }
 const {x,y,k}=match,w=c.width,h=c.height;
 // Only span the measured mark. Avoid cloning decorative rules above it.
 const end=y+round(10*k),leftEdge=max(0,x-round(2*k)),span=min(w-leftEdge,round(100*k));
 if(end<h-2&&y>0&&end>y&&x+round(95*k)<=w){
  const out=Engine.make(w,h),ctx=out.getContext('2d');
  ctx.drawImage(c,0,0);
  const patch=ctx.getImageData(leftEdge,y-1,span,min(h-y+1,2*(end-y)+1));
  const pix=patch.data,stride=span*4,rows=end-y;
  for(let i=0;i<stride;i++){
   if(i%4===3)continue;
   for(let j=1;j<=rows;j++){
    const t=j/(rows+1),b=rows+1+(rows-j)%(patch.height-rows-1);
    const grain=b+1<patch.height?(pix[b*stride+i]-pix[(b+1)*stride+i])*.42:0;
    pix[j*stride+i]=pix[i]*(1-t)+pix[(rows+1)*stride+i]*t+min(6,max(-6,grain))
   }
  }
  ctx.putImageData(patch,leftEdge,y-1,0,1,span,rows);
  return out
 }
 const pad=max(3,round(k*4)),left=max(0,x-pad),right=min(w,x+round(96*k)+pad),top=y-pad,bottom=min(h,y+round(10*k)+pad);
 const W=right-left,H=bottom-top,up=min(top,3*H);
 const data=c.getContext('2d').getImageData(left,top-up,W,h-top+up),p=data.data;
 // 인접한 원본 무늬 중 위·아래 이음부의 픽셀 차이가 가장 작은 행을 선택한다.
 let shift=H+2,cost=Infinity;
 for(let dy=H+2;dy<up-2;dy++){
  let e=0;
  for(let row of [up-2,up-1,up+H,up+H+1]){
   if(row>=data.height)continue;
   for(let a=row*W*4;a<(row+1)*W*4;a+=4)e+=abs(p[a+1]-p[a+1-dy*W*4])
  }
  // 주변 장식의 선이나 홈을 새 영역으로 복제하지 않는다.
  for(let i=0;i<W;i++){
   const ref=p[4*((up-2)*W+i)+1];
   for(let j=0;j<H;j++){
    const dist=abs(p[4*((up+j-dy)*W+i)+1]-ref);
    e+=max(0,dist-16)**2*.13
   }
  }
  if(e<cost){cost=e;shift=dy}
 }
 const dest=Engine.make(w,h),g=dest.getContext('2d');
 g.drawImage(c,0,0);
 for(let i=0;i<W;i++)for(let ch=0;ch<3;ch++){
  function avg(row){
   let sum=0,n=0;
   for(let xx=max(i-3,0);xx<=min(i+3,W-1);xx++)for(let yy=row;yy<min(data.height,row+3);yy++){
    sum+=p[4*(yy*W+xx)+ch];n++
   }
   return sum/n
  }
  const start=avg(up-3)-avg(up-shift-3),end=up+H<data.height?avg(up+H)-avg(up+H-shift):start;
  for(let j=0;j<H;j++){
   const pos=4*((up+j)*W+i)+ch,t=(j+.5)/H;
   const mix=min(1,min(i+1,W-i,j+1,H-j)/max(1,pad-1));
   let estimate=p[pos-shift*W*4]+start*(1-t)+end*t;
   const local=avg(up-3)*(1-t)+(up+H<data.height?avg(up+H):avg(up-3))*t;
   if(abs(estimate-local)>11){
    for(let offset=H+2;offset<up;offset++){
     const alt=p[pos-offset*W*4];
     if(abs(alt-local)<8){estimate=alt;break}
    }
   }
   p[pos]=p[pos]*(1-mix)+mix*(local+min(13,max(-13,estimate-local)))
  }
 }
 g.putImageData(data,left,top-up,0,up,W,H);return dest
}
function clean(s){
 const text=l=>l.x>s.w*.8&&l.y>s.h*.88&&/^notebooklm$/i.test((l.text||'').replace(/\s/g,''));
 const known=s.layers.some(text);
 let found=false;
 const next=s.layers.filter(l=>!text(l)).map(l=>{
  if(!l.canvas||l.w<s.w*.85||l.h<s.h*.85||l.type==='text')return l;
  const hit=find(l.canvas,known);
  if(!hit)return l;
  found=true;
  return {...l,canvas:restore(l.canvas,hit)}
 });
 if(found||known){s.layers=next;s.trace.push(found?'하단 로고·문구 제거':'하단 문구 제거');if(!found)s.warnings.push('하단 로고 확인 필요')}
}
window.JiniCorner={clean,find,restore}
})();
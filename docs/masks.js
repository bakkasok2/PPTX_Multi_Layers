// 글자가 제거된 장면만 분석한다. 격자·판독 보류 영역은 전경 후보에서 제외한다.
(()=>{
 'use strict';
 const {min,max,ceil,floor,abs}=Math;
 // 배경색과 분명히 구분되는 물체를 같은 색 계열의 연결 성분으로 묶는다.
 function photo(c,src,protect){
  const w=c.width,h=c.height,n=w*h;
  const mask=window.CardRegions?.detect(c)||new Uint32Array(n),blocked=new Set();
  let id=0;
  for(let i=0;i<n;i++){if(protect[i])blocked.add(mask[i]);id=max(id,mask[i])}
  for(let i=0;i<n;i++)if(blocked.has(mask[i]))mask[i]=0;
  const color=new Uint8Array(n);
  for(let i=0;i<n;i++){
   const p=4*i,r=src[p],g=src[p+1],b=src[p+2];
   color[i]=r-max(g,b)>15?1:g-max(r,b)>15?2:b-max(r,g)>15?3:0
  }
  PixelOps.components(color,w,h,n*.0025,n*.28,(a,q)=>{
   const W=a.r-a.x,H=a.b-a.y;
   if(a.x<3||a.y<3||a.r>w-3||a.b>h-3||a.count<W*H*.42||min(W,H)<.038*min(w,h))return;
   let strong=0,edges=0,solid=0;
   for(let k=0;k<a.count;k++){
    const i=q[k],p=4*i;
    if(protect[i]||mask[i])return;
    if(max(src[p],src[p+1],src[p+2])-min(src[p],src[p+1],src[p+2])>55)solid++;
    for(const j of [i-1,i+1,i-w,i+w])if(color[j]!==a.c){
     edges++;if(max(abs(src[p]-src[j*4]),abs(src[p+1]-src[j*4+1]),abs(src[p+2]-src[j*4+2]))>12)strong++
    }
   }
   if(strong<edges*.28||edges>10*(W+H)||solid<a.count*.25||id>=64)return;
   id++;for(let k=0;k<a.count;k++)mask[q[k]]=id
  });
  // 한 픽셀 폭의 가장자리만 포함한다. 표 영역은 침범하지 않는다.
  const rim=mask.slice();
  for(let i=w;i<n-w;i++)if(!mask[i]&&!protect[i]&&i%w&&i%w!==w-1){
    for(const j of [i-1,i+1,i-w,i+w])if(mask[j]){
     const k=2*i-j;
     const diff=t=>max(...[0,1,2].map(ch=>abs(src[4*t+ch]-src[4*i+ch])));
     if(diff(j)<diff(k)*1.6+8){rim[i]=mask[j];break}
    }
  }
  return rim
 }
 function plan(c,cells=[]){
  const w=c.width,h=c.height,n=w*h,mask=new Uint32Array(n);
  const src=c.getContext('2d').getImageData(0,0,w,h).data;
  const plane=PixelOps.surface(src,w,h);
  const protectedArea=new Uint8Array(n);
  const pad=max(4,ceil(min(w,h)/150));
  for(const b of cells){
   const x=max(0,floor(b.x-pad)),r=min(w,ceil(b.x+b.w+pad));
   if(r>x)for(let y=max(0,floor(b.y-pad));y<min(h,b.y+b.h+pad);y++)
    protectedArea.fill(1,y*w+x,y*w+r);
  }
  // 단색·선형 그라데이션은 원본 해상도 연결 요소, 사진은 색 거리 기반 영역 그래프.
  const raw=plane?PixelOps.simpleObjects(src,plane,w,h,50):photo(c,src,protectedArea);
  const groups=[];
  for(let i=0;i<n;i++){
   const k=raw[i];if(!k)continue;
   const x=i%w,y=floor(i/w);
   const g=groups[k]||(groups[k]={k,x,y,r:x,b:y,count:0,blocked:0,edge:0,strong:0});
   g.count++;g.x=min(x,g.x);g.y=min(y,g.y);g.r=max(x,g.r);g.b=max(y,g.b);
   if(protectedArea[i])g.blocked++;
   if(plane){
    if(raw[i-1]!==k)g.edge++;
    if(raw[i+1]!==k)g.edge++;
    if(raw[i-w]!==k)g.edge++;
    if(raw[i+w]!==k)g.edge++;
   }else{
    for(const j of [i-1,i+1,i-w,i+w]){
     if(raw[j]===k)continue;
     g.edge++;
     if(max(abs(src[i*4]-src[j*4]),abs(src[i*4+1]-src[j*4+1]),abs(src[i*4+2]-src[j*4+2]))>15)g.strong++;
    }
   }
  }
  const accepted=[];
  for(const g of groups.filter(Boolean).sort((a,b)=>b.count-a.count)){
   const W=g.r-g.x+1,H=g.b-g.y+1,area=W*H,fill=g.count/area;
   if(g.blocked||W<8||H<8||g.count>n*.60||area>n*.79)continue;
   if(plane){
    if(g.count<max(64,n*.0006)||fill<.13||min(W,H)<min(w,h)*.018)continue;
    // 여러 자소가 이어진 작은 글줄이나 분할된 배경 면은 개체로 만들지 않는다.
    if(g.count>n*.48||(H<h*.1&&g.edge>4.5*(W+H)&&g.count<g.edge*4))continue;
    if(H<h*.065&&fill<.78&&groups.filter(q=>q!==g&&abs(q.b-g.b)<H*.36&&
      abs(q.y-g.y)<H*.36&&q.count>g.count*.25&&q.count<g.count*4).length>=3)continue;
   }else{
    // 경계가 흐릿한 그림자, 질감 파편, 사진 배경을 가로지르는 영역은 보류한다.
    if(g.x<=1||g.y<=1||g.r>=w-2||g.b>=h-2||g.count<n*.003||g.count>n*.27)continue;
    if(fill<.4||g.edge>10*(W+H))continue;
   }
   if(accepted.length<64)accepted.push(g);
  }
  const map=[];
  let id=0;
  for(const g of accepted){
   const parent=accepted.find(p=>p.count>g.count&&p.x<=g.x&&p.y<=g.y&&p.r>=g.r&&p.b>=g.b);
   map[g.k]=parent?map[parent.k]:++id;
  }
  for(let i=0;i<n;i++)mask[i]=map[raw[i]]||0;
  if(!plane&&id){
   // 안내판 안의 광택·색상 변화는 구멍이 아니다. 외부에서 닿지 않는 작은 섬만 귀속한다.
   const holes=new Uint8Array(n);
   for(let i=0;i<n;i++)holes[i]=!mask[i];
   PixelOps.components(holes,w,h,1,n*.06,(a,stack)=>{
    if(!a.x||!a.y||a.r>=w||a.b>=h)return;
    let owner=0;
    for(let k=0;k<a.count;k++){
     const i=stack[k];if(protectedArea[i])return;
     for(const j of [i-1,i+1,i-w,i+w])if(mask[j]){
      if(owner&&mask[j]!==owner)return;owner=mask[j];
     }
    }
    for(let k=0;k<a.count;k++)mask[stack[k]]=owner;
   });
  }
  return {mask,plane,photo:!plane};
 }
 window.JiniMasks=Object.freeze({plan});
})();

/* 복원과 분리를 한 쌍으로 검증한 뒤에만 결과를 전달한다. */
(() => {
  'use strict';
  const {min,max,abs,ceil,floor}=Math;
  function split(c,{mask,plane,photo,refined,fgProb},cells=[]){
    const w=c.width,h=c.height,n=w*h;
    if(!n||mask?.length!==n||(plane&&plane.length!==4*n))
      throw Error('개체 마스크와 슬라이드 크기가 다릅니다.');
    // 후보를 수정하지 않는다. 표와 외곽선은 항상 배경에 남긴다.
    const ids=new Uint32Array(mask);
    for(const b of cells){
      const x=max(0,floor(b.x)-3),y=max(0,floor(b.y)-3);
      const r=min(w,ceil(b.x+b.w)+3),d=min(h,ceil(b.y+b.h)+3);
      if(x<r)for(let j=y;j<d;j++)ids.fill(0,j*w+x,j*w+r);
    }
    const bounds=new Map();
    let count=0;
    for(let i=0;i<n;i++)if(ids[i]){
      const id=ids[i],x=i%w,y=floor(i/w);
      let b=bounds.get(id);
      if(!b){
        if(bounds.size>=192)throw Error('개체 경계가 너무 많이 나뉘어 자동 분리를 보류했습니다.');
        b={id:bounds.size+1,x,y,r:x,d:y};bounds.set(id,b);
      }
      ids[i]=b.id;count++;
      b.x=min(x,b.x);b.y=min(y,b.y);b.r=max(x,b.r);b.d=max(y,b.d);
    }
    if(!count)return {background:c,objects:[],error:0};
    let area=0;
    for(const b of bounds.values())area+=(1+b.r-b.x)*(1+b.d-b.y);
    if(area>max(4*n,1500000)||count>n*(plane ? 0.94 : 0.7))
      throw Error('배경을 추정할 수 있는 범위가 부족해 원본을 유지했습니다.');
    const src=c.getContext('2d').getImageData(0,0,w,h).data;
    // 사진은 경계의 반투명 픽셀이 안쪽으로 번지지 않도록 표본만 넓혀 잡는다.
    // 복원 색은 개체 안쪽에만 쓰므로 바깥의 무늬와 표가 변경되지 않는다.
    const bg=src.slice(),ops=window.PixelOps;
    let replacement=plane;
    if(!replacement){
      const hole=Uint8Array.from(ids,id=>id?1:0);
      // 인접한 그림자와 테두리 대신 더 먼 배경 표본을 사용한다. 두 방향 누적합으로 팽창 비용을 제한한다.
      const radius=max(3,min(32,Math.round(min(w,h)*.018))),span=new Uint8Array(n);
      for(let y=0;y<h;y++){
        let total=0;
        for(let x=-radius;x<w;x++){
          if(x+radius<w)total+=hole[y*w+x+radius];
          if(x>radius)total-=hole[y*w+x-radius-1];
          if(x>=0)span[y*w+x]=total>0;
        }
      }
      let valid=0;
      for(let x=0;x<w;x++){
        let total=0;
        for(let y=-radius;y<h;y++){
          if(y+radius<h)total+=span[(y+radius)*w+x];
          if(y>radius)total-=span[(y-radius-1)*w+x];
          if(y>=0){hole[y*w+x]=total>0;if(!total)valid++}
        }
      }
      // [v11.2 Node H0-Safe] Container-Aware Neural Background-Clean Healing:
      // Detect when RMBG-1.4 classifies a giant flat container/book-page as foreground (`isContainerFg`):
      // if so, NEVER exclude `fgProb >= 95` (otherwise holes on white paper would heal from brown wood!).
      // Only exclude bright neural foreground rims when `fgProb` truly isolates foreground objects (e.g. dark emerald slides).
      let healMask=valid>n*.1?hole:Uint8Array.from(ids,Boolean);
      if(fgProb&&fgProb.length===n){
        let hiCnt=0, loCnt=0, flatHi=0;
        let hiR=0, hiG=0, hiB=0, loR=0, loG=0, loB=0;
        for(let y=1;y<h-1;y+=2){
          const row=y*w;
          for(let x=1;x<w-1;x+=2){
            const i=row+x, k=4*i;
            if(fgProb[i]>=95){
              hiCnt++; hiR+=src[k]; hiG+=src[k+1]; hiB+=src[k+2];
              const g=abs(src[k+1-4]-src[k+1+4])+abs(src[k+1-4*w]-src[k+1+4*w]);
              if(g<14)flatHi++;
            }else{
              loCnt++; loR+=src[k]; loG+=src[k+1]; loB+=src[k+2];
            }
          }
        }
        const samp=max(1,hiCnt+loCnt);
        const hiFrac=hiCnt/samp, flatFrac=flatHi/samp;
        let cDist=0;
        if(hiCnt&&loCnt){
          cDist=(abs(hiR/hiCnt-loR/loCnt)+abs(hiG/hiCnt-loG/loCnt)+abs(hiB/hiCnt-loB/loCnt))/3;
        }
        const isContainerFg=(hiFrac>0.45 && flatFrac>0.25 && cDist>42);
        if(!isContainerFg){
          const nh=new Uint8Array(n);
          let cleanBg=0;
          for(let i=0;i<n;i++){
            if(healMask[i]||fgProb[i]>=95)nh[i]=1;
            else cleanBg++;
          }
          if(cleanBg>n*.12)healMask=nh;
        }
      }
      replacement=ops.heal(src,healMask,w,h);
    }
    for(let i=0;i<n;i++)if(ids[i]){
      const k=4*i;
      if(src[k+3]!==255)throw Error('투명한 원본 영역은 수동으로 분리해 주세요.');
      bg[k]=replacement[k];bg[k+1]=replacement[k+1];bg[k+2]=replacement[k+2];
    }
    // 사진 속 그림자·안티앨리어싱을 별도의 부드러운 경계로 복원한다.
    let halo;
    if(!plane&&photo){
      const radius=refined?max(3,min(6,Math.round(min(w,h)*.005))):min(14,max(4,Math.round(min(w,h)*.012))),queue=new Int32Array(n);
      halo=new Uint8Array(n);
      const dist=new Uint8Array(n);
      for(const b of cells){
        const l=max(0,floor(b.x)-4),r=min(w,ceil(b.x+b.w)+4);
        for(let y=max(0,floor(b.y)-4);y<min(h,ceil(b.y+b.h)+4);y++)dist.fill(255,y*w+l,y*w+r)
      }
      let head=0,tail=0;
      for(let i=0;i<n;i++)if(ids[i]&&(!ids[i-1]||!ids[i+1]||!ids[i-w]||!ids[i+w]))queue[tail++]=i;
      while(head<tail){
        const i=queue[head++],d=dist[i]+1;
        if(d>=radius)continue;
        for(const j of [i-1,i+1,i-w,i+w]){
          if(j<0||j>=n||ids[j]||dist[j]||abs(i%w-j%w)>1)continue;
          ids[j]=ids[i];dist[j]=d;queue[tail++]=j;if(refined)continue;
          const t=max(0,(d/radius-.26)/.74),k=4*j;
          const darker=(replacement[k]+replacement[k+1]+replacement[k+2]-src[k]-src[k+1]-src[k+2])/3;
          const weight=(1-t*t*(3-2*t))*(d<2?1:max(0,min(1,(darker+3)/16)));
          let diff=0;
          for(let a=k;a<k+3;a++){
            bg[a]=src[a]+weight*(replacement[a]-src[a]);
            diff=max(diff,abs(src[a]-bg[a]))
          }
          halo[j]=max(1,Math.round(255*weight*min(1,diff/85)));
        }
      }
    }
    if(refined)ObjectDetail.edge(src,bg,ids,halo,mask,w,h,cells,replacement,fgProb);
    const objects=ops.separate(src,bg,ids,w,h,'object',true,halo);
    const background=ops.canvas(w,h,bg);
    // 실제 브라우저의 알파 합성 및 양자화까지 포함해 원본과 비교한다.
    const check=ops.canvas(w,h,bg),ctx=check.getContext('2d');
    for(const l of objects)ctx.drawImage(l.canvas,l.x,l.y);
    const rgba=ctx.getImageData(0,0,w,h).data;
    let sum=0,peak=0;
    for(let i=0;i<n;i++){
      const k=i*4;
      for(let j=k;j<k+3;j++){
        const d=abs(src[j]-rgba[j]);
        sum+=d;peak=max(peak,d);
      }
    }
    const error=sum/(3*n);
    if(peak>4||sum>count*3)throw Error('분리 후 원본과 색 차이가 커서 개체 분리를 보류했습니다.');
    return {background,objects,error};
  }
  window.JiniRestore=Object.freeze({split});
})();
/* 원본 캔버스를 보존하는 영역 분리. 모든 연산은 선택한 영역 근처에서만 수행한다. */
(() => {
  'use strict';
  const clamp = (n,lo,hi) => Math.max(lo,Math.min(hi,n));
  const byte = n => clamp(Math.round(n),0,255);
  const create = (w,h) => {
    const c = document.createElement('canvas');
    c.width=w; c.height=h; return c;
  };
  const median = a => a.sort((a,b)=>a-b)[a.length>>1] || 0;
  const luma = (a,p) => (a[p]*54+a[p+1]*183+a[p+2]*19)/256;
  const diff = (a,i,j) => Math.max(Math.abs(a[i]-a[j]),Math.abs(a[i+1]-a[j+1]),Math.abs(a[i+2]-a[j+2]));

  // 가장자리에서 밝기 변화가 완만한 단색/그라데이션을 추정한다.
  function plane(a,edge,w) {
    let ids=edge, fit, residual=255;
    if (ids.length<6) return null;
    for(let round=0;round<3;round++){
      const m=ids.length;
      let cx=0,cy=0,xx=0,xy=0,yy=0;
      for(const i of ids){cx+=i%w;cy+=(i/w)|0;}
      cx/=m; cy/=m;
      for(const i of ids){const x=i%w-cx,y=((i/w)|0)-cy; xx+=x*x;xy+=x*y;yy+=y*y;}
      const det=xx*yy-xy*xy;
      if(det<1) return null;
      fit=[0,1,2].map(k=>{
        let sx=0,sy=0,sum=0;
        for(const i of ids){const v=a[4*i+k];sum+=v;sx+=(i%w-cx)*v;sy+=(((i/w)|0)-cy)*v;}
        const dx=(sx*yy-sy*xy)/det,dy=(sy*xx-sx*xy)/det;
        return [sum/m-cx*dx-cy*dy,dx,dy];
      });
      const errors=ids.map(i=>{
        let d=0;
        for(let k=0;k<3;k++){const q=fit[k]; d=Math.max(d,Math.abs(a[i*4+k]-q[0]-q[1]*(i%w)-q[2]*((i/w)|0)));}
        return d;
      });
      residual=median(errors.slice());
      ids=ids.filter((_,n)=>errors[n]<Math.max(3,residual*2.8));
      if(ids.length<6||ids.length<edge.length*.67) return null;
    }
    if(residual>5) return null;
    return {noise:residual, at:(i,k)=>{const q=fit[k];return byte(q[0]+q[1]*(i%w)+q[2]*((i/w)|0));}};
  }

  // 흐린 배경과 사진의 경우 빈 영역을 축소해 채우고 단계별로 경계를 완화한다.
  function complete(a,empty,w,h) {
    const nw=(w+1)>>1,nh=(h+1)>>1;
    if(nw*nh===1){
      for(let k=0;k<3;k++){
        let n=0,sum=0;
        for(let i=0;i<w*h;i++) if(!empty[i]){n++;sum+=a[i*4+k];}
        for(let i=0;i<w*h;i++) if(empty[i])a[i*4+k]=n?sum/n:255;
      }
      return;
    }
    const next=new Uint8ClampedArray(nw*nh*4), holes=new Uint8Array(nw*nh);
    for(let y=0;y<nh;y++)for(let x=0;x<nw;x++){
      const t=x+y*nw;
      let r=0,g=0,b=0,n=0;
      for(let j=2*y;j<Math.min(2*y+2,h);j++)for(let u=2*x;u<Math.min(2*x+2,w);u++){
        const i=j*w+u;
        if(empty[i])continue;
        n++;r+=a[4*i];g+=a[4*i+1];b+=a[4*i+2];
      }
      if(n){next[4*t]=r/n;next[4*t+1]=g/n;next[4*t+2]=b/n;}else holes[t]=1;
    }
    if(holes.includes(1)) complete(next,holes,nw,nh);
    for(let i=0;i<empty.length;i++)if(empty[i]){
      const t=4*(((i%w)>>1)+((i/w)>>1)*nw);
      for(let k=0;k<3;k++)a[4*i+k]=next[t+k];
    }
    for(let pass=0;pass<(w*h<100000?8:3);pass++){
      for(let i=0;i<empty.length;i++)if(empty[i]){
        const t=i*4,left=i%w?t-4:t,right=i%w<w-1?t+4:t;
        const top=i>=w?t-4*w:t,bottom=i<empty.length-w?t+4*w:t;
        for(let k=0;k<3;k++)a[t+k]=(a[left+k]+a[right+k]+a[top+k]+a[bottom+k])*.25;
      }
    }
  }

  // 분리형 슬라이딩 최댓값/최솟값. 글자 획을 지운 밝기판을 추정한다.
  function morph(src,w,h,r,sign) {
    const q=new Int32Array(Math.max(w,h));
    let out;
    for(let pass=0;pass<2;pass++){
      out=new Uint8Array(src.length);
      const len=pass?h:w, count=pass?w:h,stride=pass?w:1;
      for(let row=0;row<count;row++){
        const s=pass?row:row*w;
        let left=0,right=0,u=0;
        for(let x=0;x<len;x++){
          for(;u<Math.min(x+r+1,len);u++){
            const v=src[s+u*stride]*sign;
            while(right>left && src[s+q[right-1]*stride]*sign<=v)right--;
            q[right++]=u;
          }
          if(q[left]<x-r)left++;
          out[s+x*stride]=src[s+q[left]*stride];
        }
      }
      src=out;
    }
    return out;
  }
  function lettering(a,mask,w,h,base){
    const gray=new Uint8Array(mask.length);
    for(let i=0;i<mask.length;i++)gray[i]=luma(a,4*i);
    const r=clamp(Math.round(Math.min(w,h)*.058),3,9);
    const hi=morph(morph(gray,w,h,r,1),w,h,r,-1);
    const lo=morph(morph(gray,w,h,r,-1),w,h,r,1);
    const score=new Uint8Array(mask.length), originalMask=mask.slice();
    // 글자 사이의 좁은 공간보다 선명한 획의 극성이 우선하도록 국소 대비의 왜도를 쓴다.
    let dark=0,light=0;
    const sums=new Uint32Array((w+1)*(h+1));
    for(let y=0;y<h;y++){
      let run=0;
      for(let x=0;x<w;x++){
        run+=gray[y*w+x];
        sums[(y+1)*(w+1)+x+1]=run+sums[y*(w+1)+x+1];
      }
    }
    for(let i=0;i<mask.length;i++)if(mask[i]){
      const v=gray[i],x=i%w,y=(i/w)|0;
      const x1=Math.max(0,x-r),x2=Math.min(w,x+r+1),y1=Math.max(0,y-r),y2=Math.min(h,y+r+1);
      const mu=(sums[y2*(w+1)+x2]-sums[y2*(w+1)+x1]-sums[y1*(w+1)+x2]+sums[y1*(w+1)+x1])/((x2-x1)*(y2-y1));
      if(mu>v) dark+=(mu-v)**3;else light+=(v-mu)**3;
    }
    const polarity=dark>light?1:-1;
    const hist=new Uint32Array(256);
    let peak=0, count=0;
    for(let i=0;i<mask.length;i++)if(mask[i]){
      const d=polarity===1?hi[i]-gray[i]:gray[i]-lo[i];
      let v=d;
      if(base){
        const delta=Math.max(...[0,1,2].map(k=>Math.abs(a[4*i+k]-base.at(i,k))));
        v=Math.max(v,delta);
      }
      hist[v]++;score[i]=v;count++;
    }
    let target=Math.max(2,count*.02);
    for(let i=255;i>=0;i--){target-=hist[i];if(target<=0){peak=i;break;}}
    if(peak<6)throw Error('글자 대비가 약합니다. 글자에 더 가깝게 영역을 지정해 주세요.');
    const low=base?Math.max(2,base.noise*3):clamp(peak*.085,4,17);
    const high=Math.max(low+2,peak*.32);
    for(let i=0;i<mask.length;i++)if(mask[i]){
      if(score[i]<=low){mask[i]=0;continue;}
      if(score[i]<high){
        let near=false;
        for(let yy=-1;yy<=1;yy++)for(let xx=-1;xx<=1;xx++)if(score[i+yy*w+xx]>=high)near=true;
        if(!near){mask[i]=0;continue;}
      }
      mask[i]=Math.min(mask[i],byte(255*score[i]/peak));
    }
    // 글자의 그림자와 가장자리까지 지운 뒤 복원한 배경에 맞춰 실제 투명도를 구한다.
    if(!base){
      const support=mask.slice();
      for(let i=0;i<mask.length;i++)if(support[i]>=96){
        const x=i%w, y=(i/w)|0;
        for(let yy=Math.max(0,y-3);yy<=Math.min(h-1,y+3);yy++)
          for(let xx=Math.max(0,x-3);xx<=Math.min(w-1,x+3);xx++){
            const j=yy*w+xx;
            if(originalMask[j]&&!mask[j])mask[j]=1;
          }
      }
    }
    return {polarity,peak};
  }

  // 사진의 경우 다각형을 따라 실제 영상 경계를 찾는다. 연속된 점의 이동량을
  // 함께 최적화해 작은 질감에 끌려가거나 개체 한가운데까지 파고드는 것을 막는다.
  function snap(a,mask,w,h,p){
    let cx=0,cy=0,n=0;
    for(let i=0;i<mask.length;i++)if(mask[i]){cx+=i%w;cy+=(i/w)|0;n++;}
    cx/=n;cy/=n;
    const limit=clamp(Math.min(w,h)*.235,3,60), step=1.5, count=Math.ceil(limit)+1;
    const nodes=[];
    for(let z=0;z<p.length;z++){
      const s=p[z],e=p[(z+1)%p.length];
      const len=Math.hypot(e.x-s.x,e.y-s.y);
      const steps=Math.ceil(len/step);
      for(let i=0;i<steps;i++){
        const x=s.x+(e.x-s.x)*i/steps,y=s.y+(e.y-s.y)*i/steps;
        const r=Math.max(.001,Math.hypot(cx-x,cy-y));
        nodes.push({x,y,dx:(cx-x)/r,dy:(cy-y)/r,r});
      }
    }
    if(!nodes.length||nodes.length*count>3000000)return;
    const grid=new Float32Array(nodes.length*count), path=new Uint8Array(grid.length);
    const at=(x,y)=>4*(clamp(x|0,0,w-1)+w*clamp(y|0,0,h-1));
    for(let i=0;i<nodes.length;i++){
      const {x,y,dx,dy,r}=nodes[i];
      let ok=true;
      for(let j=0;j<count;j++){
        const u=x+dx*j,v=y+dy*j;
        if(j>1&&(!mask[at(u,v)>>2]||j>=.7*r))ok=false;
        if(!ok){grid[i*count+j]=-1e5;continue;}
        const fine=diff(a,at(u-dx*.8,v-dy*.8),at(u+dx*.8,v+dy*.8));
        const wide=diff(a,at(u-2*dx,v-2*dy),at(u+2*dx,v+2*dy));
        grid[i*count+j]=Math.min(75,fine*.7+wide*.3)-12*j/count-(j?1.5:0);
      }
    }
    let prev=new Float64Array(count),next=new Float64Array(count);
    for(let t=0;t<nodes.length*2;t++){
      const i=t%nodes.length,idx=i*count;
      for(let j=0;j<count;j++){
        let high=-Infinity,src=j;
        for(let k=Math.max(0,j-4);k<=Math.min(count-1,j+4);k++){
          const diff=Math.abs(j-k), q=prev[k]-diff*5-diff*diff*1.75;
          if(q>high){high=q;src=k;}
        }
        next[j]=high+grid[idx+j];path[idx+j]=src;
      }
      [next,prev]=[prev,next];
    }
    let state=prev.indexOf(Math.max(...prev));
    const moves=new Uint8Array(nodes.length);
    for(let i=nodes.length-1;i>=0;i--){moves[i]=state;state=path[i*count+state];}
    const c=create(w,h),ctx=c.getContext('2d');
    ctx.beginPath();
    for(let i=0;i<nodes.length;i++){
      const s=nodes[i],j=(moves[(i+nodes.length-1)%nodes.length]+moves[i]*2+moves[(i+1)%nodes.length])*.25;
      ctx.lineTo(s.x+j*s.dx,s.y+j*s.dy);
    }
    ctx.closePath();ctx.fill('evenodd');
    const weights=ctx.getImageData(0,0,w,h).data;
    for(let i=0;i<mask.length;i++)mask[i]=Math.min(mask[i],weights[i*4+3]);
  }

  // 단색·선형 배경은 외곽에서 연결된 비슷한 색상만 지우고 내부의 흰 도형은 보존한다.
  function object(a,mask,w,edge,base) {
    const n=mask.length, D=new Uint16Array(n), queue=new Int32Array(n);
    let front=0,end=0, depth=0, total=0;
    const deltas=[-1,1,-w,w];
    for(const i of edge){queue[end++]=i; D[i]=1;}
    while(front<end){
      const i=queue[front++];depth=D[i];
      for(const step of deltas){
        const j=i+step;
        if(mask[j]&&!D[j]){queue[end++]=j;D[j]=depth+1;}
      }
    }
    if(depth<3)return;
    total=end;
    const marked=new Uint8Array(n);
    const cutoff=Math.max(4,base.noise*4);
    const similar=i=>{
      for(let k=0;k<3;k++)if(Math.abs(a[i*4+k]-base.at(i,k))>cutoff)return false;
      return true;
    };
    front=end=0;
    for(const i of edge)if(similar(i)){marked[i]=1;queue[end++]=i;}
    while(front<end){
      const i=queue[front++];
      for(const step of deltas){
        const j=i+step;
        if(!mask[j]||marked[j])continue;
        if(!similar(j))continue;
        queue[end++]=j;marked[j]=1;
      }
    }
    if(total-end<Math.min(15,total*.2))throw Error('배경과 구분되는 개체가 없습니다. 윤곽선을 직접 지정해 주세요.');
    for(let i=0;i<n;i++)if(marked[i])mask[i]=0;
    // 3x3 이웃의 합의로 경계의 고립 픽셀을 줄인다.
    const copy=mask.slice();
    for(let i=w+1;i<n-w-1;i++)if(D[i]&&D[i]>1){
      let hits=0;
      for(let y=-1;y<=1;y++)for(let x=-1;x<=1;x++)if(copy[i+x+y*w])hits++;
      if(hits<3)mask[i]=0; else if(hits>6)mask[i]=255;
    }
  }
  function extract(canvas,points,mode='smart',alphaMap=null){
    if(!canvas?.width||!canvas?.height||!Array.isArray(points)||points.length<3||points.some(p=>!Number.isFinite(p.x)||!Number.isFinite(p.y)))throw Error('개체 둘레에 세 점 이상을 지정해 주세요.');
    if(!['polygon','text','smart','mask'].includes(mode))throw Error('지원하지 않는 분리 방식입니다.');
    const W=canvas.width,H=canvas.height, p=points.map(({x,y})=>({x:clamp(x,0,W),y:clamp(y,0,H)}));
    const x0=Math.max(0,Math.floor(Math.min(...p.map(t=>t.x)))-12), y0=Math.max(0,Math.floor(Math.min(...p.map(t=>t.y)))-12);
    const w=Math.min(W,Math.ceil(Math.max(...p.map(t=>t.x)))+12)-x0, h=Math.min(H,Math.ceil(Math.max(...p.map(t=>t.y)))+12)-y0;
    const path=create(w,h), pen=path.getContext('2d');
    pen.beginPath();p.forEach(({x,y})=>pen.lineTo(x-x0,y-y0));pen.closePath();pen.fill('evenodd');
    const n=w*h, colors=pen.getImageData(0,0,w,h), layer=colors.data;
    const mask=new Uint8Array(n),edge=[];
    const image=canvas.getContext('2d').getImageData(x0,y0,w,h), original=image.data;
    const residue=new ImageData(original.slice(),w,h), back=residue.data;
    let transparent=0, nearby=0, seen=0, inside=0;
    for(let i=0;i<n;i++){
      mask[i]=alphaMap?alphaMap[(y0+Math.floor(i/w))*W+x0+i%w]:layer[4*i+3];
      if(mask[i]){
        inside++;
        if(original[4*i+3]<250)transparent++;
      } else if(original[4*i+3]<250)nearby++;
      if(mask[i]&&original[i*4+3])seen++;
    }
    if(seen<3)throw Error('이 영역에 분리할 픽셀이 없습니다. 레이어와 선택 범위를 확인해 주세요.');
    for(let i=0;i<n;i++)if(mask[i]&&(!(i%w)||i%w===w-1||!mask[i-1]||!mask[i+1]||!mask[i-w]||!mask[i+w]))edge.push(i);
    const clear=transparent>inside*.005||(mode!=='text'&&nearby>n*.005);
    const base=clear?null:plane(original,edge,w);
    const ink=mode==='text'&&!clear?lettering(original,mask,w,h,base):null;
    if(mode==='smart'&&!clear){
      if(base)object(original,mask,w,edge,base);
      else snap(original,mask,w,h,p.map(q=>({x:q.x-x0,y:q.y-y0})));
    }
    let minX=w,minY=h,maxX=-1,maxY=-1;
    const holes=new Uint8Array(n);
    for(let i=0;i<n;i++)if(mask[i]&&original[4*i+3]){
      const x=i%w,y=(i/w)|0;
      minX=Math.min(minX,x);minY=Math.min(minY,y);maxX=Math.max(maxX,x);maxY=Math.max(maxY,y);
      holes[i]=1;
    }
    if(maxX<0)throw Error('분리할 개체를 찾지 못했습니다. 윤곽선을 직접 선택해 주세요.');
    if(!clear){
      if(base){for(let i=0;i<n;i++)if(holes[i])for(let k=0;k<3;k++)back[4*i+k]=base.at(i,k);}
      else complete(back,holes,w,h);
    }
    layer.fill(0);
    for(let i=0;i<n;i++)if(holes[i]){
      const t=4*i;
      let alpha=mask[i]/255;
      if(clear){
        const old=original[t+3]/255;
        for(let k=0;k<3;k++)layer[t+k]=original[t+k];
        layer[t+3]=byte(255*old*alpha);
        back[t+3]=alpha>=1?0:byte(255*old*(1-alpha)/(1-old*alpha));
        continue;
      }
      if(ink&&!base){
        const delta=(luma(back,t)-luma(original,t))*ink.polarity;
        alpha=clamp(delta/ink.peak,0,1);
      }
      if(mode==='smart'&&(i<w||i>=n-w||!holes[i-1]||!holes[i+1]||!holes[i-w]||!holes[i+w])){
        let best=0,reference=t;
        for(let yy=-2;yy<=2;yy++)for(let xx=-2;xx<=2;xx++){
          const j=i+yy*w+xx;
          if(!holes[j]||Math.abs(j%w-i%w)>2)continue;
          const d=diff(original,j*4,t);
          if(d<=best)continue;
          let dot=0;
          for(let k=0;k<3;k++)dot+=(original[t+k]-back[t+k])*(original[j*4+k]-original[t+k]);
          if(dot>0){best=d;reference=4*j;}
        }
        let dot=0,len=0;
        for(let k=0;k<3;k++){const v=original[reference+k]-back[t+k];dot+=v*(original[t+k]-back[t+k]);len+=v*v;}
        if(len>25)alpha=Math.min(alpha,clamp(dot/len,0,1));
      }
      // 역합성 단계에서 배경색 오염이 남지 않도록 실제 범위 안에서 전경색을 복원한다.
      if(mode!=='polygon'&&!alphaMap)for(let k=0;k<3;k++){
        const b=back[t+k], d=original[t+k]-b;
        alpha=Math.max(alpha,d>0?d/(255-b):d<0?-d/b:0);
      }
      const opacity=clamp(Math.ceil(255*alpha),1,255);
      layer[t+3]=opacity;
      for(let k=0;k<3;k++)layer[t+k]=(alphaMap||mode==='polygon')?original[t+k]:byte(back[t+k]+(original[t+k]-back[t+k])*255/opacity);
    }
    const remaining=create(W,H), target=remaining.getContext('2d');
    target.drawImage(canvas,0,0);target.putImageData(residue,x0,y0);
    const cw=maxX-minX+1,ch=maxY-minY+1,crop=create(cw,ch);
    crop.getContext('2d').putImageData(colors,-minX,-minY);
    const text=mode==='text';
    return {canvas:remaining,layer:{x:x0+minX,y:y0+minY,w:cw,h:ch,canvas:crop,name:text?'분리한 텍스트':'분리한 개체',type:text?'text':'object'}};
  }
  window.JiniCut=extract;
})();

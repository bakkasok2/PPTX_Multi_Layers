/* 평면 슬라이드 분리. 원본 좌표에서 마스크를 만들고, 각 전경의 경계색을 역산한다. */
(() => {
  'use strict';
  const {min,max,round,abs,floor,ceil}=Math;
  const tick=()=>new Promise(r=>setTimeout(r,0));
  const canvas=(w,h,d)=>{
    const c=document.createElement('canvas'); c.width=w;c.height=h;
    if(d)c.getContext('2d').putImageData(new ImageData(d,w,h),0,0);
    return c;
  };
  // 불규칙한 테두리나 가장자리에 놓인 물체가 배경 추정에 끼어들지 않도록
  // 내부 표본을 포함해 일치하는 픽셀 수가 가장 많은 RGB 평면을 선택한다.
  function surface(p,w,h){
    const s=[];
    for(let j=0;j<24;j++)for(let i=0;i<32;i++){
      const x=floor((i+.5)*w/32),y=floor((j+.5)*h/24),k=(y*w+x)*4;
      s.push([x/w,y/h,p[k],p[k+1],p[k+2]]);
    }
    let best=0,model,seed=431;
    const sample=()=>s[(seed=Math.imul(seed,1664525)+1013904223>>>0)%s.length];
    for(let t=0;t<140;t++){
      const a=sample(),b=sample(),c=sample(),x=b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],v=c[1]-a[1],det=x*v-y*u;
      if(abs(det)<.065)continue;
      const f=[];
      for(let q=2;q<5;q++){
        let dx=((b[q]-a[q])*v-(c[q]-a[q])*y)/det,dy=((c[q]-a[q])*x-(b[q]-a[q])*u)/det;
        f.push(a[q]-a[0]*dx-a[1]*dy,dx,dy);
      }
      let score=0;
      for(const r of s){
        let err=0;
        for(let q=0;q<3;q++)err=max(err,abs(f[q*3]+f[q*3+1]*r[0]+f[q*3+2]*r[1]-r[q+2]));
        if(err<6)score+=1-err/12;
      }
      if(score>best){best=score;model=f;}
    }
    if(best<s.length*.32)return null;
    const bg=new Uint8ClampedArray(p.length);
    for(let y=0,k=0;y<h;y++)for(let x=0;x<w;x++,k+=4){
      for(let q=0;q<3;q++)bg[k+q]=model[q*3]+model[q*3+1]*(x/w)+model[q*3+2]*(y/h);
      bg[k+3]=255;
    }
    return bg;
  }
  // 마스크 안쪽은 여러 해상도에서 바깥 색을 선형 보간한다.
  function heal(src,mask,w,h){
    const dst=src.slice(),a=ceil(w/2),b=ceil(h/2);
    if(a*b<=1)return dst;
    const sub=new Uint8ClampedArray(a*b*4),hole=new Uint8Array(a*b);
    for(let i=0;i<w*h;i++){
      if(mask[i])continue;
      const j=(floor((i%w)/2)+a*floor(i/(2*w)))*4,n=sub[j+3]++;
      for(let q=0;q<3;q++)sub[j+q]+=(src[i*4+q]-sub[j+q])/(1+n);
    }
    for(let j=0;j<a*b;j++){hole[j]=!sub[j*4+3];sub[j*4+3]=255;}
    const fill=heal(sub,hole,a,b);
    for(let i=0;i<w*h;i++){
      if(!mask[i])continue;
      const u=max(0,(i%w)*.5-.25),v=max(0,floor(i/w)*.5-.25),
            x=floor(u),y=floor(v),fx=u-x,fy=v-y,k=(x+a*y)*4,dx=x+1<a?4:0,dy=y+1<b?a*4:0;
      for(let q=k;q<k+3;q++)dst[i*4+q-k]=(fill[q]*(1-fx)+fill[q+dx]*fx)*(1-fy)+(fill[q+dy]*(1-fx)+fill[q+dy+dx]*fx)*fy;
    }
    return dst;
  }
  function components(m,w,h,lo,hi,visit){
    const n=w*h,labels=new Int32Array(n),stack=new Int32Array(n);
    let id=0;
    for(let start=0;start<n;start++){
      if(labels[start]||!m[start]) continue;
      let x0=w,y0=h,x1=0,y1=0,pos=0,end=1;
      const c=m[start];
      stack[0]=start;labels[start]=++id;
      while(pos<end){
        const i=stack[pos++],x=i%w,y=floor(i/w);
        x0=min(x0,x);x1=max(x1,x);y0=min(y0,y);y1=max(y1,y);
        for(let j=i-(y?w:0);j<=i+(y+1<h?w:0);j+=w)
          for(let t=j-(x?1:0);t<=j+(x+1<w?1:0);t++){
            if(!labels[t]&&m[t]===c){labels[t]=id;stack[end++]=t;}
          }
      }
      if(end>=lo&&end<=hi)visit({x:x0,y:y0,r:x1+1,b:y1+1,count:end,c,id},stack);
    }
    return labels;
  }
  function join(a,b){
    a.x=min(a.x,b.x);a.y=min(a.y,b.y);a.r=max(a.r,b.r);a.b=max(a.b,b.b);
    a.count+=b.count;
    for(const k of b.items)a.items.push(k);
  }
  // 같은 극성의 자소와 낱자를 인접한 줄로 병합한다.
  function lineGroups(pieces,scale,simple){
    pieces.sort((a,b)=>a.x-b.x||a.y-b.y);
    let lines=[];
    for(let i=0;i<pieces.length;i++){
      let a=pieces[i];a.items=[a.id];
      const ah=a.b-a.y;
      let at=-1,score=Infinity;
      for(let j=lines.length-1;j>=0;j--){
        const b=lines[j],gap=a.x-b.r;
        if(a.c!==b.c||gap>scale*.12)continue;
        const bh=b.b-b.y,d=max(ah,bh),extra=max(1,scale*.002),over=min(b.b,a.b)-max(b.y,a.y);
        if(gap>max(scale*.008,d*1.15)||over<min(ah,bh)*.12-extra)continue;
        if(max(b.b,a.b)-min(b.y,a.y)>d*1.36+extra)continue;
        const penalty=max(gap,0)+abs((a.b+a.y)-(b.b+b.y))*.38;
        if(penalty<score){score=penalty;at=j;}
      }
      if(at<0)lines.push(a);else join(lines[at],a);
    }
    lines.sort((a,b)=>a.y-b.y||a.x-b.x);
    for(let j=0;j<lines.length;j++){
      const a=lines[j];if(!a)continue;
      for(let k=j+1;k<lines.length;k++){
        const b=lines[k];if(!b||a.c!==b.c)continue;
        const h=max(a.b-a.y,b.b-b.y),gap=max(a.x-b.r,b.x-a.r),dy=max(a.y-b.b,b.y-a.b);
        if(b.y>a.b+scale*.015)break;
        if((dy<0&&gap<h*.95&&max(a.b,b.b)-min(a.y,b.y)<h*1.21)||
          (gap<0&&dy<max(1,scale*.007)&&min(a.b-a.y,b.b-b.y)<h*.62)){
          join(a,b);lines[k]=null;
        }
      }
    }
    return lines.filter(a=>{
      if(!a)return false;
      const h=a.b-a.y,w=a.r-a.x,density=a.count/(h*w);
      return h>=max(3,scale*.008)&&h<scale*.155&&a.items.length>=(simple?2:7)&&
        w>h*(simple?1.25:2.25)&&density>(simple?.04:.106)&&density<.72&&
        (simple||w>scale*.056&&w<max(h,scale*.017)*a.items.length*1.3);
    });
  }
  function glyphs(src,w,h,level,plane){
    const flat=!!plane;
    const n=w*h,lum=new Uint8Array(n),polarity=new Uint8Array(n);
    for(let i=0;i<n;i++)lum[i]=(src[i*4]*77+src[i*4+1]*150+src[i*4+2]*29)>>8;
    const size=min(w,h),reach=max(4,round(size*(flat?.022:.016))),cutoff=flat?23:65-level*.31;
    const bins=new Int32Array(16),stride=max(1,round(reach*.19)),step=flat?max(1,round(reach*.15)):1;
    const near=flat?new Uint8Array(n):null;
    if(flat)for(let i=0;i<n;i++)near[i]=delta(src,plane,i*4)<5;
    for(let y=0;y<h;y+=stride)for(let x=0;x<w;x+=stride){
      const cy=y+(stride>>1),cx=x+(stride>>1),y0=max(cy-reach,0),y1=min(cy+reach+1,h),
            x0=max(cx-reach,0),x1=min(cx+reach+1,w);
      bins.fill(0);
      let nearby=0,total=0;
      for(let v=y0;v<y1;v+=step)for(let j=v*w+x0;j<v*w+x1;j+=step){
        bins[lum[j]>>4]++;total++;
        if(flat)nearby+=near[j];
      }
      let mid=total*.5,b=0;
      while(b<15&&(mid-=bins[b])>0)b++;
      const mu=b*16+8;
      for(let v=y;v<min(h,y+stride);v++)for(let i=v*w+x;i<v*w+min(w,x+stride);i++){
        if(flat&&nearby>total*.18){
          if(!near[i])polarity[i]=3;
          continue;
        }
        const diff=lum[i]-mu;
        if(diff<-cutoff&&lum[i]<(flat?210:133))polarity[i]=1;
        else if(diff>cutoff&&lum[i]>(flat?40:180))polarity[i]=2;
      }
    }
    let pieces=[];
    const ids=components(polarity,w,h,max(2,round(size*size*.000004)),n*.01,a=>{
      if(a.r-a.x<size*(flat?.145:.087)&&a.b-a.y<size*(flat?.145:.08)&&a.r-a.x+a.b-a.y>=4&&
        (flat||a.count>=(a.r-a.x)*(a.b-a.y)*.10))pieces.push(a);
    });
    if(pieces.length>5500)pieces=pieces.sort((a,b)=>b.count-a.count).slice(0,5500);
    const ref=[];
    const lines=lineGroups(pieces.map(a=>({...a})),size,flat).filter(a=>!flat||a.c===3||a.items.length>8&&a.r-a.x>size*.1&&a.r-a.x>3.6*(a.b-a.y));
    for(let j=0;j<lines.length;j++){
      const a=lines[j];
      if(lines.some(b=>b!==a&&b.count>a.count&&min(a.r,b.r)-max(a.x,b.x)>(a.r-a.x)*.72&&
          min(a.b,b.b)-max(a.y,b.y)>(a.b-a.y)*.74)){lines.splice(j--,1);continue;}
    }
    for(let j=0;j<lines.length;j++)for(const id of lines[j].items)ref[id]=j+1;
    if(!flat){
      const viable=[],bands=new Uint8Array(n),span=max(4,round(size*.018));
      for(const a of pieces)if(!ref[a.id]&&a.b-a.y<size*.065&&a.r-a.x<size*.062&&
        a.count>=(a.r-a.x)*(a.b-a.y)*.16)viable[a.id]=a.c;
      for(let y=0;y<h;y++){
        let prev=-span-1,last=0;
        for(let j=y*w;j<(y+1)*w;j++){
          const sign=viable[ids[j]];if(!sign)continue;
          if(last===sign&&j-prev<=span)bands.fill(sign,prev+1,j);
          prev=j;last=bands[j]=sign;
        }
      }
      components(bands,w,h,span*5,n*.065,(a,indices)=>{
        if(a.r-a.x<(a.b-a.y)*4.2||a.b-a.y<size*.011||a.r-a.x<size*.10)return;
        const strokes=new Set();
        let ink=0;
        for(let k=0;k<a.count;k++){
          const id=ids[indices[k]];
          if(viable[id]===a.c){strokes.add(id);ink++;}
        }
        if(strokes.size<8||ink<(a.r-a.x)*(a.b-a.y)*.17)return;
        lines.push(a);for(const id of strokes)ref[id]=lines.length;
      });
      for(const slope of [-.265,.265,-.135,.135]){
        const rotated=[];
        for(const a of pieces){
          if(ref[a.id])continue;
          const shift=round(slope*(a.x+a.r)/2);
          rotated.push({...a,y:a.y-shift,b:a.b-shift});
        }
        for(const a of lineGroups(rotated,size,false)){
          if(a.r-a.x<4.3*(a.b-a.y)||a.items.length<11)continue;
          lines.push(a);
          for(const id of a.items)ref[id]=lines.length;
        }
      }
      // 기울어진 문장의 짧은 획, 마침표, 낱자는 양 옆의 글자와 가까운 줄에 넣는다.
      const reach2=max(4,round(size*.016));
      for(const a of pieces){
        if(ref[a.id]||a.r-a.x>reach2*2||a.b-a.y>reach2*2)continue;
        const support=new Map();
        for(let y=max(0,a.y-1);y<min(h,a.b+1);y+=2){
          for(let x=max(0,a.x-reach2);x<min(w,a.r+reach2);x+=2){
            const i=y*w+x,id=ref[ids[i]];if(!id||polarity[i]!==a.c)continue;
            const bit=x<a.x?1:x>=a.r?2:0;
            support.set(id,(support.get(id)||0)|bit);
          }
        }
        for(const [id,direction] of support)if(direction===3){ref[a.id]=id;break;}
      }
    }
    const mask=new Uint16Array(n);
    for(let i=0;i<n;i++)mask[i]=ref[ids[i]]||0;
    return {mask,lines};
  }
  function expand(mask,w,h,r=1){
    const out=mask.slice();
    for(let i=0;i<w*h;i++){
      if(!mask[i])continue;
      const x=i%w,y=floor(i/w);
      for(let j=i-min(r,y)*w;j<=i+min(r,h-1-y)*w;j+=w)
        for(let k=j-min(r,x);k<=j+min(r,w-1-x);k++)if(!out[k])out[k]=mask[i];
    }
    return out;
  }
  const delta=(p,b,k)=>max(abs(p[k]-b[k]),abs(p[k+1]-b[k+1]),abs(p[k+2]-b[k+2]));
  function simpleObjects(src,bg,w,h,level){
    const n=w*h,fg=new Uint8Array(n),region=new Uint16Array(n),minDist=max(2,8-level*.074);
    for(let i=0;i<n;i++)if(delta(src,bg,4*i)>minDist)fg[i]=1;
    const items=[];
    const ids=components(fg,w,h,max(5,n*.000013),n*.96,a=>items.push(a));
    const keep=[];
    items.sort((a,b)=>b.count-a.count);
    const parts=[];
    for(const a of items.slice(0,150)){
      // 간판 내부의 흰 도형이나 구멍에 놓인 부품은 부모 개체와 함께 움직인다.
      const parent=parts.find(b=>a.x>=b.x&&a.r<=b.r&&a.y>=b.y&&a.b<=b.b);
      if(parent){keep[a.id]=keep[parent.id];continue;}
      if(a.count<max(9,n*.000038))continue;
      parts.push(a);keep[a.id]=parts.length;
    }
    for(let i=0;i<n;i++)region[i]=keep[ids[i]]||0;
    return region;
  }
  // 사진 배경에서는 축소한 픽셀 격자에서 색 경계가 약한 순으로 연결한다.
  // 최종 외곽은 원본 색과 거리를 함께 비교해 원래 해상도에서 복원한다.
  function scene(src,w,h,level){
    const step=max(1,ceil(max(w,h)/550)),a=ceil(w/step),b=ceil(h/step),n=a*b;
    const rgb=new Float32Array(n*3),count=new Uint32Array(n);
    for(let y=0,k=0;y<h;y++)for(let x=0;x<w;x++,k+=4){
      const j=floor(x/step)+a*floor(y/step);count[j]++;
      for(let q=0;q<3;q++)rgb[3*j+q]+=src[k+q];
    }
    for(let j=0;j<n;j++)for(let q=0;q<3;q++)rgb[3*j+q]/=count[j];
    const edges=Array.from({length:450},()=>[]);
    function connect(i,j){
      let d=0;
      for(let q=0;q<3;q++)d+=(rgb[3*i+q]-rgb[3*j+q])**2;
      edges[round(Math.sqrt(d))].push(i,j);
    }
    const parent=new Int32Array(n),weight=new Float32Array(n);
    count.fill(1);
    for(let i=0;i<n;i++){
      parent[i]=i;
      if(i%a>0)connect(i,i-1);
      if(i>=a)connect(i,i-a);
    }
    function root(i){while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i];}return i;}
    const bias=1350-level*10,low=max(14,round(n*(.0018-.000014*level)));
    for(let pass=0;pass<2;pass++){
      for(let d=0;d<edges.length;d++){
        const pairs=edges[d];
        for(let k=0;k<pairs.length;k+=2){
          let i=root(pairs[k]),j=root(pairs[k+1]);
          if(i===j)continue;
          if(count[i]<count[j]){const tmp=j;j=i;i=tmp;}
          if(pass===0?(d>weight[i]+bias/count[i]||d>weight[j]+bias/count[j]):count[j]>=low)continue;
          count[i]+=count[j];weight[i]=d;parent[j]=i;
        }
      }
    }
    const boxes=[];
    for(let i=0;i<n;i++){
      const j=root(i),x=i%a,y=floor(i/a);
      const z=boxes[j]||(boxes[j]={x:a,y:b,r:0,b:0,id:j,n:count[j],edge:0});
      z.x=min(z.x,x);z.y=min(z.y,y);z.r=max(z.r,x+1);z.b=max(z.b,y+1);
      if(x===0||y===0||x===a-1||y===b-1)z.edge++;
    }
    const selected=boxes.filter(z=>{
      const touched=(z.x===0)+(z.y===0)+(z.r===a)+(z.b===b),area=(z.r-z.x)*(z.b-z.y);
      return z.n>low*.78&&z.n<n*.54&&touched<3&&z.edge<Math.sqrt(z.n)*1.16&&z.n/area>.13;
    });
    selected.sort((i,j)=>(j.n/(1+j.edge))-(i.n/(1+i.edge)));
    const map=new Uint16Array(n);
    selected.slice(0,round(14+level*.24)).forEach((z,i)=>map[z.id]=i+1);
    for(let j=0;j<n;j++)parent[j]=root(j);
    // 중앙 개체에 포함된 작은 재질·광택·그림자를 공유 경계가 가장 긴 이웃에 귀속한다.
    const links=[];
    for(let j=0;j<n;j++){
      const id=parent[j],box=boxes[id];
      if(map[id]||box.edge||box.n>n*.11)continue;
      const adj=links[id]||(links[id]=new Map());
      for(const t of [j-1,j+1,j-a,j+a]){
        const other=parent[t];if(other===id)continue;
        adj.set(other,(adj.get(other)||0)+1);
      }
    }
    for(let pass=0;pass<4;pass++){
      const assign=[];
      links.forEach((adj,id)=>{
        if(map[id])return;
        let total=0,best=0,target=0,inside=0;
        for(const [j,len] of adj){
          total+=len;
          if(map[j]){
            inside+=len;
            if(len>best){best=len;target=map[j];}
          }
        }
        if(inside>total*.18&&target)assign.push([id,target]);
      });
      for(const [id,target] of assign)map[id]=target;
    }
    for(let j=0;j<n;j++)parent[j]=map[parent[j]];
    const out=new Uint16Array(w*h);
    for(let y=0,i=0;y<h;y++){
      const v=(y+.5)/step-.5,iy=floor(y/step);
      for(let x=0;x<w;x++,i++){
        const u=(x+.5)/step-.5,ix=floor(x/step),k=ix+a*iy;
        const id=parent[k];
        if(ix>0&&iy>0&&ix+1<a&&iy+1<b&&parent[k-1]===id&&parent[k+1]===id&&parent[k-a]===id&&parent[k+a]===id){
          out[i]=id;continue;
        }
        let best=Infinity;
        for(let yy=max(0,iy-1);yy<=min(b-1,iy+1);yy++)for(let xx=max(0,ix-1);xx<=min(a-1,ix+1);xx++){
          const j=xx+a*yy;
          let cost=680*((u-xx)**2+(v-yy)**2);
          for(let q=0;q<3;q++)cost+=(src[i*4+q]-rgb[3*j+q])**2;
          if(cost<best){best=cost;out[i]=parent[j];}
        }
      }
    }
    return out;
  }
  // 부분 투명 픽셀은 가장 가까운 내부 색에서 가능한 불투명도를 구한다.
  // RGB 역산이 범위를 벗어나지 않도록 하한을 두어 다시 합쳤을 때 원본과 맞춘다.
  function separate(src,base,mask,w,h,type,soft,halo){
    const all=[],n=w*h;
    for(let i=0;i<n;i++){
      const id=mask[i];if(!id)continue;
      const x=i%w,y=floor(i/w),z=all[id]||(all[id]={x:w,y:h,r:0,b:0,id,n:0});
      z.x=min(z.x,x);z.y=min(z.y,y);z.r=max(z.r,x+1);z.b=max(z.b,y+1);z.n++;
    }
    const results=[];
    const boxes=all.filter(Boolean).sort((a,b)=>a.y-b.y||a.x-b.x);
    for(const box of boxes){
      const {x,y,r,b,id}=box,cw=r-x,ch=b-y,buf=new Uint8ClampedArray(cw*ch*4);
      let visible=0;
      for(let j=y,t=0;j<b;j++)for(let k=x;k<r;k++,t+=4){
        const i=j*w+k,s=i*4;
        if(mask[i]!==id)continue;
        const dist=delta(src,base,s);
        if(dist===0&&soft)continue;
        let a=1;
        if(soft&&(halo?.[i]||type==='text'||i<w||i>=n-w||mask[i-1]!==id||mask[i+1]!==id||mask[i-w]!==id||mask[i+w]!==id)){
          let high=dist;
          for(let u=max(0,j-1);u<=min(h-1,j+1);u++)for(let v=max(0,k-1);v<=min(w-1,k+1);v++){
            const idx=u*w+v;
            if(mask[idx]===id)high=max(high,delta(src,base,idx*4));
          }
          a=halo?.[i]?halo[i]/255:high>0?min(1,dist/high):1;
          for(let q=0;q<3;q++){
            const bg=base[s+q],d=src[s+q]-bg;
            if(d)a=max(a,d>0?d/(255-bg):-d/bg);
          }
          a=max(1,ceil(255*a))/255;
        }
        for(let q=0;q<3;q++)buf[t+q]=base[s+q]+(src[s+q]-base[s+q])/a;
        buf[t+3]=255*a;
        if(a>.1)visible++;
      }
      if(!visible)continue;
      results.push({type,name:(type==='text'?'텍스트 ':'개체 ')+(results.length+1),x,y,w:cw,h:ch,canvas:canvas(cw,ch,buf)});
    }
    return results;
  }
  window.PixelOps={heal,expand,components,canvas,surface,simpleObjects,separate,glyphs,scene};window.segment=async function(originalCanvas,options={}){
    const {width:w,height:h}=originalCanvas;
    const src=originalCanvas.getContext('2d',{willReadFrequently:true}).getImageData(0,0,w,h).data;
    const level=max(0,min(100,Number(options.threshold??35)));
    const plane=surface(src,w,h);
    await tick();
    const letters=glyphs(src,w,h,level,plane),a=expand(letters.mask,w,h,max(1,round(min(w,h)/(plane?800:410))));
    const clean=letters.lines.length?heal(src,a,w,h):src.slice();
    if(plane){
      for(let i=0;i<w*h;i++)if(a[i]&&delta(clean,plane,i*4)<10)
        for(let q=0;q<3;q++)clean[i*4+q]=plane[i*4+q];
    }
    const text=separate(src,clean,a,w,h,'text',true);
    await tick();
    const mask=plane?simpleObjects(clean,plane,w,h,level):scene(clean,w,h,level);
    const bg=plane||heal(clean,mask,w,h);
    if(plane)for(let i=0;i<w*h;i++){
      if(!mask[i]&&delta(clean,bg,i*4)<4)
        for(let q=0;q<3;q++)bg[i*4+q]=clean[i*4+q];
    }
    const objects=separate(clean,bg,mask,w,h,'object',!!plane);
    return [{type:'background',name:'배경',x:0,y:0,w,h,canvas:canvas(w,h,bg)},...objects,...text];
  };
})();

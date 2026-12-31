(() => {
 'use strict';
 const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
 let worker=null,queue=Promise.resolve(),gen=0,rejectActive;
 function stop(){gen++;worker?.terminate();worker=null;rejectActive?.(Error('글자 인식 중단'))}
 async function scan(c,mode=11){
  if(location.protocol==='file:')throw Error('로컬 파일로 열면 인식 모듈을 읽을 수 없습니다. 지니 매직레이어 GitHub Pages 주소에서 열어 주세요.');
  let bytes=await (await new Promise((ok,no)=>c.toBlob(b=>b?ok(b):no(Error('이미지 해석 실패'))))).arrayBuffer();
  worker??=new Worker('ocr/engine.js?v=5');
  const tsv=await new Promise((ok,no)=>{
   const timer=setTimeout(()=>fail(Error('글자 인식 시간 초과')),90000);
   function finish(){clearTimeout(timer);rejectActive=null}
   function fail(e){finish();worker?.terminate();worker=null;no(e)}
   rejectActive=fail;worker.onerror=e=>fail(Error(e.message||'사이트 내 인식 엔진을 읽지 못했습니다.'));
   worker.onmessage=({data})=>{if(data.error)return fail(Error(data.error));finish();ok(data.tsv)};
   worker.postMessage({bytes,mode},[bytes])
  });
  return tsv;
 }
  function parse(tsv,sx,sy,width,height){
    const rows=new Map(),out=[],hints=new Map();
    for(const line of (tsv||'').split(/\r?\n/)){
      const a=line.split('\t');if(a[0]==='4')hints.set(a.slice(1,5).join('/'),a.slice(6,10).map(Number));if(a[0]!=='5'||a.length<12)continue;
      const [x,y,w,h,confidence]=a.slice(6,11).map(Number);
      const text=a.slice(11).join(' ').trim().normalize('NFC');
      if(!text||!(w>0&&h>0)||!Number.isFinite(x+y+confidence))continue;
      const key=a.slice(1,5).join('/');
      if(!rows.has(key))rows.set(key,[]);
      rows.get(key).push({x,y,w,h,confidence,text,hint:hints.get(key)});
    }
    function finish(group){
      if(!group?.length)return;
      let text='',score=0,total=0,x0=Infinity,y0=Infinity,x1=0,y1=0,prev;
      for(const w of group){
        if(prev){
          const gap=w.x-prev.x-prev.w,em=Math.max(w.h,prev.h);
          const hangul=/[가-힣]$/.test(prev.text)||/^[가-힣]/.test(w.text);
          if(gap>em*(hangul?.28:.075)&&!/^[.,:;!?)%\]]/.test(w.text)&&!/[([‘“]$/.test(prev.text))text+=' ';
        }
        text+=w.text;score+=w.confidence*w.text.length;total+=w.text.length;
        x0=Math.min(x0,w.x);y0=Math.min(y0,w.y);x1=Math.max(x1,w.x+w.w);y1=Math.max(y1,w.y+w.h);prev=w;
      }
      const hint=group[0].hint;
      if(hint&&hint[3]>=5&&hint[3]<y1-y0){y0=hint[1];y1=y0+hint[3]}
      const x=clamp(Math.floor(x0/sx),0,width),y=clamp(Math.floor(y0/sy),0,height);
      const w=clamp(Math.ceil(x1/sx),0,width)-x,h=clamp(Math.ceil(y1/sy),0,height)-y;
      const confidence=clamp(Math.round(score/total),0,100);
      if(!/[가-힣A-Za-z0-9]/.test(text)||w<3||h<4||h>height*.99||confidence<22||(text.length===1&&confidence<66))return;
      out.push({x,y,w,h,text,confidence});
    }
    for(const words of rows.values()){
      let group=[],prev;
      for(const w of words.sort((a,b)=>a.x-b.x)){
        if(prev&&w.x-prev.x-prev.w>1.12*Math.max(w.h,prev.h)){finish(group);group=[]}
        group.push(w);prev=w;
      }
      finish(group);
    }
    return out.sort((a,b)=>a.y-b.y||a.x-b.x);
  }
  // 양쪽 명도가 크게 다른 사진에서도 어두운 배경의 흰 글씨를 읽도록 지역별로 반전한다.
  function preprocess(canvas){
    const w=canvas.width,h=canvas.height,scale=Math.min(2.5,2450/Math.max(w,h),Math.sqrt(4e6/(w*h)));
    const c=document.createElement('canvas');c.width=Math.max(1,Math.round(w*scale));c.height=Math.max(1,Math.round(h*scale));
    const g=c.getContext('2d',{willReadFrequently:true}),W=c.width,H=c.height;
    g.fillStyle='white';g.fillRect(0,0,W,H);g.imageSmoothingQuality='high';g.drawImage(canvas,0,0,W,H);
    const im=g.getImageData(0,0,W,H),d=im.data,stride=W+1,sum=new Uint32Array(stride*(H+1));
    for(let y=0;y<H;y++){
      let row=0;
      for(let x=0;x<W;x++){
        const i=(y*W+x)*4,k=(y+1)*stride+x+1,gray=(d[i]*77+d[i+1]*150+d[i+2]*29)>>8;
        d[i]=gray;row+=gray;sum[k]=sum[k-stride]+row;
      }
    }
    const r=clamp(Math.round(Math.min(W,H)*.025),12,45);
    for(let y=0;y<H;y++){
      const top=Math.max(0,y-r),bottom=Math.min(H,y+r+1);
      for(let x=0;x<W;x++){
        const left=Math.max(0,x-r),right=Math.min(W,x+r+1),i=(y*W+x)*4;
        const avg=(sum[bottom*stride+right]-sum[top*stride+right]-sum[bottom*stride+left]+sum[top*stride+left])/((bottom-top)*(right-left));
        const difference=avg<116?d[i]-avg:avg-d[i];
        d[i]=d[i+1]=d[i+2]=255-Math.max(0,difference-13)*2.65;
      }
    }
    g.putImageData(im,0,0);return c;
  }
async function zones(c,rows,progress){
 const W=c.width,H=c.height,px=c.getContext('2d').getImageData(0,0,W,H).data;
 const lum=(x,y)=>{let j=(y*W+x)*4;return (px[j]*77+px[j+1]*150+px[j+2]*29)>>8};
 let seam=0,best=H*.12;
 for(let x=W*.2|0;x<W*.8;x++){let k=0;for(let y=0;y<H*.82;y+=2)if(Math.abs(lum(x,y)-lum(x-1,y))>57)k++;if(k>best){best=k;seam=x}}
 const cards=Precise.panels(px,W,H);
 
 const targets=[];
 if(seam){
  const last=Math.min(H*.30,...cards.map(p=>p.y));
  let counts=[];
  for(let y=0;y<last;y++){let a=0,b=0;for(let x=6;x<W-6;x+=2){let v=lum(x,y);if(x<seam?v>171:v<94)x<seam?a++:b++}counts.push(a>6&&b>6&&a+b<W*.465)}
  for(let j=0;j<counts.length;j++)if(counts[j]){
    let start=j;while(counts[j+1]||counts[j+2])j++;
    if(j-start<H*.018)continue;
    let y=Math.max(0,start-3),h=j-start+7;
    for(let [l,r,light] of [[0,seam,true],[seam,W,false]]){
     let x=r,end=l;for(let a=l;a<r;a++)for(let b=start;b<=j;b++){let v=lum(a,b);if(light?v>155:v<102){x=Math.min(x,a);end=Math.max(end,a)}}
     if(end-x>W*.12)targets.push({x,y,w:end-x+1,h,light,kind:'title'})
    }
  }
 }
 if(!seam){
  const glyphs=PixelOps.glyphs(px,W,H,65,null).lines;
  for(const l of glyphs){
   if(l.y>H*.165||l.r-l.x<W*.32||l.b-l.y<H*.043||l.b-l.y>H*.105||l.c!==1)continue;
   const area={x:l.x,y:l.y,w:l.r-l.x,h:l.b-l.y,kind:'title',light:false};
   if(rows.some(r=>r.confidence>=90&&r.w>area.w*.9&&Math.abs(r.y-area.y)<12&&!/[a-zA-Z]{2}/.test(r.text)))continue;
   targets.push(area)
  }
 }
 for(let card of cards.slice(0,8)){
  const light=card.color==='#000000',l=card.x+Math.round(card.w*.06),r=card.x+Math.round(card.w*.94),t=card.y+Math.round(card.h*.06),b=card.y+Math.round(card.h*.5);
  let hits=[],xs=[];
  for(let y=t;y<b;y++){
    let a=[];for(let x=l;x<r;x++)if(light?lum(x,y)>125:lum(x,y)<143)a.push(x);
    hits.push(a.length>card.w*.043);xs.push(a)
  }
  for(let k=0;k<hits.length;k++)if(hits[k]){
   let start=k;while(hits[k+1])k++;if(k-start<H*.047)continue;
   const arr=xs.slice(start,k+1).flat(),x=arr.reduce((s,v)=>Math.min(s,v),r),end=arr.reduce((s,v)=>Math.max(s,v),l);
   if(end-x>card.w*.36)targets.push({x,y:t+start,w:end-x+1,h:k-start+1,light,kind:'number'});
  }
 }
 if(targets.length)progress('제목·강조 숫자 재검사');
 const revised=[];
 for(const a of targets){
   let scale=a.kind==="title"?Math.min(2,36/a.h):Math.min(2.4,52/a.h),w=Math.round(a.w*scale),h=Math.round(a.h*scale),d=Engine.make(w+40,h+32),g=d.getContext('2d');g.fillStyle='white';g.fillRect(0,0,d.width,d.height);
   g.filter=a.light?'invert(1) grayscale(1) contrast(180%)':'grayscale(1) contrast(180%)';
   g.drawImage(c,a.x,a.y,a.w,a.h,20,16,w,h);
   let res=await read(d,7);if(!res.length)continue;
   let text=res.map(r=>r.text).join(' ').trim(),confidence=Math.round(res.reduce((s,r)=>s+r.confidence,0)/res.length);
   if(confidence<(seam?51:72)||a.kind==='number'&&!/^[0-9.,%배만명원조억+ -]+$/.test(text)||a.kind==='title'&&text.length<3)continue;
   revised.push({...a,text,confidence,recovered:true});
 }
 let rest=rows.filter(r=>!revised.some(a=>Math.min(a.x+a.w,r.x+r.w)-Math.max(a.x,r.x)>.2*Math.min(a.w,r.w)&&Math.abs(r.y+r.h/2-a.y-a.h/2)<.55*Math.max(a.h,r.h)));
 return [...revised,...rest]
} async function read(c,mode=3){return parse(await scan(c,mode),1,1,c.width,c.height)}
 function recognize(canvas,progress=()=>{},region=false){
  const ticket=gen;
  const job=queue.then(async()=>{
   if(ticket!==gen)throw Error('글자 인식 중단');
   progress(region?'선택한 영역 재인식':'슬라이드 전체 문자 인식 중');
   let rows=await read(canvas,region?6:3);
   if(region&&!rows.length){let input=preprocess(canvas);rows=parse(await scan(input,6),input.width/canvas.width,input.height/canvas.height,canvas.width,canvas.height)}
   if(!region&&window.JiniRecover)try{rows=await JiniRecover.retry(canvas,rows,(c,mode)=>read(c,mode||3),progress)}catch(e){if(!rows.length)throw e;rows.warning='추가 인식 실패'}
   if(!region){try{rows=await zones(canvas,rows,progress)}catch(e){if(!rows.length)throw e}}
   const cleaned=[];
   for(let r of rows.sort((a,b)=>b.confidence-a.confidence||b.w-a.w)){
    const chars=r.text.replace(/\s/g,'');
    if(!/[가-힣0-9]/.test(chars)&&r.confidence<68&&!region)continue;
    if(chars.length===1&&r.confidence<80&&!region)continue;
    if(cleaned.some(b=>Math.max(0,Math.min(r.x+r.w,b.x+b.w)-Math.max(r.x,b.x))*Math.max(0,Math.min(r.y+r.h,b.y+b.h)-Math.max(r.y,b.y))>.49*Math.min(r.w*r.h,b.w*b.h)))continue;
    cleaned.push(r)
   }
   return cleaned.sort((a,b)=>a.y-b.y||a.x-b.x).filter(r=>r.confidence>=32&&r.h<canvas.height*(region?1:.21)&&r.w>r.h*.26)
  });queue=job.catch(()=>{});return job
 }
 window.JiniOCR={recognize,stop,read,preprocess,scan,parse};
})();
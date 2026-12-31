(() => {
'use strict';
// 배경·그림은 제자리에서 읽는다. 아래 그림에서 얻은 글상자도 위 도형에 가려져야 한다.
async function process(s,opts,readFlat){
 const original=s.layers,output=[],text=l=>l.type==='text'&&l.text?.trim();
 const plan={cells:[...(s.nativeCells||[])],pending:[],more:0,reads:[]};
 const active=opts.ocr&&(opts.mixed||!original.some(text));
 s.warnings??=[];s.trace??=[];s.trace.push('원본 표·개체 순서 보존');
 let checked=0,added=0,failed=0,protectedCount=0;
 for(const layer of original){
  output.push(layer);
  const eligible=layer.bitmap||(opts.rerun&&layer.type==='background');
  if(!active||!eligible||layer.nativeTable||layer.hidden||!['object','background'].includes(layer.type))continue;
  const source=layer.canvas,w=source.width,h=source.height;
  if(w<48||h<18||w*h<4200)continue;
  try{
   const rgba=source.getContext('2d').getImageData(0,0,w,h).data;
   let trans=0;
   for(let i=3;i<rgba.length;i+=4)if(rgba[i]<255)trans++;
   if(trans>Math.max(w*h*.02,(w+h)*3)){protectedCount++;continue}
   const c=Engine.make(w,h),ctx=c.getContext('2d');
   ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);ctx.drawImage(source,0,0);
   const tmp={w,h,original:c,flat:true,trace:[],warnings:[],layers:[{type:'background',canvas:c,x:0,y:0,w,h}]};
   opts.status?.('그림 '+(++checked)+' 글자 분석');
   await readFlat(tmp);
   const sx=layer.w/w,sy=layer.h/h;
   const place=a=>({...a,x:layer.x+a.x*sx,y:layer.y+a.y*sy,w:a.w*sx,h:a.h*sy});
   const boxes=tmp.layers.filter(text).map(a=>({...place(a),cell:a.cell?place(a.cell):undefined}));
   if(boxes.length){
    // 새 캔버스를 사용하여 수정 전 PNG가 저장 캐시에서 재사용되지 않게 한다.
    const clean=Engine.make(w,h),g=clean.getContext('2d');
    g.drawImage(tmp.layers[0].canvas,0,0);
    if(trans){
     const pixels=g.getImageData(0,0,w,h);
     for(let k=3;k<rgba.length;k+=4)if(rgba[k]<255)pixels.data.set(rgba.subarray(k-3,k+1),k-3);
     g.putImageData(pixels,0,0);
    }
    output[output.length-1]={...layer,canvas:clean};
    output.push(...boxes);added+=boxes.length;
   }
   if(tmp.plan){
    plan.cells.push(...tmp.plan.cells.map(place));plan.pending.push(...tmp.plan.pending.map(place));
    plan.more+=tmp.plan.more||0;
    for(const r of tmp.plan.reads||[])plan.reads.push({...r,cell:r.cell?place(r.cell):undefined});
   }
  }catch{failed++;s.warnings.push('그림 글자 인식 실패 · 원본 유지')}
 }
 s.layers=output;s.plan=plan;s.ocr=checked>0;
 if(failed)s.failed=true;
 if(protectedCount)s.warnings.push('투명 그림 '+protectedCount+'개 원본 유지');
 s.trace.push('그림 '+checked+'개 판독 · 글상자 '+added+'개 추가');
 s.method='원본 개체 보존 · 글상자 '+output.filter(text).length+'개'+(checked?' · 그림에서 '+added+'개 추가':'');
}
window.JiniNative=Object.freeze({process});
})();

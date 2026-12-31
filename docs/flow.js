(()=>{
'use strict';
// 각 노드는 선행 작업이 완료된 뒤에만 실행한다. 실패한 후보는 원본 레이어에 반영하지 않는다.
async function run(nodes,slide){
 const done=new Set();
 while(done.size<nodes.length){
  const next=nodes.find(([key,deps])=>!done.has(key)&&deps.every(d=>done.has(d)));
  if(!next)throw Error('처리 순서를 확인할 수 없습니다.');
  const [key,,when,execute]=next;
  if(when()){
   await execute();
   slide.trace.push(key);
  }
  done.add(key)
 }
}
async function process(target,ref,opts,read){
 const options={status:()=>{},summary:()=>'',...opts};
 const paired=ref&&!ref.flat&&ref.layers.some(l=>l.type==='text'&&l.text?.trim());
 const s={...target,trace:[],warnings:[...(target.warnings||[])],layers:target.layers.map(l=>({...l})),scan:null};
 if(paired){
  const rx=s.w/ref.w,ry=s.h/ref.h;
  s.layers=ref.layers.map(l=>({...l,x:l.x*rx,y:l.y*ry,w:l.w*rx,h:l.h*ry}));
  s.nativeCells=ref.nativeCells?.map(l=>({...l,x:l.x*rx,y:l.y*ry,w:l.w*rx,h:l.h*ry}));
  s.flat=false;s.trace.push('참고본 대응')
 }
 if(options.corner)JiniCorner.clean(s);
 const native=!!options.objects&&(paired||s.layers.length>1||!s.flat&&s.layers.some(l=>l.type!=='background'));
 const flat=()=>!native, split=()=>!options.auto&&flat()&&!!options.objects;
 let m,bg,cells,parts;
 const warn=e=>{s.warnings.push('개체 분리 보류 · '+e.message);s.trace.push('분리 전 이미지 유지')};
 await run([
  ['원본 분석',[],()=>true,()=>{s.method=paired?'참고본 글상자':'원본 글상자';if(s.nativeCells?.length)s.plan={cells:s.nativeCells,pending:[],more:0,reads:[]}}],
  ['기존 개체 보존',['원본 분석'],()=>native,()=>JiniNative.process(s,options,tmp=>read(tmp,{...options,mixed:true}))],
  ['평면 분석',['원본 분석'],flat,()=>read(s,options)],
  ['개체 윤곽 분석',['평면 분석'],split,()=>{
   options.status('표 보호 및 개체 윤곽 분석');
   bg=s.layers[0].canvas;
   try{cells=s.plan?.cells||JiniGrid.plan(bg);m=JiniMasks.plan(bg,cells)}
   catch(e){warn(e)}
  }],
  ['배경 복원',['개체 윤곽 분석'],()=>!!m,()=>{
   options.status('개체 분리 및 배경 복원');
   try{parts=JiniRestore.split(bg,m,cells);parts.photo=!m.plane}catch(e){warn(e)}
   m=null
  }],
  ['재합성 검사',['배경 복원'],()=>!!parts,()=>{
   if(!Number.isFinite(parts.error)||parts.error>2)return warn(Error('재합성 오차 초과'));
   if(!parts.objects.length){s.trace.push('자동 분리할 개체 없음');s.method+=' · 개체 미검출';return}
   s.layers=[{...s.layers[0],canvas:parts.background},...parts.objects.map(l=>({...l,bitmap:true})),...s.layers.slice(1)];
   s.method+=' · 개체 '+parts.objects.length+'개';
   s.trace.push('평균 오차 '+parts.error.toFixed(2));
   if(parts.photo)s.warnings.push('사진 배경 복원 확인')
  }],
  ['자동 개체 탐색',['기존 개체 보존','재합성 검사'],()=>options.auto,()=>AutoObjects.separate(s,options.status)],
  ['레이어 확인',['자동 개체 탐색'],()=>true,()=>{
   if(!s.layers.length||s.layers.some(l=>!l.canvas||![l.x,l.y,l.w,l.h].every(Number.isFinite)||l.w<=0||l.h<=0))throw Error('레이어 좌표 오류')
  }]
 ],s);
 Object.assign(target,s)
}
window.JiniFlow={process};
})();
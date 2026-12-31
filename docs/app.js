(()=>{
'use strict';
const $=id=>document.getElementById(id),{compose,make,error,auto,match}=Engine,board=$('board'),g=board.getContext('2d');
const icons={upload:'M12 16V3M6 9l6-6 6 6M4 14v6h16v-6',help:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2M12 17h.01',lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 15v2',shield:'M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8 11l3 3 5-5',plus:'M5 12h14M12 5v14',play:'M7 4l12 8-12 8Z',folder:'M3 6h7l2 2h9v12H3z',image:'M3 4h18v16H3zM3 17l6-6 4 4 3-3 5 5M15 8h1',download:'M12 3v12M6 9l6 6 6-6M4 15v5h16v-5',undo:'M4 10l5-5M4 10l5 5M4 10h10a6 6 0 0 1 6 6v3',eye:'M2 12Q12 -4 22 12Q12 28 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',off:'M3 3l18 18M3 10l-1 2q5 8 13 7M8 6q8-4 14 6l-3 4',cut:'M9 7a3 3 0 1 0-6 0 3 3 0 0 0 6 0ZM9 17a3 3 0 1 0-6 0 3 3 0 0 0 6 0ZM8 9l12 10M8 15L20 5',paint:'M3 5h14v6H3ZM18 8h3v6H10v7',wand:'M3 18l12-12 3 3L6 21ZM12 9l3 3M5 3v5M2.5 5.5h5M19 14v5M16.5 16.5h5'};
const icon=k=>'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
document.querySelectorAll('[data-ico]').forEach(e=>e.insertAdjacentHTML('afterbegin',icon(e.dataset.ico)));
let slides=[],index=0,pick=-1,refFile,base='',view='result',zoom=1,drag,tool,points=[],timer;
const S=()=>slides[index],L=()=>S()?.layers[pick],frame=()=>new Promise(r=>setTimeout(r,12));
const typ=l=>({background:'배경',object:'그림',panel:'본문 도형',text:l.text?'글상자':'글자 이미지'}[l.type]);
const safe=s=>s.replace(/[\\/:*?"<>|\u0000-\u001f]/g,'_').slice(0,64);
const el=(tag,str='',cls='')=>{let n=document.createElement(tag);n.textContent=str;n.className=cls;return n};
function btn(t,f,cls='ghost'){let n=el('button',t,cls);n.type='button';n.onclick=f;return n}
function msg(t){$('toast').textContent=t;$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,4700)}
function progress(text,n=0){$('status').textContent=text;$('bar').value=n;if(!$('busy').open)$('busy').showModal()}
$('busy').oncancel=e=>e.preventDefault();
async function run(fn){try{await fn()}catch(e){console.error(e);msg(e.message||'작업을 완료하지 못했습니다.')}finally{$('busy').close()}}
function modal(t,html,opts=[]){$('dtitle').textContent=t;$('content').innerHTML=html;$('opts').replaceChildren(...opts.map(([t,f],i)=>btn(t,()=>{$('modal').close();f()},i===opts.length-1?'primary':'ghost')));$('modal').showModal()}
$('help').onclick=()=>modal('사용 방법','<p>파일을 올리고 자동 처리가 끝나면 PPTX 저장을 누르세요. 그림을 추가로 분리하려면 AI 개체 선택에서 박스를 그리거나 점을 찍고 윤곽 찾기를 누르세요. 포함·제외 점으로 다시 찾거나 지우개로 다듬고 개체 추가를 누르세요.</p><p>자동 개체 분리를 켜면 원래의 그림과 글상자를 보존하고 한 장짜리 이미지에서 분리할 수 있는 개체를 찾습니다. 자동 개체 분리를 끄면 배경과 글상자로 정리합니다.</p><p>배경이나 그림을 선택하고 직접 분리에서 윤곽을 따라 세 점 이상 찍으세요. 자동 맞춤을 끄면 지정한 다각형대로 분리됩니다. 개체만 보기에서 윤곽과 글자 잔상을 확인하세요.</p><p>인식 영역에서 표 경계와 누락 후보를 살펴보세요. 배경만 보기에서 잔여 글자를 확인하세요. 누락된 문구는 영역 인식으로 두 모서리를 지정하고 수정합니다. 글자 지우기는 지정한 사각형을 주변 색으로 채웁니다. 실행 취소로 복원할 수 있습니다.</p><p>같은 자료의 분리 참고본을 추가하면 해당 장의 그림과 글상자를 사용합니다. 작은 글자·기울어진 문구·복잡한 차트는 오인식이나 잔상이 있을 수 있습니다.</p>',[['닫기',()=>{}]]);
let readyExport=null;
function home(e){e?.preventDefault();if(!slides.length)return;modal('새 파일을 여시겠어요?','현재 작업은 사라집니다. 필요한 결과를 먼저 저장해 주세요.',[['취소',()=>{}],['새 파일',()=>{slides=[];readyExport=null;setRef();$('editor').hidden=true;$('welcome').hidden=false;$('layers').replaceChildren();$('slides').replaceChildren();$('properties').replaceChildren();tool=null;window.scrollTo(0,0)}]])}
$('home').onclick=$('new').onclick=home;
function setRef(f){refFile=f;$('attach').innerHTML=f?'':icon('plus')+'분리 참고본 추가 <span>(선택)</span>';if(f)$('attach').textContent='참고본  '+f.name+'  ✕'}
$('attach').onclick=()=>refFile?setRef():$('ref').click();$('ref').onchange=e=>{setRef(e.target.files[0]);e.target.value=''};
$('choose').onclick=()=>$('upload').click();$('upload').onchange=e=>{openFiles([...e.target.files]);e.target.value=''};
for(let ev of ['dragover','dragleave','drop'])$('drop').addEventListener(ev,e=>{e.preventDefault();$('drop').classList.toggle('drag',ev==='dragover');if(ev==='drop')openFiles([...e.dataTransfer.files])});
$('sample').onclick=async()=>{await JiniFonts.ready();enter([$('objectsMode').checked?demoSlide():LayerGraph.flatten(demoSlide())],'지니의 프레젠테이션')};
$('trial').onclick=async e=>{
 const b=e.currentTarget,label=b.textContent;
 b.disabled=true;b.textContent='예제 불러오는 중…';
 try{
  const pages=['활동별 인원','분기별 실적','과정별 신청'].map((title,i)=>{
   const w=1280,h=720,canvas=Engine.make(w,h),g=canvas.getContext('2d');
   const dark=i===2;
   g.fillStyle=dark?'#15263d':'#ffffff';g.fillRect(0,0,w,h);
   g.fillStyle=dark?'#fff':'#162b43';g.textAlign='center';g.textBaseline='middle';
   g.font='bold 48px sans-serif';g.fillText(title,640,72);
   const labels=[['독서','체험','토론'],['1분기','2분기','3분기'],['기초','중급','심화']][i];
   const rows=[['구분','목표','결과'],...labels.map((v,j)=>[v,100+20*j,93+i*7+21*j])];
   rows.forEach((row,y)=>row.forEach((value,x)=>{
    const a=100+x*360,b=140+y*126;
    if(!y){g.fillStyle=dark?'#334c6e':'#deebff';g.fillRect(a,b,360,126)}
    g.strokeStyle=dark?'#adcbeb':'#536989';g.lineWidth=i===1?1:2;g.strokeRect(a,b,360,126);
    g.font=(y?'':'bold ')+'34px sans-serif';g.fillStyle=dark?'#fff':'#162b43';g.fillText(value,a+180,b+63)
   }));
   return {w,h,layers:[{type:'background',name:'표',canvas,x:0,y:0,w,h}]}
  });
  const f=new File([await Office.write(pages)],'표 예제.pptx');
  $('ocr').checked=true;
  load(f,null);
 }catch{msg('표 예제를 불러오지 못했습니다. 인터넷 연결을 확인하거나 PPTX 파일을 직접 선택해 주세요.')}
 finally{b.disabled=false;b.textContent=label}
};
function openFiles(files){
 if(!files.length)return;
 if(files.length>2||files.some(f=>!f.name.toLowerCase().endsWith('.pptx')))return msg('PPTX 원본 한 개와 선택 사항인 참고본 한 개까지 열 수 있습니다.');
 if(files.length===2){
  if(/편집|layer|분리/i.test(files[0].name))files.reverse();
  modal('원본 파일을 선택하세요','다른 한 파일은 분리 참고본으로 사용합니다.');
  for(const f of files)$('content').append(btn(f.name,()=>{$('modal').close();load(f,files.find(x=>x!==f))}));return;
 }
 load(files[0],refFile);
}
function load(f,ref){run(async()=>{
 progress('슬라이드를 이미지로 변환하는 중');await frame();
 let src=await Office.read(f,(n,m)=>progress('원본 변환  '+n+' / '+m,.2*n/m));
 let guide=ref?await Office.read(ref,(n,m)=>progress('참고본 분석  '+n+' / '+m,.2+.17*n/m)):null;
 if(guide&&guide.length!==src.length){
  if(guide.length!==1)throw Error('참고본은 원본과 같은 장수 또는 교정한 한 장을 선택하세요.');
  const small=s=>{let c=make(128,72);c.getContext('2d').drawImage(s.original,0,0,128,72);return c};
  let target=small(guide[0]),scores=src.map(s=>error(small(s),target)),best=Math.min(...scores);
  if(best>32)throw Error('참고본과 비슷한 슬라이드를 찾지 못했습니다.');
  guide=Object.assign([],{[scores.indexOf(best)]:guide[0]});
 }
 AutoObjects.reset();let failure='',failed=[];
 try{for(let [i,s] of src.entries()){
  const status=(a='')=>progress('레이어 분리  '+(i+1)+' / '+src.length+' '+a,.37+.53*i/src.length);
  status();await frame();s.method='원본 개체';
  let ref=guide?.[i];
  if(ref){
   const thumb=v=>{let c=make(128,72);c.getContext('2d').drawImage(v.original,0,0,128,72);return c};
   if(error(thumb(ref),thumb(s))>32){ref=null;s.warnings=[...(s.warnings||[]),'참고본 불일치'];s.mismatch=true}
  }
  const snapshot={...s,layers:s.layers.map(l=>({...l}))};
  try{
   await LayerGraph.process(s,ref,{status,auto:$('objectsMode').checked,ai:$('ai100').checked,corner:$('corner').checked,objects:$('objectsMode').checked,ocr:$('ocr').checked,mixed:$('mixed').checked,summary});
  }catch(e){src[i]=s=snapshot;failure=e.message||'인식 실패';failed.push(i+1);s.method='분리 실패 · 원본 유지';s.failed=true}
  if(guide)guide[i]=null;
 }}finally{AutoObjects.stop();await JiniOCR.stop();window.JiniVision?.stop()}
 let prepared=null,prepareError='';
 try{
  progress('PPTX 생성 및 검사 중',.9);await frame();
  prepared=await LayerGraph.write(src,(n,m)=>progress('PPTX 생성 및 검사  '+n+' / '+m,.9+.1*n/m));
 }catch(e){prepareError=e.message||'저장 파일 생성 실패'}
 enter(src,f.name.replace(/\.pptx$/i,''));
 readyExport=prepared;
 if(prepareError)msg('저장 준비 실패 · '+prepareError+' · PPTX 저장으로 재시도하세요.');
 else if(failure)msg('원본 유지 · '+failed.join(', ')+'장 · '+failure);
})}
function summary(s){let n=s.layers.filter(l=>l.type==='text'&&l.text).length;return n?'글상자 '+n+'개 · 인식 결과 확인 필요':'글자 미인식 · 이미지 확인 필요'}
function enter(src,title){readyExport=null;
 slides=src;base=title;$('name').textContent=title+'.pptx';$('welcome').hidden=true;$('editor').hidden=false;
 $('count').textContent=src.length;$('slides').replaceChildren();
 for(let [i,s] of slides.entries()){
 s.history=[];s.initial=s.layers.map(l=>({...l}));let thumb=make(232,Math.round(232*s.h/s.w));thumb.getContext('2d').drawImage(s.original,0,0,thumb.width,thumb.height);
 let b=btn(''+(i+1),()=>select(i),'');b.prepend(thumb);$('slides').append(b);
 }
 view='result';select(0);window.scrollTo(0,0);
 const save=$('save');
 save.classList.remove('save-ready');
 if(!src.some(s=>s.failed)){
  void save.offsetWidth;
  save.classList.add('save-ready');
 }
 if(src.some(s=>s.warnings?.length))msg('확인이 필요한 슬라이드가 있습니다. 전체 검수에서 안내를 확인하세요.');
}
function select(i){index=i;zoom=1;pick=-1;tool=null;points=[];drag=null;[...$('slides').children].forEach((b,k)=>b.classList.toggle('active',k===i));refresh()}
function remember(){readyExport=null;let s=S();s.scan=null;s.history.push({layers:s.layers.map(l=>({...l})),plan:s.plan,method:s.method,ocr:s.ocr,failed:s.failed,trace:s.trace,warnings:s.warnings});if(s.history.length>15)s.history.shift()}
$('undo').onclick=()=>{if(S().history.length){readyExport=null;S().scan=null;Object.assign(S(),S().history.pop());pick=-1;tool=null;refresh()}};
function fit(){if(!S())return;let stage=$('wrap').parentNode,w=Math.min(stage.clientWidth-48,(stage.clientHeight-48)*S().w/S().h);$('wrap').style.width=Math.max(80,w*zoom)+'px';$('zoom').textContent=Math.round(100*zoom)+'%'}
new ResizeObserver(fit).observe($('wrap').parentNode);
$('in').onclick=()=>{zoom=Math.min(5,zoom+.25);fit()};$('out').onclick=()=>{zoom=Math.max(.5,zoom-.25);fit()};
const viewLabels={result:'분리 결과',orig:'원본',bg:'배경만',objects:'개체만',plan:'인식 영역',textOnly:'글상자만'};
const includeObjects=()=> $('objectsMode').checked||slides.some(s=>s.layers.some(l=>['panel','object'].includes(l.type)));
const reviewModes=first=>includeObjects()?[first,'bg','objects','textOnly']:[first,'bg','textOnly'];
const reviewMode=mode=>['objects','textOnly','residual'].includes(mode);
function viewLayers(s,mode){
 return s.layers.filter(l=>mode==='objects'?['object','panel'].includes(l.type):mode==='textOnly'?l.type==='text'&&l.text?.trim():mode==='residual'?l.type==='text'&&!l.text?.trim():mode==='bg'?l.type==='background':!l.hidden)
}
const hasArea=b=>b&&Number.isFinite(b.x+b.y+b.w+b.h)&&b.w>0&&b.h>0;
const residualAreas=s=>[...(s.plan?.residue||[]),...(s.scan||[])].filter(hasArea);
const needsArea=s=>s.plan?.pending?.length||residualAreas(s).length;
function renderView(s,mode,ctx,matte){
 ctx.clearRect(0,0,s.w,s.h);
 if(mode==='plan'){
  ctx.drawImage(s.original,0,0);
  const outline=(b,color)=>{ctx.fillStyle=color+'15';ctx.strokeStyle=color;ctx.lineWidth=Math.max(1.5,s.w/800);ctx.fillRect(b.x,b.y,b.w,b.h);ctx.strokeRect(b.x,b.y,b.w,b.h)};
  for(const b of s.plan?.cells||[])outline(b,'#2169ed');
  for(const b of s.layers)if(b.type==='text')outline(b,b.needsReview?'#e18200':'#078753');
  for(const b of s.plan?.pending||[])if(hasArea(b))outline(b,'#dc2929');
  ctx.save();ctx.setLineDash([7,3]);
  for(const b of residualAreas(s))outline(b,'#9a16c9');
  ctx.restore();
  return
 }
 if(mode==='orig'){ctx.drawImage(s.original,0,0);return}
 if(reviewMode(mode)&&matte){ctx.fillStyle=matte;ctx.fillRect(0,0,s.w,s.h)}
 for(const l of viewLayers(s,mode))ctx.drawImage(l.canvas,l.x,l.y,l.w,l.h)
}
function viewPNG(s,mode,matte){
 const c=make(s.w,s.h);renderView(s,mode,c.getContext('2d'),matte);return c
}
$('matte').onchange=()=>draw();
function draw(){
 let s=S();if(!s)return;if(board.width!==s.w||board.height!==s.h){board.width=s.w;board.height=s.h}
 renderView(s,view,g,$('matte').value);
 let l=L(),k=s.w/Math.max(150,board.clientWidth);
 if(view==='result'&&l&&!l.hidden){
  g.save();g.lineWidth=1.6*k;g.strokeStyle='#8050ff';g.setLineDash([6*k,4*k]);g.strokeRect(l.x,l.y,l.w,l.h);g.setLineDash([]);
  if(tool&&tool!=='split'&&points.length===2){g.fillStyle='#7966ff33';g.fillRect(points[0].x,points[0].y,points[1].x-points[0].x,points[1].y-points[0].y)}if(tool&&points.length){g.beginPath();for(let p of points)g.lineTo(p.x,p.y);g.closePath();g.fillStyle='#7966ff33';g.fill();g.stroke();for(let p of points){g.beginPath();g.arc(p.x,p.y,3*k,0,7);g.fillStyle='#fff';g.fill();g.stroke()}}
  g.restore()
 }
}
function refresh(){
 let s=S();if(!s)return;
 for(const id in viewLabels){$(id).classList.toggle('active',id===view);$(id).setAttribute('aria-pressed',String(id===view))}
 $('matteLabel').hidden=!reviewMode(view);
 $('viewStat').textContent=view==='plan'?'표 '+(s.plan?.cells?.length||0)+'칸 · 미인식 '+(s.plan?.pending?.length||0)+' · 잔여 '+residualAreas(s).length:view==='orig'?'원본 보존':view==='result'?'표시 '+viewLayers(s,view).length+'개':(view==='residual'?'후보 ':'전체 ')+viewLayers(s,view).length+'개';
 board.setAttribute('aria-label',(index+1)+'장 '+viewLabels[view]);
 $('undo').disabled=!s.history.length;$('cutTools').hidden=!tool;$('edgeChoice').hidden=tool!=='split';document.querySelector('.bottom').hidden=!!tool;
 $('num').textContent=s.layers.length;$('layers').replaceChildren();
 for(let i=s.layers.length-1;i>=0;i--){
  const l=s.layers[i],row=el('div','','row'+(i===pick?' active':'')+(l.hidden?' off':'')),b=btn('',()=>{points=[];pick=i;view='result';tool=null;refresh()},'');
  let c=make(92,68),k=Math.min(92/l.canvas.width,68/l.canvas.height);c.className='small';c.getContext('2d').drawImage(l.canvas,(92-l.canvas.width*k)/2,(68-l.canvas.height*k)/2,l.canvas.width*k,l.canvas.height*k);
  b.append(c,el('span',l.type==='background'?'배경':(l.needsReview?'⚠ ':'')+typ(l)+' · '+l.name));b.title=l.name;
  let eye=btn('',()=>{remember();l.hidden=!l.hidden;view='result';tool=null;refresh()},'icon');eye.innerHTML=icon(l.hidden?'off':'eye');eye.title=l.hidden?'표시':'숨기기';row.append(b);if(l.type!=='background')row.append(eye);$('layers').append(row);
 }
 props();fit();draw();info();
}
function info(){let s=S(),err=error(s.original,compose(s));$('info').textContent=s.w+' × '+s.h+' px　·　'+(s.method||'예제')+'　·　원본 대비 평균 색 차이 '+err.toFixed(2)+' / 255'+(s.warnings?.length?'　·　'+[...new Set(s.warnings)].join(', '):'')}
for(const id in viewLabels)$(id).onclick=()=>{view=id;pick=-1;tool=null;drag=null;points=[];refresh()};
$('show').onclick=()=>{remember();S().layers.forEach(l=>l.hidden=false);view='result';refresh()};
function pos(e){let r=board.getBoundingClientRect();return {x:Math.round((e.clientX-r.left)*board.width/r.width),y:Math.round((e.clientY-r.top)*board.height/r.height)}}
board.onpointerdown=e=>{
 if(view!=='result')return;let p=pos(e),s=S();
 if(tool){let l=L();if(tool!=='split'&&points.length>=2)points=[];if(p.x<l.x||p.x>l.x+l.w||p.y<l.y||p.y>l.y+l.h)return msg('선택한 레이어 안쪽을 찍어 주세요.');points.push(p);draw();return}
 pick=s.layers.findLastIndex(l=>!l.hidden&&l.type!=='background'&&p.x>=l.x&&p.x<l.x+l.w&&p.y>=l.y&&p.y<l.y+l.h&&l.canvas.getContext('2d').getImageData(Math.floor((p.x-l.x)*l.canvas.width/l.w),Math.floor((p.y-l.y)*l.canvas.height/l.h),1,1).data[3]>20);
 if(L()){drag={p,x:L().x,y:L().y};board.setPointerCapture(e.pointerId)}
 refresh();$('layers').querySelector('.active')?.scrollIntoView({block:'nearest'})
};
board.onpointermove=e=>{if(!drag||!L())return;let p=pos(e),l=L();if(!drag.saved){remember();drag.saved=true}l.x=Math.max(-l.w+4,Math.min(S().w-4,drag.x+p.x-drag.p.x));l.y=Math.max(-l.h+4,Math.min(S().h-4,drag.y+p.y-drag.p.y));draw()};
board.onpointerup=board.onpointercancel=()=>{if(drag){drag=null;refresh()}};
function props(){
 let l=L(),p=$('properties');p.replaceChildren();
 if(!l&&view==='plan'){p.textContent='파랑은 표 칸, 초록은 글상자, 주황은 교정 권장, 빨강은 미인식 후보, 보라색 점선은 잔여 의심 영역입니다. 배경이나 개체에서 영역 인식으로 교정하세요.';return}
 if(!l){p.textContent=reviewMode(view)?(view==='residual'?'인식하지 못한 글자 후보입니다. 배경과 그림 속에 남은 문구도 확인하세요. ':'')+'검수 보기에는 숨긴 레이어도 표시됩니다. 목록에서 선택하면 편집할 수 있습니다.':'레이어를 선택해 이동하거나 크기를 조정하세요.';return}
 p.append(el('b',typ(l)+'　'+l.w+' × '+l.h+' px'));
 if(l.type!=='background'){
 let range=el('input'),lab=el('label');range.type='range';range.min=20;range.max=200;range.value=Math.round(100*l.w/(l.baseW||l.w));let label=el('span','크기 '+range.value+'%');lab.append(label,range);p.append(lab);
 let started=false;range.oninput=()=>{if(!started){remember();started=true}l.baseW??=l.w;l.baseH??=l.h;let w=Math.max(1,Math.round(l.baseW*range.value/100)),h=Math.max(1,Math.round(l.baseH*range.value/100));l.x+=Math.round((l.w-w)/2);l.y+=Math.round((l.h-h)/2);l.w=w;l.h=h;label.textContent='크기 '+range.value+'%';draw()};range.onchange=refresh;
 let row=el('div','','actions');for(let [name,d] of [['앞으로',1],['뒤로',-1]]){
 let b=btn(name,()=>{remember();let a=S().layers;a.splice(pick,1);pick+=d;a.splice(pick,0,l);refresh()});b.disabled=pick+d>=S().layers.length||pick+d<1;row.append(b)}p.append(row);
 }
 let r=el('div','','actions');if(l.arcLine)r.append(btn('원형 문구 전체 수정',()=>editArc(l)));if(l.type==='text')r.append(btn('글자 바꾸기',()=>edit(l)),btn('글상자 삭제',()=>{remember();S().layers.splice(pick,1);pick=-1;refresh()}));
 if(!l.hidden&&l.type==='text')r.append(btn('다시 읽기',()=>run(()=>readArea(l,false))));
 if(!l.hidden&&l.type!=='panel'&&!l.text)r.append(btn('영역 OCR',()=>region(l)));
 r.append(btn('PNG 저장',()=>savePNG(l.canvas,safe(l.name)+'.png')));p.append(r)
}
function region(l){
 view='result';tool='ocr';points=[];$('cutGuide').textContent='글자 영역의 왼쪽 위와 오른쪽 아래를 찍으세요.';refresh()
}
async function readArea(l,partial){
 const s=S(),target=pick;
 let x=partial?Math.min(...points.map(p=>p.x)):l.x,y=partial?Math.min(...points.map(p=>p.y)):l.y;
 let w=partial?Math.abs(points[0].x-points[1].x):l.w,h=partial?Math.abs(points[0].y-points[1].y):l.h;
 if(w<4||h<4)throw Error('영역을 조금 더 크게 잡아주세요.');
 let scale=Math.min(3,1900/w,1100/h),c=make(Math.round(w*scale)+36,Math.round(h*scale)+36),g=c.getContext('2d');
 g.fillStyle='white';g.fillRect(0,0,c.width,c.height);
 // Re-read background selections from the original even after an incomplete mask.
 const fromLayer=partial&&l.type!=='background';
 const src=fromLayer?make(s.w,s.h):s.original;
 if(fromLayer)src.getContext('2d').drawImage(l.canvas,l.x,l.y,l.w,l.h);
 g.drawImage(src,x,y,w,h,18,18,c.width-36,c.height-36);
 let rows;
 try{rows=await JiniOCR.recognize(c,m=>progress(m),true)}catch{rows=[]}finally{await JiniOCR.stop();window.JiniVision?.stop()}
 const ink=Precise.style(src.getContext('2d').getImageData(0,0,s.w,s.h).data,s.w,s.h,{x:Math.max(0,Math.floor(x)),y:Math.max(0,Math.floor(y)),w:Math.ceil(w),h:Math.ceil(h),text:'글'});
 modal('글자 확인','<p>원문과 대조해 수정하세요. 줄바꿈을 유지한 채 한 글상자로 묶습니다.</p><textarea rows="5" id="readTxt" style="width:100%"></textarea>',[['취소',()=>{}],['글상자 적용',()=>{
  const text=$('readTxt').value.trim();if(!text)return msg('글자가 없어 기존 내용을 유지합니다.');
  const lines=text.split('\n'),lh=h/lines.length,parts=lines.map((str,j)=>Precise.textLayer({text:str,x,y:y+j*lh,w,h:lh,size:lh*.92,color:ink.color,weight:ink.weight}));
  let out=make(Math.ceil(w*2),Math.ceil(h*2)),q=out.getContext('2d');
  for(let j=0;j<parts.length;j++)q.drawImage(parts[j].canvas,0,2*j*lh,w*2,2*lh);
  let u={type:'text',name:text.slice(0,32),text,canvas:out,x,y,w,h,format:{size:Math.min(...parts.map(b=>b.format.size)),family:'JiniSans',color:ink.color,weight:ink.weight,lineHeight:lh,baseW:w,baseH:h}};
  remember();
  if(!partial)s.layers[target]={...u,cell:l.cell};
  else{
   let a=l.canvas.width/l.w,b=l.canvas.height/l.h;
   l.canvas=JiniInk.erase(l.canvas,[{x:(x-l.x)*a,y:(y-l.y)*b,w:w*a,h:h*b,manual:true}]);
   s.layers=s.layers.filter(v=>v.type!=='text'||v.x+v.w/2<x||v.x+v.w/2>x+w||v.y+v.h/2<y||v.y+v.h/2>y+h);if(s.plan){
    const inside=b=>b.x+b.w/2>=x&&b.x+b.w/2<=x+w&&b.y+b.h/2>=y&&b.y+b.h/2<=y+h;
    s.plan={...s.plan,pending:(s.plan.pending||[]).filter(b=>!inside(b)),residue:(s.plan.residue||[]).filter(b=>!inside(b))};
    u.cell=s.plan.cells?.find(b=>x+w/2>=b.x&&x+w/2<=b.x+b.w&&y+h/2>=b.y&&y+h/2<=b.y+b.h)
   }
   pick=s.layers.push(u)-1
  }
  tool=null;points=[];view='result';refresh()
 }]]);
 $('readTxt').value=(rows.map(r=>r.text).join('\n')||(!partial?l.text:''));$('readTxt').focus()
}
function editArc(l){
 const s=S(),line=l.arcLine;
 modal('원형 문구 전체 수정','<p>원문과 대조해 한 줄 전체를 교정하세요. 적용하면 원래 곡선에 맞춰 회전 글상자로 다시 배치합니다.</p><textarea id="arcText" rows="4" style="width:100%"></textarea>',[['취소',()=>{}],['원호에 적용',()=>{
  const text=$('arcText').value.replace(/[\r\n]+/g,' ').trim();
  if(!text)return msg('문구를 입력하세요.');
  const boxes=JiniArc.layout({...line,text,confidence:100}).boxes;
  if(!boxes.length)return;
  remember();pick=s.layers.findIndex(a=>a.arcLine===line);
  s.layers=s.layers.filter(a=>a.arcLine!==line);
  s.layers.splice(pick,0,...boxes.map(a=>({...a,needsReview:false})));
  view='result';refresh()
 }]]);
 $('arcText').value=line.text;$('arcText').focus()
}
function edit(l){
 modal('글자 바꾸기','<textarea id="txt" rows="3" placeholder="새 문구를 입력하세요"></textarea><select id="face"><option value="JiniSans">본고딕</option><option value="JiniSerif">본명조</option></select><p>색상 <input type="color" id="col" value="#202039">　굵기 <input type="range" min="300" max="900" value="650" id="bold"></p>PowerPoint 글상자로 저장합니다. ',[['취소',()=>{}],['교체',()=>{
 const t=$('txt').value.trim();if(!t)return msg('문구를 입력하세요.');
 const angle=l.format?.rotation??l.native?.box?.rotation??0;let c=make(l.w*2,l.h*2),q=c.getContext('2d'),family=$('face').value,weight=+$('bold').value,px=JiniFonts.fit(q,t,l.tiltBox?c.width*l.tiltBox.w/l.tiltBox.ww:c.width,l.tiltBox?c.height*l.tiltBox.h/l.tiltBox.hh:c.height,{family,weight,scale:.97});
 q.font=weight+' '+px+'px '+family;q.textAlign='center';q.textBaseline='middle';q.fillStyle=$('col').value;
 q.translate(c.width/2,c.height/2);q.rotate(angle*Math.PI/180);q.translate(-c.width/2,-c.height/2);let lines=t.split('\n');lines.forEach((line,i)=>q.fillText(line,c.width/2,c.height/2+(i-(lines.length-1)/2)*1.2*px,c.width));
 remember();if(l.arcLine){
  const same=S().layers.filter(a=>a.arcLine===l.arcLine),parts=same.map(a=>a===l?t:a.text);
  const updated={...l.arcLine,text:parts.join(' ')};
  same.forEach(a=>a.arcLine=updated)
 }
 l.canvas=c;l.name=t.slice(0,36);l.text=t;l.format={rotation:angle,family,weight,color:$('col').value,size:px/2,baseW:l.tiltBox?l.w*l.tiltBox.w/l.tiltBox.ww:l.w,baseH:l.tiltBox?l.h*l.tiltBox.h/l.tiltBox.hh:l.h};delete l.native;l.needsReview=false;refresh()
 }]]);$('txt').value=l.text||'';const nativeRun=l.native?.paragraphs?.flatMap(p=>p.runs).find(r=>r?.text);if(nativeRun){$('col').value=nativeRun.color||'#202039';$('bold').value=nativeRun.weight||500}if(l.format){$('col').value=l.format.color;$('bold').value=l.format.weight;$('face').value=l.format.family}$('txt').focus()
}
$('rerun').onclick=()=>modal('현재 장 추가 인식','편집한 글상자는 유지하고 배경에 남은 글자를 다시 찾습니다.',[['취소',()=>{}],['인식',()=>run(async()=>{
 const s=S(),copy={...s,flat:false,trace:[...(s.trace||[])],warnings:[...(s.warnings||[])],layers:s.layers.map(l=>({...l}))};try{
 await LayerGraph.process(copy,null,{objects:$('objectsMode').checked||s.layers.some(l=>l.type==='object'||l.type==='panel'),rerun:true,ocr:true,mixed:true,summary,status:m=>progress(m)});
 if(copy.layers.filter(l=>l.type==='text'&&l.text).length<=s.layers.filter(l=>l.type==='text'&&l.text).length)return msg('추가로 인식한 글자가 없습니다. 영역 인식을 사용하세요.');
 remember();s.layers=copy.layers;s.plan=copy.plan;s.method=copy.method;s.warnings=copy.warnings;s.trace=copy.trace;s.ocr=true;s.failed=false;pick=-1;view='result';tool=null;refresh()
 }finally{JiniOCR.stop()}
})]]);
function target(mode){
 if(!L()||L().hidden||!['object','background'].includes(L().type))pick=0;view='result';points=[];tool=mode;
 if(L().hidden){remember();L().hidden=false}
 $('cutGuide').textContent=mode==='split'?(L().type==='background'?'배경':'선택한 그림')+'에서 개체 둘레에 세 점 이상 찍으세요.':(mode==='erase'?'지울':'읽을')+' 영역의 왼쪽 위와 오른쪽 아래를 찍으세요.';refresh()
}
$('samOpen').onclick=()=>{
   const s=S(),i=L()?.type==='object'&&!L().hidden?pick:0,l=s.layers[i];
   openStudio(l,cut=>{
    const z=cut.layer,sx=l.canvas.width/l.w,sy=l.canvas.height/l.h;
    Object.assign(z,{x:l.x+z.x/sx,y:l.y+z.y/sy,w:z.w/sx,h:z.h/sy,name:'AI 개체 '+(1+s.layers.filter(v=>v.type==='object').length)});
    remember();l.canvas=cut.canvas;s.layers.splice(i+1,0,z);
    pick=-1;view='result';tool=null;points=[];s.trace=[...(s.trace||[]),'AI 개체 분리'];refresh();
    msg('개체를 추가했습니다. 그림 레이어를 선택하면 PNG로 저장할 수 있습니다.')
   })
  };
$('split').onclick=()=>target('split');$('clean').onclick=()=>target('erase');$('cut').onclick=()=>target('ocr');
$('back').onclick=()=>{points.pop();draw()};$('cancel').onclick=()=>{tool=null;refresh()};
$('apply').onclick=()=>run(async()=>{
 if(tool==='split'){
  const l=L(),sx=l.canvas.width/l.w,sy=l.canvas.height/l.h;
  const poly=points.map(p=>({x:(p.x-l.x)*sx,y:(p.y-l.y)*sy}));
  const cut=JiniCut(l.canvas,poly,$('snap').checked?'smart':'polygon'),z=cut.layer;
  Object.assign(z,{x:l.x+z.x/sx,y:l.y+z.y/sy,w:z.w/sx,h:z.h/sy});
  remember();l.canvas=cut.canvas;S().layers.splice(++pick,0,z);S().trace=[...(S().trace||[]),'개체 수동 분리'];
  points=[];tool=null;view='result';refresh();return
 }
 if(points.length!==2)throw Error('사각형의 두 모서리를 지정해 주세요.');
 if(tool==='ocr')return readArea(L(),true);
 const [a,b]=points,x=Math.min(a.x,b.x),y=Math.min(a.y,b.y),w=Math.abs(a.x-b.x),h=Math.abs(a.y-b.y);
 if(w<2||h<2)throw Error('지울 영역을 조금 더 크게 지정하세요.');
 const l=L(),sx=l.canvas.width/l.w,sy=l.canvas.height/l.h;remember();l.canvas=Precise.cleanBase(l.canvas,[],[{x:(x-l.x)*sx,y:(y-l.y)*sy,w:w*sx,h:h*sy,pad:0}]).canvas;points=[];tool=null;pick=-1;view=l.type==='background'?'bg':'objects';refresh()
});
function download(b,n){let a=el('a');a.href=URL.createObjectURL(b);a.download=n;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),60000)}
const png=c=>new Promise((ok,no)=>c.toBlob(b=>b?ok(b):no(Error('PNG를 생성할 수 없습니다.')),'image/png'));
async function savePNG(c,n){download(await png(c),n)}
function auditSlides(){
 return slides.map((s,i)=>{
  const live=s.layers.filter(l=>!l.hidden),txt=live.filter(l=>l.type==='text'&&l.text?.trim()).length;
  const images=live.filter(l=>l.type==='object').length,panels=live.filter(l=>l.type==='panel').length;
  let notes=[];
  if(s.plan?.cells?.length)notes.push('표 '+s.plan.cells.length+'칸 · 셀 글상자 '+live.filter(l=>l.cell).length+'개');
  if(s.plan?.pending?.length)notes.push('미인식 의심 '+s.plan.pending.length+'곳');
  if(s.plan?.residue?.length)notes.push('잔여 의심 '+s.plan.residue.length+'곳');
  if(Number.isFinite(s.plan?.verifiedCount))notes.push('교정본 '+s.plan.verifiedCount+'행');
  if(s.plan?.more)notes.push('추가 인식 '+s.plan.more+'개');
  if(s.mismatch)notes.push('참고본 불일치 · 적용 제외');if(s.failed)notes.push('처리 실패 · 원본 유지');
  if(s.estimated)notes.push('평면 이미지 추정 · 윤곽 확인');
  if(s.scan?.length){
   const marks=s.scan.filter(hasArea);
   if(marks.length)notes.push('추가 검사 후보 '+marks.length+'건 '+marks.slice(0,3).map(r=>r.label+' 「'+r.text.slice(0,20)+'」').join(', '));
   if(marks.length<s.scan.length)notes.push('잔여 검사 실패 · 재검사 필요')
  }
  if(live.some(l=>l.needsReview))notes.push('인식 확인 필요');else if(s.ocr)notes.push('자동 인식 검토');if(!txt)notes.push('글상자 없음');
  if(!live.some(l=>l.type==='background'))notes.push('배경 숨김');
  if(live.some(l=>l.type==='text'&&!l.text))notes.push('이미지 글자 남음');
  if(s.warnings?.length)notes.push(...new Set(s.warnings));
  return {i,txt,images,panels,warn:notes.join(' · ')}
 })
}
function reviewSlides(){
 const list=auditSlides(),bad=list.filter(l=>l.warn);
 
 modal('전체 '+list.length+'장 검수','<p>글상자 생성 <b>'+list.filter(l=>l.txt).length+' / '+list.length+'장</b> · 확인 필요 '+bad.length+'장</p><p>글상자 수만으로 누락 여부를 알 수 없습니다. 의심 영역이 있는 장을 선택하면 원본 위에 해당 위치가 표시됩니다.</p><div id="auditList" style="max-height:45vh;overflow:auto"></div>',[['닫기',()=>{}],[bad.length?'현재 상태로 저장':'PPTX 저장',exportPpt]]);
 const area=$('auditList');
 area.before(btn(includeObjects()?'배경·개체 잔여 글자 검사':'배경 잔여 글자 검사',()=>{
  $('modal').close();run(async()=>{await LayerGraph.inspect(slides,viewPNG,progress);$('busy').close();reviewSlides()})
 }),btn('현재 장 검수용 PPTX',()=>{
  $('modal').close();run(async()=>{
   const s=S();progress('검수 화면 저장 중');
   const pages=reviewModes('result').map(m=>({...s,layers:viewLayers(s,m).map(l=>({...l,hidden:false}))}));
   const file=await LayerGraph.write(pages,(n,m)=>progress('검수용 PPTX 생성 중',n/m));
   download(file,safe(base)+'_'+(index+1)+'_검수.pptx')
  })
 }));
 area.before(el('p','추가 잔여 검사 '+slides.filter(s=>s.scan?.every(hasArea)).length+' / '+slides.length+'장 · 자동 검사가 놓친 글자가 있을 수 있습니다. 검수용 PPTX는 숨긴 개체도 포함합니다.'));
 for(let item of list){
  const slide=slides[item.i],inspect=needsArea(slide);
  let button=btn((item.i+1)+'장　개체 '+(item.images+item.panels)+' · 글상자 '+item.txt+(item.warn?'　'+item.warn:''),()=>{$('modal').close();view=inspect?'plan':'result';select(item.i)});
  button.style.cssText='display:block;text-align:left;width:100%;height:auto;white-space:normal;line-height:1.6;padding:8px;color:'+(item.warn?'#a63d14':'#272445');
  if(inspect)button.append(el('strong','인식 영역 보기 ›'));
  button.append(el('small','　'+(slide.method||'예제')+(slide.scan&&!slide.scan.length?' · 추가 검사에서 미검출':'')));
  button.title=(slide.trace||[]).join(' → ');
  $('auditList').append(button)
 }
}
$('review').onclick=()=>reviewSlides();
$('save').onclick=()=>exportPpt();
const exportPpt=()=>run(async()=>{
 if(slides.some(s=>s.layers.every(l=>l.hidden)))throw Error('레이어가 모두 숨겨진 슬라이드가 있습니다.');
 let file=readyExport;if(!file){progress('PPTX 생성 중');await frame();file=await LayerGraph.write(slides,(n,m)=>progress('PPTX 저장  '+n+' / '+m,n/m));readyExport=file} $('save').classList.remove('save-ready');download(file,safe(base)+(includeObjects()?'_개체스튜디오.pptx':'_텍스트분리.pptx'))
});
async function zipViews(list,modes,matte){
 const zip=new JSZip();let n=0;
 progress('검수 이미지 저장 중');await frame();
 for(const s of list)for(const mode of modes){
  const num=String(slides.indexOf(s)+1).padStart(3,'0');
  zip.file(num+'_'+viewLabels[mode]+'.png',await png(viewPNG(s,mode,matte)));
  progress('검수 이미지 저장 중',++n/(list.length*modes.length))
 }
 download(await zip.generateAsync({type:'blob'}),safe(base)+'_'+(list.length===1?String(slides.indexOf(list[0])+1)+'_':'')+(modes.length===1?viewLabels[modes[0]]:'검수')+'.zip')
}
$('png').onclick=()=>{
 const mode=view,matte=$('matte').value,name=viewLabels[mode];
 modal('PNG 저장','<p>현재 보기와 검수 묶음은 선택선 없이 저장됩니다. 개체와 글상자 검수 바탕은 '+$('matte').selectedOptions[0].textContent+'입니다.</p>');
 let options=[
  ['이 장 · '+name+' PNG',()=>savePNG(viewPNG(S(),mode,matte),safe(base)+'_'+(index+1)+'_'+name+'.png')],
  ['모든 장 · '+name+' ZIP',()=>zipViews(slides,[mode],matte)],
  ['이 장 · 검수 '+reviewModes('orig').length+'종 ZIP',()=>zipViews([S()],reviewModes('orig'),matte)],
  ['이 장 · 개별 레이어 ZIP',()=>zipPNG([S()],true)],
  ['모든 장 · 개별 레이어 ZIP',()=>zipPNG(slides,true)]
 ];
 if(mode!=='orig')options.push(['모든 장 · 원본 ZIP',()=>zipPNG(slides,false)]);
 for(const [t,f] of options)$('content').append(btn(t,()=>{$('modal').close();run(f)}))
};
async function zipPNG(list,objects){
 let zip=new JSZip();progress('PNG 묶음 생성 중');await frame();
 for(let s of list){let folder=String(slides.indexOf(s)+1).padStart(3,'0');if(objects){for(let [j,l] of s.layers.entries())zip.file(folder+'/'+String(j).padStart(3,'0')+'_'+typ(l)+'_'+safe(l.name)+'.png',await png(l.canvas))}else zip.file(folder+'.png',await png(s.original));progress('PNG 묶음 생성 중',(list.indexOf(s)+1)/list.length)}
 download(await zip.generateAsync({type:'blob'}),safe(base)+(objects?'_레이어':'_슬라이드')+'.zip')
}
document.addEventListener('keydown',e=>{if(!S()||document.querySelector('dialog[open]'))return;
 if(e.key==='Escape'){tool=null;pick=-1;refresh()}
 if(e.ctrlKey&&e.key==='z'){e.preventDefault();$('undo').click()}
 if(tool&&e.key==='Enter')$('apply').click();
});
showDemo();
})();
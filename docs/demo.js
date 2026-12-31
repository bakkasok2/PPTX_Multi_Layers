(()=>{
const {make,compose}=Engine;
function sample(){
 let w=1280,h=720,ls=[];
 function layer(name,type,x,y,W,H){let c=make(W,H);ls.push({name,type,x,y,w:W,h:H,canvas:c});return c.getContext('2d')}
 let g=layer('하늘과 산','background',0,0,w,h);
 function path(d,f){g.fillStyle=f;g.fill(new Path2D(d))}
 function oval(x,y,rx,ry,c){g.fillStyle=c;g.beginPath();g.ellipse(x,y,rx,ry,0,0,Math.PI*2);g.fill()}
 let sky=g.createLinearGradient(0,0,0,600);sky.addColorStop(0,'#72bcff');sky.addColorStop(.6,'#b4e5ff');sky.addColorStop(1,'#ffedb9');g.fillStyle=sky;g.fillRect(0,0,w,h);
 oval(874,318,110,110,'#ffdc75');
 for(let [x,y,z] of [[25,313,1],[507,267,.6],[1090,200,.9],[196,400,.46]]){
  g.save();g.translate(x,y);g.scale(z,z);path('M-100 0Q-100 -43 -28 -43C-6 -133 100 -120 106 -54Q170 -60 180 -15Q223 -16 224 0Z','#fffef9');g.restore()
 }
 path('M0 480L180 320L318 448L421 364L588 493L739 339L798 384L924 262L1126 416L1280 282V720H0Z','#7ea0dc');
 path('M0 421L191 493L343 399L579 504L737 432L829 485L1070 344L1280 452V720H0Z','#5778b9');
 path('M0 526Q240 422 600 548T1280 437V720H0Z','#62acc0');
 g=layer('초록 언덕','object',0,410,1280,310);
 path('M0 55C301 -58 730 323 1280 48V310H0Z','#98d699');
 path('M0 243C462 124 916 191 1280 0V310H0Z','#2d9e93');
 path('M0 108Q365 128 606 235T1280 159V310H0Z','#136c78');
 path('M410 310Q958 169 1280 212V310Z','#124358');
 for(let i=0;i<38;i++){let x=i*33,y=x<520?120+x*.13:270-115*Math.sin((x-530)/410),z=38+55*Math.sin(i*16.8)**2;g.save();g.translate(x,y);g.scale(z/60,z/60);path('M-21 22L-9 -2H-16L0 -41L16 -2H9L21 22Z','#175968');g.restore()}
 for(let [x,y,z,name] of [[1000,67,.84,'주황 열기구'],[743,238,.42,'노란 열기구']]){
 g=layer(name,'object',x,y,Math.ceil(z*275),Math.ceil(z*380));g.scale(z,z);
 path('M105 275L122 335H153L169 275',' #583656');path('M108 324H165L160 362H114Z','#89414a');
 path('M103 292C56 232 4 200 5 120C6 -33 269 -33 270 120C271 200 220 232 172 292Z',z>.5?'#e24942':'#f1991d');
 path('M113 292C57 174 16 38 137 6C258 38 217 174 162 292Z','#fff3da');
 path('M129 292Q66 38 137 6Q209 38 146 292Z',z>.5?'#ff6642':'#ffc342');path('M100 284H174V302H100Z','#d84336');
 }
 ls.push(Precise.textLayer({text:'지니의 프레젠테이션',x:70,y:67,w:768,h:112,size:80,color:'#142e53',weight:800}),Precise.textLayer({text:'J E J U    I S L A N D',x:76,y:189,w:270,h:32,size:26,color:'#142e53',weight:700}));
 let s={w,h,layers:ls,flat:false};s.original=compose(s);return s;
}
window.demoSlide=sample;
window.showDemo=async function(){
 await JiniFonts.ready();let s=sample();
 for(let [i,t] of ['background','text'].entries()){
 let c=compose(s,s.layers.filter(l=>i?l.type==='text':l.type!=='text'));document.querySelector('#planes').append(c);
 let b=document.createElement('button');b.style.top=[64,25][i]+'%';b.textContent=['배경 이미지','글상자'][i];b.setAttribute('aria-pressed',true);b.title='레이어 숨기기 / 표시';b.onclick=()=>{let on=b.getAttribute('aria-pressed')==='true';b.setAttribute('aria-pressed',!on);c.style.opacity=on?.06:1};document.querySelector('#tags').append(b)
 }
}
})();
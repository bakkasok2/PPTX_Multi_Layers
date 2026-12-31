(()=>{
'use strict';
// Model the composition as regions, containment and connector ownership.
// Axes are estimated at preview scale. Trace boundaries at source resolution.
const {abs,min,max,round,hypot,floor,ceil}=Math;
function build(c,prior){
 const W=c.width,H=c.height,ratio=W/H;
 if(ratio<1.55||ratio>2.02||W<400)return;
 const raw=c.getContext('2d').getImageData(0,0,W,H),p=raw.data;
 const w=1376,h=768,sx=W/w,sy=H/h;
 const at=(x,y)=>4*(min(H-1,max(0,floor(y*sy)))*W+min(W-1,max(0,floor(x*sx))));
 const light=(x,y)=>{const k=at(x,y);return .62*p[k]+.32*p[k+1]+.06*p[k+2]};
 // Long parallel rules vote for an axis, suppressing local icons.
 function axis(x,y,len,vertical,range){
  let best=-Infinity,pos,hit;
  for(let d=-range;d<=range;d++){
   let sum=0,votes=0;
   for(let j=0;j<len;j+=3){
    const a=x+(vertical?d:j),b=y+(vertical?j:d),v=light(a,b);
    const bkg=min(light(a-(vertical?5:0),b-(vertical?0:5)),light(a+(vertical?5:0),b+(vertical?0:5)));
    sum+=min(98,max(0,v-bkg));if(v-bkg>32)votes++
   }
   const score=sum*3/len-.85*abs(d);
   if(score>best){best=score;pos=(vertical?x:y)+d;hit=votes*3/len}
  }
  return [pos,hit]
 }
 const graph=[];
 function node(name,paths,parents=[],flex=1){
  graph.push({name,paths,parents,flex})
 }
 function reflect(points,dim){return points.map(([x,y])=>[dim-x,y]).reverse()}
 function mirrored(pts,mid){return [...pts,...reflect(pts,mid*2)]}
 function frame(l,t,r,b,style){
  const x=(l+r)/2,y=(t+b)/2,tip=style==='diamond'?21:0;
  const d=min(18,(b-t)*.15);
  let top=[[l,y-tip],[l,t+d],[l+d*.65,t+d*.65],[l+d,t]];
  if(tip)top=[[l-tip,y],[l,y-tip],[l,t+12],[l+12,t],[x-32,t],[x-26,t-7],[x-13,t-7],[x,t-20]];
  const line=mirrored(top,x);
  return [...line,...line.slice().reverse().map(([a,z])=>[a,2*y-z])]
 }
 // Topological prototypes. Only use a prototype when its edges are present.
 const families=[
  {key:'paired',cols:[[126,584],[793,1251]],rows:[[171,293],[303,425],[435,557],[567,689]]},
  {key:'radial',cols:[[142,482],[896,1237]],rows:[[193,325],[540,677]]},
  {key:'callout',cols:[[764,1252]],rows:[[167,341],[373,524],[564,714]]}
 ];
 for(const f of families){
  f.cards=[];let vote=0;
  for(const [l,r] of f.cols)for(const [t,b] of f.rows){
   const q=[axis(l,t+22,b-t-44,true,11),axis(r,t+22,b-t-44,true,11),axis(l+28,t,r-l-56,false,12),axis(l+28,b,r-l-56,false,12)];
   vote+=q.reduce((sum,a)=>sum+min(1,a[1]),0)/4;
   f.cards.push(q.map((a,i)=>a[1]>.52&&abs(a[0]-[l,r,t,b][i])>9?a[0]:[l,r,t,b][i]))
  }
  f.confidence=vote/f.cards.length
 }
 const family=families.sort((a,b)=>b.confidence-a.confidence)[0];
 let kind=family.confidence>.84?family.key:'';
 // Transfer the graph to shifted and resized panel grids from measured rules.
 if(!kind&&prior?.columns){
  const [a,b]=prior.columns;
  if(a&&b&&a.rows.length===b.rows.length&&a.rows.length>=3){
   kind='paired';family.rows=a.rows;
   family.cards=[a,b].flatMap(col=>col.rows.map(([y,z])=>[col.l*w/640,col.r*w/640,y*w/640,z*w/640]));
   family.measured=true
  }
 }
 const centers=[];
 if(kind){
  for(const [i,[l,r,t,b]] of family.cards.entries()){
   const cy=(t+b)/2,paths=[frame(l,t,r,b,kind==='radial'?'diamond':'panel')];
   if((kind==='paired'&&!family.measured&&i>=family.rows.length)||kind==='callout'){
    const dx=kind==='paired'?35:28;
    paths.push([[r-2,cy-dx],[r+dx,cy],[r-2,cy+dx]])
   }
   if(kind==='callout'){
    // Select the connector endpoint by matching its three possible directions.
    const sign=Math.sign(1-i),endX=l-196,endY=cy+sign*(sign>0?92:89);
    const top=cy-21,bot=cy+21;
    const cap=l-(sign?118:106);
    paths.push([[cap-3,top],[cap+3,top],[cap+3,bot],[cap-3,bot]]);
    paths.push([[l+1,cy-31],[l-33,cy],[l+1,cy+31]]);
    for(const yy of [top,bot,...(!sign?[cy]:[])]){
     const turn=l-123-(yy-cy)*sign*.24;
     const xx=sign?turn:l-107;
     const join=sign?yy:yy-Math.sign(yy-cy)*6;if(sign){
      paths.push([[l-9,yy-3],[xx,yy-3],[xx,yy+3],[l-9,yy+3]]);
      paths.push([[xx-3,yy-2*sign],[endX-3,endY-2*sign],[endX+3,endY+2*sign],[xx+3,yy+2*sign]]);
      continue
     }paths.push([[l-9,yy-3],[xx-2,yy-3],[xx-8,join-3],[endX-3,endY-3],[endX+3,endY+3],[xx-6,join+3],[xx+2,yy+3],[l-9,yy+3]])
    }
    paths.push(Array.from({length:20},(_,j)=>[endX+7*Math.cos(j*Math.PI/10),endY+7*Math.sin(j*Math.PI/10)]));
   }
   node((kind==='callout'?'연결 설명판 ':l<w/2?'왼쪽 카드 ':'오른쪽 카드 ')+(i%family.rows.length+1),paths);
   centers.push([l,r,t,b])
  }
  if(kind==='radial'){
   const [L,R,T,B]=family.cards[0],X=family.cards[2][0],D=family.cards[1][2];
   const cx=(R+X)/2,cy=(B+D)/2;
   // Hub owns all spokes; foreground cards have first claim at junctions.
   const half=[[cx-32,151],[cx-42,172],[R+82,T-18],[R+39,T-8],[R-5,T+1],[R-4,B+27],[L+155,B+17],[L+155,B+64],[L+180,cy],[L+155,D-65],[L+155,D-13],[R-2,D-22],[R-2,D+120],[R+66,D+95],[cx-83,D+45],[cx-38,D+47],[cx-35,708]];
   node('중앙 구조와 연결선',[mirrored(half,cx)],graph.map(a=>a.name),0)
  }
  if(kind==='callout'){
   const map=[[415,154],[436,193],[471,244],[493,285],[519,324],[532,370],[518,435],[545,467],[527,551],[492,568],[455,576],[445,606],[350,621],[321,649],[250,661],[202,644],[182,604],[208,564],[228,510],[249,463],[226,410],[201,374],[230,344],[233,290],[211,247],[259,230],[295,190],[390,187]];
   node('지도와 표식',[map,[[216,694],[242,680],[281,677],[286,688],[275,705],[224,714]]],[],2)
  }
 }else{
  const votes=[[329,79,106,true],[1045,79,106,true],[330,78,206,false],[848,78,195,false],[290,649,768,false],[652,21,70,false]].map(a=>axis(...a,7)[1]);
  if(votes.filter(v=>v>.64).length<5||[580,630,680,730,780].filter(x=>light(x,380)>132||light(x,233)>132).length<3)return;
  node('중앙 장식 전체',[mirrored([[652,20],[654,38],[625,38],[628,52],[600,52],[602,59],[540,78],[329,78],[329,190],[306,210],[306,288],[278,313],[278,349],[261,364],[261,379],[240,397],[240,492],[215,503],[196,534],[198,565],[219,595],[158,649]],688)])
 }
 return {graph,kind,centers,raw,W,H,sx,sy,measured:!!family.measured,confidence:family.confidence}
}
// Each contour sample is a graph column. Shortest path balances edge
// evidence, displacement and slope, preventing jumps to nearby ornaments.
function trace(vertices,scene,flex){
 const {raw:{data:p},W,H,sx,sy}=scene,pts=[],S=min(sx,sy);
 for(let j=0;j<vertices.length;j++){
  const [a,b]=vertices[j],[c,d]=vertices[(j+1)%vertices.length];
  const dx=(c-a)*sx,dy=(d-b)*sy,len=hypot(dx,dy);
  if(!len)continue;
  const n=ceil(len/max(1,S*1.25));
  for(let i=0;i<n;i++)pts.push([a*sx+dx*i/n,b*sy+dy*i/n,dy/len,-dx/len])
 }
 if(!flex)return pts;
 const rad=ceil((flex===2?14:5)*S),m=rad*2+1,link=new Int16Array(m*pts.length);
 let cost=new Float32Array(m),next=new Float32Array(m);
 const lum=(x,y)=>{const i=4*(min(H-1,max(0,floor(y)))*W+min(W-1,max(0,floor(x))));return p[i]*.65+p[i+1]*.35};
 for(let i=0;i<pts.length;i++){
  const [x,y,u,v]=pts[i];
  for(let j=0;j<m;j++){
   const a=j-rad,inside=lum(x+u*(a-S),y+v*(a-S)),outside=lum(x+u*(a+S),y+v*(a+S));
   const edge=abs(inside-outside),unary=abs(a)*5/(flex*S)-min(105,edge);
   let best=Infinity,prev;
   for(let z=max(0,j-2);z<=min(m-1,j+2);z++){
    const score=cost[z]+abs(j-z)*19;
    if(score<best){best=score;prev=z}
   }
   link[i*m+j]=prev;next[j]=best+unary
  }
  [next,cost]=[cost,next]
 }
 let j=cost.indexOf(min(...cost));
 for(let i=pts.length-1;i>=0;i--){
  const [x,y,u,v]=pts[i];pts[i]=[x+u*(j-rad),y+v*(j-rad)];j=link[i*m+j]
 }
 return pts
}
function plan(c,prior){
 const scene=build(c,prior);if(!scene)return;
 const {graph,W,H,sx,sy,kind,raw}=scene,n=W*H,mask=new Uint16Array(n),alpha=new Uint8Array(n);
 const g=Engine.make(W,H).getContext('2d',{willReadFrequently:true});
 const names=new Set();
 for(const [index,node] of graph.entries()){
  if(node.parents.some(name=>!names.has(name)))throw Error('연결 관계 오류');
  names.add(node.name);g.clearRect(0,0,W,H);g.lineJoin='round';
  for(const [j,points] of node.paths.entries()){
   const path=trace(points,scene,j?0:node.flex);
   g.beginPath();for(const [x,y] of path)g.lineTo(x,y);g.closePath();g.fill();
   g.lineWidth=(kind==='callout'&&j>0?1.4:2.2)*min(sx,sy);g.stroke()
  }
  const pixels=g.getImageData(0,0,W,H).data;let size=0;
  for(let i=0;i<n;i++)if(!mask[i]&&pixels[4*i+3]){
   mask[i]=index+1;alpha[i]=pixels[4*i+3];size++
  }
  if(size<n*.012)return
 }
 return {...scene,mask,alpha,count:graph.length,kind:({paired:'좌우 비교형',callout:'지도와 설명판',radial:'중앙 연결형'})[kind]||'중앙 장식형',family:kind}
}
// Repair OCR spill in the central, text-only lanes of repeated cards.
// Use an aligned peer only when the surrounding band has the same design.
function repair(s){
 if(s.family==='radial'){
  // Fill the cleared central lane with a smooth field constrained by the inner rim.
  const {raw:{data:p},W,sx,sy}=s;
  const colors=Array.from({length:96},(_,j)=>{
   const a=j*Math.PI/48,k=4*(round((426+90*Math.sin(a))*sy)*W+round((688+90*Math.cos(a))*sx));
   return [p[k],p[k+1],p[k+2]]
  });
  if(colors.filter(([r,g])=>g>r+10).length<78)return;
  const average=[0,1,2].map(ch=>colors.reduce((sum,color)=>sum+color[ch],0)/colors.length);
  const gradient=[0,1,2].map(ch=>[Math.cos,Math.sin].map(fn=>colors.reduce((v,a,j)=>v+(a[ch]-average[ch])*fn(j*Math.PI/48),0)/48));
  for(let y=round(336*sy);y<516*sy;y++)for(let x=round(598*sx);x<778*sx;x++){
   const a=x/sx-688,b=y/sy-426,d=hypot(a,b);
   if(d>90)continue;
   const f=min(1,(90-d)/22),k=4*(y*W+x);
   for(let ch=0;ch<3;ch++){
    const v=average[ch]+(gradient[ch][0]*a+gradient[ch][1]*b)/90;
    p[k+ch]=f*v+(1-f)*p[k+ch]
   }
  }
  return
 }
 if(s.family!=='paired'||s.measured)return;
 const {raw:{data:p},centers,W,sx,sy}=s;
 const original=p.slice();
 for(let j=0;j<4;j++){
  const y0=round(centers[j][2]*sy),dy=round(centers[j][3]*sy)-y0;
  const ref=round(centers[0][2]*sy);
  for(const [a,b] of [[968,1098],[618,758]]){
   const mid=a===618;
   if(mid&&j%2===0)continue;
   for(let y=0;y<=dy;y++){
    if(mid&&abs(y-dy/2)>29*sy)continue;
    for(let x=round(a*sx);x<b*sx;x++){
     const k=((y0+y)*W+x)*4,r=((ref+y)*W+x)*4;
     if(!mid){
      if(j===0||y<dy*.25||y>dy*.96)continue;
      const probe=(row,col)=>original[4*((y0+row)*W+col)];
      if(probe(y,x)<78&&original[r]<78&&!(j===1&&y>dy*.54))continue;
     }
     const f=min(1,(x/sx-a)/7,(b-x/sx)/7);
     for(let q=0;q<3;q++)p[k+q]=original[k+q]*(1-f)+original[r+q]*f
    }
   }
  }
 }
}
// A separate graph of clean tiles propagates background color. Bright
// ornaments and shadowed rims are not allowed to seed the interpolation.
function field(s){
 const {W,H,raw:{data:p},mask,alpha,sx,sy,family}=s,N=W*H;
 const step=max(6,round(sx*14)),w=ceil(W/step),h=ceil(H/step);
 const grid=new Float32Array(w*h*3),valid=new Uint8Array(w*h);
 let known=0;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const k=y*w+x,colors=[];
  for(let j=y*step;j<min(H,y*step+step);j+=2)for(let i=x*step;i<min(W,x*step+step);i+=2){
   const q=j*W+i,z=q*4;
   if(!mask[q]&&p[z+1]>p[z]+8&&p[z+1]>19&&p[z+1]<120)colors.push(z)
  }
  if(colors.length<step*step*.065)continue;
  colors.sort((a,b)=>p[a+1]-p[b+1]);
  const z=colors[floor(colors.length*.62)];
  for(let j=0;j<3;j++)grid[k*3+j]=p[z+j];
  valid[k]=1;known++
 }
 if(known<.08*w*h)return;
 for(let t=0;t<max(w,h);t++){
  const add=[];
  for(let k=0;k<w*h;k++)if(!valid[k]){
   let count=0;
   for(const u of [k-w,k+w,k-1,k+1])if(valid[u]&&abs(k%w-u%w)<=1){
    for(let j=0;j<3;j++)grid[k*3+j]+=grid[u*3+j];count++
   }
   if(count){for(let j=0;j<3;j++)grid[k*3+j]/=count;add.push(k)}
  }
  if(!add.length)break;for(const k of add)valid[k]=2
 }
 for(let t=0;t<100;t++)for(let k=w+1;k<w*h-w-1;k++)if(valid[k]!==1&&k%w&&k%w!==w-1){
  for(let j=0;j<3;j++){const z=k*3+j;grid[z]=(grid[z-3]+grid[z+3]+grid[z-3*w]+grid[z+3*w])*.25}
 }
 const bg=p.slice();
 // Multi-source wavefront assigns fringe pixels to their closest owner.
 const queue=new Int32Array(N),dist=new Uint16Array(N);let end=0;
 for(let i=W;i<N-W;i++)if(mask[i]&&(!mask[i-W]||!mask[i+W]||!mask[i-1]||!mask[i+1]))queue[end++]=i;
 for(let head=0;head<end;head++){
  const k=queue[head],id=mask[k],d=dist[k]+1;
  const reach=family==='callout'&&id===4?20:family==='paired'?6:8;
  if(d>reach*sx)continue;
  for(const i of [k-1,k+1,k-W,k+W]){
   if(i<0||i>=N||mask[i]||abs(k%W-i%W)>1)continue;
   const x=i%W/sx,y=floor(i/W)/sy;
   if(family==='paired'&&x>584&&x<792||!family&&y>=649||family==='radial'&&(y<149||y>709))continue;
   if(family==='callout'&&id===4&&(x<172||x>555||y<148||y>720))continue;
   dist[i]=d;mask[i]=id;queue[end++]=i
  }
 }
 for(let i=0;i<N;i++)if(mask[i]){
  const x=min(w-1.001,max(0,i%W/step-.5)),y=min(h-1.001,max(0,floor(i/W)/step-.5));
  const a=x%1,b=y%1,k=(floor(y)*w+floor(x))*3,z=i*4;
  for(let j=0;j<3;j++){
   const u=k+j,v=u+w*3;
   bg[z+j]=(1-b)*((1-a)*grid[u]+a*grid[u+3])+b*((1-a)*grid[v]+a*grid[v+3])
  }
  if(dist[i]){
   const delta=max(...[0,1,2].map(j=>abs(bg[z+j]-p[z+j])));
   const d=dist[i]/sx;
   const limit=family==='callout'&&mask[i]===4?20:family==='paired'?6:8;
   const x=i%W/sx,y=floor(i/W)/sy;
   let weight=min(1,max(0,(delta-3)/18))*min(1,(limit-d+1)/2);
   if(family==='callout'&&mask[i]!==4&&x<752&&d>1.8&&abs(x-688)<24)weight=0;
   if(family==='paired'&&x<585&&d>1.5&&p[z]>55)weight=0;
   if(!family&&d>1.5&&p[z]<115)weight=0;
   alpha[i]=round(255*weight);
   if(!alpha[i])mask[i]=0
  }
 }
 return bg
}
function split(s){
 const {W,H,raw,mask,graph,alpha}=s;
 repair(s);
 const source=raw.data,holes=new Uint8Array(W*H);
 for(let i=0;i<mask.length;i++)holes[i]=mask[i]?1:0;
 const healed=(!s.measured&&field(s))||PixelOps.heal(source,holes,W,H),bg=source.slice();
 const ranges=graph.map(()=>[W,H,0,0]);
 for(let i=0;i<mask.length;i++)if(mask[i]){
  const x=i%W,y=floor(i/W),b=ranges[mask[i]-1];
  b[0]=min(b[0],x);b[1]=min(b[1],y);b[2]=max(b[2],x);b[3]=max(b[3],y)
 }
 let error=0;
 // For a clear background, do not sample the connector's hollow core as a donor.
 if(!s.measured&&s.family==='callout')for(const [l,r,t,b] of s.centers){
  const y0=(t+b)/2;
  for(let y=round((y0-17)*s.sy);y<(y0+17)*s.sy;y++)for(let x=round((l-109)*s.sx);x<(l-32)*s.sx;x++){
   const i=y*W+x,z=4*i;
   if(!mask[i]&&source[z]>90&&source[z]>source[z+2]+24&&abs(x/s.sx-688)>22){
    mask[i]=s.centers.findIndex(a=>a[2]===t)+1;alpha[i]=255
   }
  }
 }
 const objects=ranges.map(([x,y,r,b],idx)=>{
  const w=r-x+1,h=b-y+1,buf=new Uint8ClampedArray(w*h*4);
  for(let j=0;j<h;j++)for(let k=0;k<w;k++){
   const i=(y+j)*W+x+k;if(mask[i]!==idx+1)continue;
   const a=alpha[i]/255,z=(j*w+k)*4;
   for(let ch=0;ch<3;ch++){
    const v=4*i+ch;
    bg[v]=source[v]*(1-a)+healed[v]*a;
    buf[z+ch]=bg[v]+(source[v]-bg[v])/a;
    error+=abs(source[v]-buf[z+ch]*a-bg[v]*(1-a))
   }
   buf[z+3]=alpha[i]
  }
  return {name:graph[idx].name,type:'object',x,y,w,h,canvas:PixelOps.canvas(w,h,buf)}
 });
 return {objects,background:PixelOps.canvas(W,H,bg),error:error/(3*W*H)}
}
window.RegionGraph={plan,split};
})();
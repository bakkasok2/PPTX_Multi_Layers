// 전체 이미지에서 선분의 교차 관계를 먼저 찾는다. 모든 좌표는 원본 캔버스 픽셀 단위.
(()=>{
'use strict';
const {min,max,abs,round}=Math;
function scan(gray,W,H,vertical){
 const length=vertical?H:W,rows=vertical?W:H,step=vertical?W:1,across=vertical?1:W;
 const minLength=vertical?max(18,round(H*.023)):max(32,round(W*.035)),out=[];
 for(let p=1;p<rows;p++){
  let start=0,end=-10,hits=0,sign=0;
  function close(){
   const len=end-start+1;
   if(len>=minLength&&hits>=len*.78)out.push({p,a:start,b:end+1,vertical})
  }
  for(let x=0,i=p*across;x<length;x++,i+=step){
   const diff=gray[i]-gray[i-across];
   if(abs(diff)<14)continue;
   if(x-end>5||diff*sign<0){
    close();start=x;hits=0;sign=diff
   }
   hits++;end=x
  }
  close()
 }
 return out
}
function components(hs,vs,gap){
 const a=hs.concat(vs),parent=a.map((_,i)=>i),groups=new Map();
 const root=i=>{while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i]}return i};
 const join=(i,j)=>{parent[root(i)]=root(j)};
 for(let i=0;i<a.length;i++){
  const h=a[i];
  for(let j=i+1;j<a.length&&a[j].vertical===h.vertical&&a[j].p<=h.p+gap;j++){
   const v=a[j];
   if(v.a<=h.b+gap&&v.b>=h.a-gap)join(i,j)
  }
  if(!h.vertical)for(let j=hs.length;j<a.length;j++){
   const v=a[j];if(v.p>h.b+gap)break;
   if(v.p>=h.a-gap&&h.p>=v.a-gap&&h.p<=v.b+gap)join(i,j)
  }
 }
 for(let i=0;i<a.length;i++){
  const k=root(i);if(!groups.has(k))groups.set(k,[[],[]]);
  groups.get(k)[+a[i].vertical].push(a[i])
 }
 return [...groups.values()]
}
function lines(input,gap){
 const out=[];
 for(const s of input){
  let last=out.at(-1);
  if(!last||s.p-last.lo>gap){last={lo:s.p,hi:s.p,segments:[]};out.push(last)}
  last.hi=s.p;last.segments.push(s)
 }
 for(const line of out){
  line.p=round((line.lo+line.hi)/2);
  line.segments.sort((a,b)=>a.a-b.a)
 }
 return out
}
function extend(lines,other,gap){
 // 표 외곽의 선이 없으면 여러 평행선이 같은 위치에서 끝나는 경우에만 보완한다.
 for(const start of [true,false]){
  const vals=other.map(l=>start?l.segments[0].a:max(...l.segments.map(s=>s.b))).sort((a,b)=>a-b);
  const p=vals[Math.floor(vals.length/2)];
  if(vals.filter(v=>abs(v-p)<=gap).length<max(3,vals.length*.7))continue;
  if((start?lines[0].p-p:p-lines.at(-1).p)<16)continue;
  const edge={lo:p,hi:p,p,segments:[{a:other[0].p,b:other.at(-1).p}]};
  if(start)lines.unshift(edge);else lines.push(edge)
 }
}
function covered(line,a,b){
 let sum=0,last=a;
 for(const s of line.segments){
  if(s.a>=b)break;
  const x=max(s.a,last),y=min(b,s.b);
  if(y>x){sum+=y-x;last=y}
 }
 return sum>=(b-a)*.55
}
function cells(h,v,id,gap){
 if(!h.length||!v.length||max(h.length,v.length)<3)return [];
 extend(h,v,gap);extend(v,h,gap);
 const R=h.length-1,C=v.length-1;
 if(C<1||R<1||C*R<2||C*R>1024)return [];
 const V=v.map(x=>h.slice(1).map((y,i)=>covered(x,h[i].hi,y.lo)));
 const H=h.map(y=>v.slice(1).map((x,i)=>covered(y,v[i].hi,x.lo)));
 if([H[0],H[R],V[0],V[C]].some(l=>l.filter(Boolean).length<l.length*.7))return [];
 if([...H,...V].some(line=>!line.some(Boolean)))return [];
 const used=new Uint8Array(R*C),out=[];
 for(let row=0;row<R;row++)for(let col=0;col<C;col++){
  if(used[row*C+col])continue;
  let right=col+1,bottom=row+1;
  while(right<C&&!V[right][row]&&!used[row*C+right])right++;
  while(bottom<R&&!H[bottom].slice(col,right).some(Boolean)&&!used[bottom*C+col])bottom++;
  if(!H[row].slice(col,right).every(Boolean)||!H[bottom].slice(col,right).every(Boolean)||
     !V[col].slice(row,bottom).every(Boolean)||!V[right].slice(row,bottom).every(Boolean))continue;
  for(let y=row;y<bottom;y++)used.fill(1,y*C+col,y*C+right);
  const x=v[col].hi+1,y=h[row].hi+1,w=v[right].lo-1-x,ht=h[bottom].lo-1-y;
  if(w>=12&&ht>=9)out.push({x,y,w,h:ht,row,col,table:id})
 }
 return out.length>=2?out:[]
}
// 무테 표는 같은 가로 기준선에 세 열 이상이 세 행 연속 정렬된 경우만 추론한다.
function borderless(gray,W,H){
 const hist=new Uint32Array(256);
 for(const v of gray)hist[v]++;
 const base=hist.indexOf(max(...hist));
 if(hist[base]<W*H*.5)return [];
 const bands=[],cnt=new Uint32Array(H),ink=new Uint8Array(W*H);
 for(let i=0;i<gray.length;i++)if(abs(gray[i]-base)>55){cnt[Math.floor(i/W)]++;ink[i]=1}
 for(let y=0;y<H;y++){
  if(cnt[y]<3)continue;
  const start=y;while(y<H-1&&(cnt[y+1]>=3||cnt[y+2]>=3))y++;
  const ht=y-start+1;
  if(ht<6||ht>H*.13)continue;
  const cols=[];let last=-W;
  for(let x=0;x<W;x++){
   let hit=false;for(let j=start;j<=y;j++)if(ink[j*W+x]){hit=true;break}
   if(!hit)continue;
   if(x-last>max(W*.025,ht*1.55))cols.push({x});
   last=x;cols.at(-1).r=x+1
  }
  const parts=cols.filter(a=>a.r-a.x>2);
  bands.push({start,end:y+1,ht,parts})
 }
 const out=[];let tab=0;
 for(let i=0;i<bands.length;i++){
  const a=bands[i],n=a.parts.length;if(n<3||n>18)continue;
  let j=i+1;
  for(;j<bands.length;j++){
   const b=bands[j],prev=bands[j-1];
   if(b.parts.length!==n||b.start-prev.end<min(a.ht,b.ht)*.45||b.start-prev.end>max(a.ht,b.ht)*7)break;
   if(!a.parts.every((u,k)=>{const v=b.parts[k];return min(abs(u.x-v.x),abs(u.r-v.r),abs(u.x+u.r-v.x-v.r)/2)<max(6,a.ht*.55)}))break
  }
  if(j-i<3)continue;
  const rows=bands.slice(i,j),lo=a.parts.map((_,k)=>min(...rows.map(b=>b.parts[k].x))),hi=a.parts.map((_,k)=>max(...rows.map(b=>b.parts[k].r)));
  if(hi.some((x,k)=>k+1<n&&lo[k+1]-x<a.ht)||hi.at(-1)-lo[0]<W*.33)continue;
  const xx=[max(0,lo[0]-a.ht),...lo.slice(1).map((x,k)=>round((x+hi[k])/2)),min(W,hi.at(-1)+a.ht)];
  const yy=[max(0,a.start-round(a.ht*.4)),...rows.slice(1).map((b,k)=>round((b.start+rows[k].end)/2)),min(H,rows.at(-1).end+round(a.ht*.4))];
  rows.forEach((b,row)=>b.parts.forEach((_,col)=>out.push({table:tab,row,col,x:xx[col],y:yy[row],w:xx[col+1]-xx[col],h:yy[row+1]-yy[row],inferred:true})));
  tab++;i=j-1
 }
 return out
}

function plan(canvas){
 const W=canvas.width,H=canvas.height;
 if(W<50||H<30)return [];
 const rgba=canvas.getContext('2d').getImageData(0,0,W,H).data,gray=new Uint8Array(W*H);
 for(let i=0;i<gray.length;i++){
  const k=i*4,value=(77*rgba[k]+150*rgba[k+1]+29*rgba[k+2])>>8;
  gray[i]=255-round((255-value)*rgba[k+3]/255)
 }
 const hs=scan(gray,W,H,false),vs=scan(gray,W,H,true),gap=max(5,min(11,round(min(W,H)/110)));
 if(!hs.length||!vs.length)return borderless(gray,W,H);if(hs.length+vs.length>5000)return [];
 const out=[];let id=0;
 for(const [a,b] of components(hs,vs,gap)){
  const found=cells(lines(a,gap),lines(b,gap),id,gap);
  if(found.length===2&&found.every(c=>c.w<Math.max(40,W*.045)&&c.h<Math.max(28,H*.05)))continue; if(found.length){out.push(...found);id++}
 }
 return out.length?out:borderless(gray,W,H)
}
window.JiniGrid=Object.freeze({plan});
})();
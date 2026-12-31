// OCR의 원래 좌표와 서식을 유지하면서 같은 행과 문단을 묶는다.
(() => {
'use strict';
const {abs,min,max,round}=Math;
const mid=t=>t.x+t.w/2, cy=t=>t.y+t.h/2, right=t=>t.x+t.w;
const bullet=/^(?:[•●○◆▶▪■※□·–]|[-*]\s|\(?\d{1,2}[.)]\s)/;
const punctuation=/^[,.:;!?'”’%…)〉》\]]+$/;
function bounds(parts) {
  const x=min(...parts.map(t=>t.x)),y=min(...parts.map(t=>t.y));
  return {x,y,w:max(...parts.map(right))-x,h:max(...parts.map(t=>t.y+t.h))-y};
}
function gapText(a,b,em,gap){
  if(/\s$/.test(a)||/^\s/.test(b)||/^[.,:;!?%…)\]’”]/.test(b)||/[(\[‘“]$/.test(a))return '';
  if(/^\d$/.test(b[0])&&/\d$/.test(a)&&gap<.18*em)return '';
  if(/^(?:이|가|은|는|을|를|와|과|로|으로|의|에|도|만|부터|까지|에서|에게|입니다|합니다)(?:\s|$|[,.])/.test(b)&&gap<.19*em)return '';
  if(/원$/.test(a)&&/^상당/.test(b)||/[:;,!?]$/.test(a)||/[a-zA-Z]$/.test(a)&&/^[a-zA-Z]/.test(b)&&gap>.06*em)return ' ';
  return gap>=.105*em?' ':'';
}
function row(parts) {
  const em=max(...parts.map(t=>t.em)),runs=[];
  let prev;
  for(const t of parts){
    const l=t.layer,f=l.format;
    if(prev&&gapText(prev.layer.text,l.text,em,t.x-right(prev))){
      const last=runs.at(-1);
      runs.push({...last,text:' ',spacing:max(-em*.16,min(em*1.44,t.x-right(prev)-em*.34))});
    }
    const source=f.runs?.map(r=>r.text).join('')===l.text?f.runs:[{text:l.text}];
    for(const r of source)runs.push({family:f.family,size:f.size,spacing:f.spacing,color:f.color,weight:f.weight,...r});
    prev=t;
  }
  return {...bounds(parts),em,parts,runs,text:runs.map(r=>r.text).join(''),zone:parts[0].zone};
}
function build(lines,align){
  const parts=lines.flatMap(t=>t.parts),first=parts[0].layer,rect=bounds(parts);
  const {x,y,w,h}=rect,canvas=document.createElement('canvas');
  canvas.width=Math.ceil(w*2);canvas.height=Math.ceil(h*2);
  const ctx=canvas.getContext('2d');ctx.scale(2,2);
  const runs=[];
  for(const line of lines){
    if(runs.length)runs.push({text:'\n'});
    runs.push(...line.runs);
    for(const t of line.parts)ctx.drawImage(t.layer.canvas,t.x-x,t.y-y,t.w,t.h);
  }
  const text=runs.map(r=>r.text).join('');
  const format={...first.format,runs,align,baseW:w,baseH:h};
  if(lines.length>1)format.lineHeight=(cy(lines.at(-1))-cy(lines[0]))/(lines.length-1);
  const out={...first,...rect,name:text.replace(/\n/g,' ').slice(0,60),text,canvas,format,mergedCount:parts.length};
  const scores=parts.map(t=>t.layer.confidence).filter(Number.isFinite);
  if(scores.length)out.confidence=min(...scores);
  if(parts.some(t=>t.layer.needsReview))out.needsReview=true;
  return out;
}
function merge(layers){
  const zones=layers.filter(l=>!l.hidden&&(l.type==='panel'||l.type==='object'&&l.w>1.2*l.h));
  function zone(l){
    const outer=zones.filter(z=>l.x>=z.x-3&&right(l)<=right(z)+3&&cy(l)>=z.y&&cy(l)<=z.y+z.h);
    return outer.sort((a,b)=>a.w*a.h-b.w*b.h)[0];
  }
  const words=[];
  layers.forEach((l,i)=>{
    if(l.type!=='text'||!l.text?.trim()||l.text.includes('\n')||!l.format?.size||l.native||l.cell||l.hidden||l.format.rotation||!l.canvas||l.mergedCount)return;
    words.push({...l,layer:l,index:i,zone:zone(l),em:l.format.size});
  });
  if(words.length<2)return layers.slice();
  const rows=[];
  for(const t of words.sort((a,b)=>a.x-b.x||a.y-b.y)){
    let target,score=Infinity;
    for(const r of rows){
      const last=r.parts.at(-1),em=max(r.em,t.em),dy=abs(cy(t)-cy(r)),dx=t.x-right(last);
      if(r.zone!==t.zone||bullet.test(t.text)||dx<-.19*em||dx>(/:$/.test(last.text)?1.8:.78)*em||dy>(punctuation.test(t.text)?.68:.32)*em)continue;
      if(min(t.em,r.em)<.73*em&&!punctuation.test(t.text))continue;
      if(dy*2+abs(dx)<score){score=dy*2+abs(dx);target=r}
    }
    if(target)Object.assign(target,row([...target.parts,t]));
    else rows.push(row([t]));
  }
  rows.sort((a,b)=>cy(a)-cy(b)||a.x-b.x);
  const groups=[];
  const axes={center:mid,left:t=>t.x,right};
  for(const r of rows){
    let best,score=Infinity;
    for(const group of groups){
      const a=group.at(-1),em=max(r.em,a.em),dy=cy(r)-cy(a);
      if(r.zone!==a.zone||dy<.80*em||dy>1.73*em||min(a.em,r.em,group[0].em)<.84*max(em,group[0].em)||bullet.test(r.text))continue;
      if(group.length>1&&abs(dy-(cy(a)-cy(group.at(-2))))>.29*em)continue;
      const overlap=min(right(a),right(r))-max(a.x,r.x);
      if(overlap<min(a.w,r.w)*.72)continue;
      if(a.w<1.6*em&&r.w<1.6*em)continue;
      for(const fn of Object.values(axes)){
        const error=max(...group.map(b=>abs(fn(b)-fn(r))));
        if(error>(fn===axes.left&&bullet.test(group[0].text)?1.06:.73)*em||dy+error>=score)continue;
        best=group;score=dy+error;
      }
    }
    if(best)best.push(r);else groups.push([r]);
  }
  const removed=new Set(),substitution=new Map();
  for(const lines of groups){
    const members=lines.flatMap(l=>l.parts);
    if(members.length<2)continue;
    const span=fn=>max(...lines.map(fn))-min(...lines.map(fn));
    const align=Object.keys(axes).sort((a,b)=>span(axes[a])-span(axes[b]))[0];
    const first=min(...members.map(t=>t.index));
    for(const member of members)if(member.index!==first)removed.add(member.index);
    substitution.set(first,build(lines,align));
  }
  return layers.map((l,i)=>substitution.get(i)||l).filter((l,i)=>!removed.has(i));
}
window.JiniParagraph=Object.freeze({merge});
})();

/* 지니 매직레이어 - 브라우저에서만 실행되는 OOXML 읽기·쓰기 */
(() => {
'use strict';
const ns='http://schemas.openxmlformats.org/', p=ns+'presentationml/2006/main',a=ns+'drawingml/2006/main',r=ns+'officeDocument/2006/relationships',pkg=ns+'package/2006/';
const prefix='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
const xmlns=' xmlns:p="'+p+'" xmlns:a="'+a+'" xmlns:r="'+r+'"';
const safe=t=>String(t??'').replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g,'').replace(/[&<>"']/g,s=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[s]));
const openTree='<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>';
const closeTree='</p:spTree></p:cSld>',override='<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>';
const themeColors={dk1:'000000',lt1:'FFFFFF',dk2:'203864',lt2:'E7E6E6',accent1:'4472C4',accent2:'ED7D31',accent3:'A5A5A5',accent4:'FFC000',accent5:'5B9BD5',accent6:'70AD47',hlink:'0563C1',folHlink:'954F72'};
const theme='<a:theme xmlns:a="'+a+'" name="Jini"><a:themeElements><a:clrScheme name="Jini">'+Object.entries(themeColors).map(([k,v])=>'<a:'+k+'><a:srgbClr val="'+v+'"/></a:'+k+'>').join('')+'</a:clrScheme><a:fontScheme name="Jini">'+['majorFont','minorFont'].map(k=>'<a:'+k+'><a:latin typeface="Arial"/><a:ea typeface="맑은 고딕"/><a:cs typeface="Arial"/></a:'+k+'>').join('')+'</a:fontScheme><a:fmtScheme name="Jini"><a:fillStyleLst>'+('<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>').repeat(3)+'</a:fillStyleLst><a:lnStyleLst>'+('<a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln>').repeat(3)+'</a:lnStyleLst><a:effectStyleLst>'+('<a:effectStyle><a:effectLst/></a:effectStyle>').repeat(3)+'</a:effectStyleLst><a:bgFillStyleLst>'+('<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>').repeat(3)+'</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>';
const master='<p:sldMaster'+xmlns+'>'+openTree+closeTree+'<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>';
const layout='<p:sldLayout'+xmlns+' type="blank" preserve="1">'+openTree+closeTree+override+'</p:sldLayout>';
const blobOf=c=>new Promise((ok,no)=>c.toBlob(b=>b?ok(b):no(new Error('PNG 변환에 실패했습니다.')),'image/png'));
// 그림을 편집하지 않았을 때 원본 PNG의 투명도와 해상도, 회전각을 그대로 기록한다.
const pngCache=new WeakMap();
function pixelsKey(c){
  const data=new Uint32Array(c.getContext('2d').getImageData(0,0,c.width,c.height).data.buffer);
  let a=c.width,b=c.height;
  for(const pixel of data){a=Math.imul(a^pixel,16777619);b=(b+a)|0;}
  return a+','+b;
}
function rememberPicture(l,img,box){
  pngCache.set(l.canvas,{bytes:img.png,box,x:l.x,y:l.y,w:l.w,h:l.h,key:pixelsKey(l.canvas)});
}
function sourcePicture(l){
  const n=pngCache.get(l.canvas);
  if(!n||pixelsKey(l.canvas)!==n.key)return;
  const sx=l.w/n.w,sy=l.h/n.h;
  if(n.box.rotation&&Math.abs(sx-sy)>.005)return;
  return {x:l.x+(n.box.x-n.x)*sx,y:l.y+(n.box.y-n.y)*sy,w:n.box.w*sx,h:n.box.h*sy,rotation:n.box.rotation,bytes:n.bytes};
}

// PPTX에서 텍스트와 패널이 각각 선택되도록, 그림 대신 실제 도형을 기록한다.
function inkParts(value,def='#000000'){
  const v=String(value||def).trim(),m=v.match(/^rgba?\(([^)]+)\)/i);
  if(m){
    const p=m[1].split(',').map(Number);
    return {hex:p.slice(0,3).map(x=>clamp(Math.round(x),0,255).toString(16).padStart(2,'0')).join('').toUpperCase(),opacity:p[3]??1};
  }
  const c=v.replace(/^#/,'');
  return {hex:/^[a-f\d]{6}$/i.test(c)?c.toUpperCase():/^[a-f\d]{3}$/i.test(c)?c.toUpperCase().replace(/./g,v=>v+v):def.replace('#',''),opacity:1};
}
function solid(value,alpha=1){
  const {hex,opacity}=inkParts(value);
  return '<a:solidFill><a:srgbClr val="'+hex+'"><a:alpha val="'+Math.round(clamp(alpha*opacity,0,1)*100000)+'"/></a:srgbClr></a:solidFill>';
}
function fontFace(name){
  if(!name||name==='JiniSans'||name.startsWith('+'))return '맑은 고딕';
  return name==='JiniSerif'?'바탕':name;
}
function splitRuns(runs){
  const lines=[[]];
  for(const run of runs){
    const fragments=String(run.text??'').split(/\r\n?|\n/);
    fragments.forEach((text,i)=>{
      if(i)lines.push([]);
      if(text)lines[lines.length-1].push({...run,text});
    });
  }
  return lines.map(runs=>({runs}));
}
function nativeShape(l,id,X,Y,scaleX,scaleY){
  const text=l.type==='text',fmt=(text?l.format:l.panel)||{},n=l.native;
  const keep=n&&(!text||l.text===n.text&&!l.format);
  const sx=l.w/(keep?n.w:fmt.baseW||l.baseW||l.w),sy=l.h/(keep?n.h:fmt.baseH||l.baseH||l.h);
  const geo=keep?{x:l.x+(n.box.x-n.x)*sx,y:l.y+(n.box.y-n.y)*sy,w:n.box.w*sx,h:n.box.h*sy,rotation:n.box.rotation}:l;
  const x=X(geo.x),y=Y(geo.y),w=Math.max(1,X(geo.x+geo.w)-x),h=Math.max(1,Y(geo.y+geo.h)-y);
  const rotation=Math.round((fmt.rotation??geo.rotation??0)*60000);
  let xml='<p:sp><p:nvSpPr><p:cNvPr id="'+id+'" name="'+safe(l.name||(text?'텍스트 ':'패널 ')+id)+'" descr="JiniLayer:'+l.type+'"/><p:cNvSpPr'+(text?' txBox="1"':'')+'/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm rot="'+rotation+'"><a:off x="'+x+'" y="'+y+'"/><a:ext cx="'+w+'" cy="'+h+'"/></a:xfrm>';
  if(!text){
    const rad=fmt.radius??Math.min(geo.w,geo.h)/6;
    const adj=Math.round(clamp(rad*Math.min(scaleX*sx,scaleY*sy)/Math.min(w,h),0,.5)*1e5);
    const color=fmt.color??'#ffffff';
    xml+='<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val '+adj+'"/></a:avLst></a:prstGeom>'+solid(color,fmt.opacity??1);
    return xml+(fmt.stroke?'<a:ln w="'+Math.max(1,Math.round((fmt.strokeWidth||1)*scaleX*sx))+'">'+solid(fmt.stroke)+'</a:ln>':'<a:ln><a:noFill/></a:ln>')+'</p:spPr></p:sp>';
  }
  xml+='<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>';
  const data=keep?n:fmt,para=keep?n.paragraphs:splitRuns(fmt.runs?.length&&fmt.runs.map(r=>r.text).join('')===l.text?fmt.runs:[{text:l.text}]);
  const insets=data.insets||[0,0,0,0];
  const emX=scaleX*sx,emY=scaleY*sy,szUnit=emY/127,spUnit=emX/127;
  const szDefault=fmt.size||((l.h/sy)/Math.max(1,para.length)*.86);
  const align=v=>({center:'ctr',right:'r',left:'l',l:'l',r:'r',ctr:'ctr',just:'just',dist:'dist'})[v]||'ctr';
  const anchor=['t','ctr','b'].includes(data.anchor)?data.anchor:'ctr';
  xml+='<p:txBody><a:bodyPr wrap="'+(keep&&data.wrap?'square':'none')+'" anchor="'+anchor+'" lIns="'+Math.round(insets[0]*emX)+'" tIns="'+Math.round(insets[1]*emY)+'" rIns="'+Math.round(insets[2]*emX)+'" bIns="'+Math.round(insets[3]*emY)+'" vertOverflow="overflow" horzOverflow="overflow"><a:noAutofit/></a:bodyPr><a:lstStyle/>';
  for(const par of para){
    xml+='<a:p><a:pPr algn="'+align(par.align||data.align)+'" marL="'+Math.round((par.margin||0)*emX)+'">';
    for(const key of ['lnSpc','spcBef','spcAft']){
      const prop=par[key]??(key==='lnSpc'&&fmt.lineHeight?{px:fmt.lineHeight}:null);
      if(prop!=null)xml+='<a:'+key+'>'+(prop.pct!=null?'<a:spcPct val="'+Math.round(prop.pct)+'"/>':'<a:spcPts val="'+Math.max(0,Math.round(prop.px*szUnit))+'"/>')+'</a:'+key+'>';
      else if(key!=='lnSpc')xml+='<a:'+key+'><a:spcPts val="0"/></a:'+key+'>';
    }
    xml+='<a:buNone/></a:pPr>';
    let size=Math.round(clamp(szDefault*szUnit,100,400000));
    for(const run of par.runs){
      if(run==null){xml+='<a:br/>';continue;}
      const face=safe(fontFace(run.family||fmt.family));
      const lat=safe(fontFace(run.latin||run.family||fmt.family));
      size=Math.round(clamp((run.size||szDefault)*szUnit,100,400000));
      const weight=run.weight??fmt.weight??400;
      const spacing=Math.round(clamp((run.spacing??fmt.spacing??0)*spUnit,-400000,400000));
      const bold=weight==='bold'||Number(weight)>=600;
      xml+='<a:r><a:rPr lang="ko-KR" altLang="en-US" sz="'+size+'" b="'+Number(bold)+'" i="'+Number(!!(run.italic??fmt.italic))+'" spc="'+spacing+'"'+(run.underline?' u="sng"':'')+'>'+solid(run.color||fmt.color||'#000000')+'<a:latin typeface="'+lat+'"/><a:ea typeface="'+face+'"/><a:cs typeface="'+lat+'"/></a:rPr><a:t>'+safe(run.text)+'</a:t></a:r>';
    }
    xml+='<a:endParaRPr lang="ko-KR" sz="'+size+'"/></a:p>';
  }
  return xml+'</p:txBody></p:sp>';
}
async function write(slides,progress=()=>{}){
  if(!slides?.length)throw Error('저장할 슬라이드가 없습니다.');
  const zip=new JSZip(),ids=[],links=[['slideMaster','slideMasters/slideMaster1.xml']],types=[],s0=slides[0];
  const cx=s0.emuW||12192000,cy=s0.emuH||Math.round(cx*s0.h/s0.w);
  function add(path,data,kind){
    zip.file(path,prefix+data,{compression:'DEFLATE'});
    if(kind)types.push('<Override PartName="/'+path+'" ContentType="application/vnd.openxmlformats-officedocument.'+kind+'+xml"/>');
  }
  function rels(path,entries){
    const base=path.slice(0,path.lastIndexOf('/')+1),file=path.slice(base.length);
    add(base+'_rels/'+file+'.rels','<Relationships xmlns="'+pkg+'relationships">'+entries.map(([k,t],i)=>'<Relationship Id="rId'+(i+1)+'" Type="'+r+'/'+k+'" Target="'+t+'"/>').join('')+'</Relationships>');
  }
  rels('',[['officeDocument','ppt/presentation.xml']]);
  add('ppt/theme/theme1.xml',theme,'theme');
  add('ppt/slideMasters/slideMaster1.xml',master,'presentationml.slideMaster');
  rels('ppt/slideMasters/slideMaster1.xml',[['slideLayout','../slideLayouts/slideLayout1.xml'],['theme','../theme/theme1.xml']]);
  add('ppt/slideLayouts/slideLayout1.xml',layout,'presentationml.slideLayout');
  rels('ppt/slideLayouts/slideLayout1.xml',[['slideMaster','../slideMasters/slideMaster1.xml']]);
  let media=0;
  for(let i=0;i<slides.length;i++){
    const s=slides[i],file='slides/slide'+(i+1)+'.xml',refs=[['slideLayout','../slideLayouts/slideLayout1.xml']];
    const frame=s.frame||{x:0,y:0,w:cx,h:cy};
    const X=x=>Math.round(frame.x+x*frame.w/s.w),Y=y=>Math.round(frame.y+y*frame.h/s.h);
    ids.push('<p:sldId id="'+(256+i)+'" r:id="rId'+(i+2)+'"/>');
    links.push(['slide',file]);
    let body='',shapeId=1;
    for(const l of s.layers){
      if(l.hidden||!l.w||!l.h)continue;
      if(l.type==='panel'||(l.type==='text'&&l.text?.trim())){
        body+=nativeShape(l,++shapeId,X,Y,frame.w/s.w,frame.h/s.h);
        continue;
      }
      if(!l.canvas)continue;
      const id=++shapeId,img='media/layer'+(++media)+'.png',relId=refs.push(['image','../'+img]);
      const source=sourcePicture(l),geo=source||l;
      zip.file('ppt/'+img,source?.bytes||await (await blobOf(l.canvas)).arrayBuffer(),{compression:'STORE'});
      const x=X(geo.x),y=Y(geo.y),w=Math.max(1,X(geo.x+geo.w)-x),h=Math.max(1,Y(geo.y+geo.h)-y);
      const angle=Math.round((source?.rotation||0)*60000);
      body+='<p:pic><p:nvPicPr><p:cNvPr id="'+id+'" name="'+safe(l.name||'개체 '+id)+'" descr="JiniLayer:'+(l.nativeTable?'table':['text','background'].includes(l.type)?l.type:'object')+'"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rId'+relId+'"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm rot="'+angle+'"><a:off x="'+x+'" y="'+y+'"/><a:ext cx="'+w+'" cy="'+h+'"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>';
    }
    add('ppt/'+file,'<p:sld'+xmlns+'>'+openTree+body+closeTree+override+'</p:sld>','presentationml.slide');
    rels('ppt/'+file,refs);
    progress(i+1,slides.length);
  }
  add('ppt/presentation.xml','<p:presentation'+xmlns+' autoCompressPictures="0"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>'+ids.join('')+'</p:sldIdLst><p:sldSz cx="'+cx+'" cy="'+cy+'"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>','presentationml.presentation.main');
  rels('ppt/presentation.xml',links);
  add('[Content_Types].xml','<Types xmlns="'+pkg+'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'+types.join('')+'</Types>');
  return zip.generateAsync({type:'blob',mimeType:'application/vnd.openxmlformats-officedocument.presentationml.presentation'});
}

const list=(e,k)=>Array.from(e?.children||[]).filter(v=>!k||v.localName===k);
const first=(e,k)=>list(e,k)[0],inside=(e,k)=>e?.getElementsByTagNameNS('*',k)[0];
const attr=(e,k,d='')=>e?.getAttribute(k)??d,num=(e,k,d=0)=>Number(attr(e,k,d)),yes=(e,k)=>['1','true'].includes(attr(e,k)),rid=(e,k='id')=>e?.getAttributeNS(r,k)||attr(e,'r:'+k);
const canvas=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c;};
const clamp=(v,l,h)=>Math.min(h,Math.max(v,l));
const fileRel=f=>f.slice(0,f.lastIndexOf('/')+1)+'_rels/'+f.split('/').pop()+'.rels';
function pathOf(file,target){
  let seg=target.startsWith('/')?[]:file.split('/').slice(0,-1);
  for(const part of target.split('/'))if(part==='..')seg.pop();else if(part&&part!=='.')seg.push(part);
  return seg.join('/');
}
function resources(zip){
  const cache=new Map();
  async function xml(f){
    if(!f||!zip.file(f))return;
    if(!cache.has(f)){
      let body=await zip.file(f).async('string');
      if(/<!DOCTYPE/i.test(body))throw Error('지원하지 않는 XML 형식입니다.');
      const root=new DOMParser().parseFromString(body,'application/xml').documentElement;
      if(root.localName==='parsererror')throw Error('PPTX의 내부 XML을 읽을 수 없습니다.');
      cache.set(f,root);
    }
    return cache.get(f);
  }
  async function get(f){
    const out={root:await xml(f),refs:new Map()};
    if(f)for(const rel of list(await xml(fileRel(f)),'Relationship')){
      if(attr(rel,'TargetMode')==='External')continue;
      const t=pathOf(f,attr(rel,'Target'));
      let path=t;
      try{if(!zip.file(t))path=decodeURIComponent(t);}catch{}
      out.refs.set(attr(rel,'Id'),path);
      const kind=attr(rel,'Type').split('/').pop();
      if(['theme','slideLayout','slideMaster'].includes(kind))out[kind]=path;
    }
    return out;
  }
  async function image(owner,fill){
    const f=owner.refs.get(rid(first(fill,'blip'),'embed'));
    if(!f||!zip.file(f))return;
    const ext=f.toLowerCase().split('.').pop();
    const mime={jpg:'jpeg',jpeg:'jpeg',png:'png',gif:'gif',bmp:'bmp',webp:'webp',svg:'svg+xml',avif:'avif'}[ext];
    if(!mime)return;
    const bytes=await zip.file(f).async('uint8array');
    const url=URL.createObjectURL(new Blob([bytes],{type:'image/'+mime}));
    try{
      const img=new Image();img.src=url;await img.decode();
      if(mime==='png'&&bytes[0]===137&&bytes[1]===80&&bytes[2]===78&&bytes[3]===71)img.png=bytes;
      if(img.naturalWidth&&img.naturalHeight)return img;
    }catch{}finally{URL.revokeObjectURL(url);}
  }
  return {get,image};
}
function color(e,colors,defaultColor='#000000'){
  if(!e)return defaultColor;
  const c=list(e).find(n=>['srgbClr','schemeClr','sysClr','prstClr'].includes(n.localName));
  if(!c)return defaultColor;
  let v=attr(c,'lastClr',attr(c,'val'));
  if(c.localName==='schemeClr')v=colors[v];
  if(c.localName==='prstClr')v=({white:'FFFFFF',red:'FF0000',black:'000000',blue:'0000FF',green:'008000',yellow:'FFFF00'})[v];
  if(!v||!/^[0-9a-fA-F]{6}$/.test(v))return defaultColor;
  let rgb=v.match(/../g).map(x=>parseInt(x,16)),alpha=1;
  for(const op of list(c)){
    const t=num(op,'val')/100000;
    if(op.localName==='alpha')alpha=t;
    if(['lumMod','shade'].includes(op.localName))rgb=rgb.map(z=>z*t);
    if(op.localName==='lumOff')rgb=rgb.map(z=>z+255*t);
    if(op.localName==='tint')rgb=rgb.map(z=>z*t+255*(1-t));
  }
  return 'rgba('+rgb.map(z=>clamp(Math.round(z),0,255)).join(',')+','+alpha+')';
}
function paint(ctx,props,colors,w,h,ref){
  if(first(props,'noFill'))return null;
  if(first(props,'solidFill'))return color(first(props,'solidFill'),colors);
  const grad=first(props,'gradFill');
  if(grad){
    const t=num(first(grad,'lin'),'ang')*Math.PI/10800000,dx=Math.cos(t),dy=Math.sin(t),len=(Math.abs(dx*w)+Math.abs(dy*h))/2;
    const g=ctx.createLinearGradient(w/2-dx*len,h/2-dy*len,w/2+dx*len,h/2+dy*len);
    for(const gs of list(first(grad,'gsLst'),'gs'))g.addColorStop(clamp(num(gs,'pos')/100000,0,1),color(gs,colors));
    return g;
  }
  return ref&&num(ref,'idx')?color(ref,colors,null):null;
}
function bitmap(ctx,img,fill,w,h){
  const src=first(fill,'srcRect'),dst=inside(fill,'fillRect');
  const rect=(e,W,H)=>[W*num(e,'l')/1e5,H*num(e,'t')/1e5,W*(1-(num(e,'l')+num(e,'r'))/1e5),H*(1-(num(e,'t')+num(e,'b'))/1e5)];
  ctx.save();
  ctx.globalAlpha*=num(inside(fill,'alphaModFix'),'amt',1e5)/1e5;
  ctx.imageSmoothingQuality='high';
  ctx.drawImage(img,...rect(src,img.naturalWidth,img.naturalHeight),...rect(dst,w,h));
  ctx.restore();
}

// 슬라이드 좌표에서 오프셋과 회전, 그룹 내부 스케일을 함께 보존한다.
function geometry(n,base,k,fallback){
  const tr=first(first(n,'spPr')||first(n,'grpSpPr'),'xfrm')||first(n,'xfrm')||inside(fallback,'xfrm');
  if(!tr)return;
  const off=first(tr,'off'),ext=first(tr,'ext'),x=num(off,'x')*k,y=num(off,'y')*k,w=num(ext,'cx')*k,h=num(ext,'cy')*k;
  const m=base.translate(x+w/2,y+h/2).rotate(num(tr,'rot')/60000).scale(yes(tr,'flipH')?-1:1,yes(tr,'flipV')?-1:1).translate(-w/2,-h/2);
  if(n.localName==='grpSp'){
    const co=first(tr,'chOff'),ce=first(tr,'chExt');
    return {m:m.scale(w/(num(ce,'cx')*k)||1,h/(num(ce,'cy')*k)||1).translate(-num(co,'x')*k,-num(co,'y')*k)};
  }
  return {m,w,h};
}
function shapePath(props,w,h){
  const geom=first(props,'prstGeom'),name=attr(geom,'prst'),path=new Path2D();
  const poly=pts=>{for(let i=0;i<pts.length;i+=2)path[i?'lineTo':'moveTo'](pts[i]*w,pts[i+1]*h);path.closePath();};
  if(name==='ellipse')path.ellipse(w/2,h/2,w/2,h/2,0,0,Math.PI*2);
  else if(name==='roundRect'){
    const radius=Number(attr(inside(geom,'gd'),'fmla','val 16667').split(' ').pop());
    path.roundRect(0,0,w,h,Math.max(0,Math.min(w,h)*radius/100000));
  }
  else if(name==='line'||name==='straightConnector1'){path.moveTo(0,0);path.lineTo(w,h);}
  else if(name==='triangle')poly([0.5,0,1,1,0,1]);
  else if(name==='rtTriangle')poly([0,0,1,1,0,1]);
  else if(name==='diamond')poly([0.5,0,1,0.5,0.5,1,0,0.5]);
  else if(name==='hexagon')poly([0.25,0,0.75,0,1,0.5,0.75,1,0.25,1,0,0.5]);
  else if(name==='chevron')poly([0,0,0.75,0,1,0.5,0.75,1,0,1,0.25,0.5]);
  else if(name==='rightArrow')poly([0,0.25,0.7,0.25,0.7,0,1,0.5,0.7,1,0.7,0.75,0,0.75]);
  else if(first(props,'custGeom')){
    for(const sub of list(inside(props,'pathLst'),'path')){
      const sx=w/num(sub,'w',w),sy=h/num(sub,'h',h);
      for(const op of list(sub)){
        const args=list(op,'pt').flatMap(q=>[num(q,'x')*sx,num(q,'y')*sy]);
        const fn={moveTo:'moveTo',lnTo:'lineTo',cubicBezTo:'bezierCurveTo',quadBezTo:'quadraticCurveTo',close:'closePath'}[op.localName];
        if(fn&&args.every(Number.isFinite))path[fn](...args);
      }
    }
  }else path.rect(0,0,w,h);
  return path;
}
function textRuns(ctx,body,shape,layoutShape,master,colors,w,h,k,meta){
  const bp=first(body,'bodyPr'),lb=first(layoutShape,'txBody'),fallback=first(lb,'bodyPr'),type=attr(inside(shape,'ph'),'type',attr(inside(layoutShape,'ph'),'type'));
  const title=type==='title'||type==='ctrTitle',style=inside(master,title?'titleStyle':type==='body'?'bodyStyle':'otherStyle');
  const inset=(key,d)=>num(bp,key,num(fallback,key,d))*k;
  let x=inset('lIns',91440),y=inset('tIns',45720),W=w-x-inset('rIns',91440),H=h-y-inset('bIns',45720);
  if(W<=0){W=w;x=0;} if(H<=0){H=h;y=0;}
  if(W<=0||H<=0)return;
  const pt=k*12700*clamp(num(first(bp,'normAutofit'),'fontScale',100000)/100000,0.05,1);
  const lines=[],anchor=attr(bp,'anchor',attr(fallback,'anchor','t')),fontRef=first(first(shape,'style'),'fontRef');
  const paragraphs=list(body,'p');
  const spacing=(e,base=0)=>first(e,'spcPts')?num(first(e,'spcPts'),'val')*pt/100:num(first(e,'spcPct'),'val',100000)*base/100000;
  // 값이 확정된 스타일만 저장하고 외부 문서의 관계, 링크 및 매크로는 복사하지 않는다.
  const storeSpace=e=>!e?undefined:first(e,'spcPts')?{px:num(first(e,'spcPts'),'val')*pt/100}:{pct:num(first(e,'spcPct'),'val',100000)};
  Object.assign(meta,{anchor,wrap:attr(bp,'wrap','square')!=='none',insets:[x,y,w-x-W,h-y-H],paragraphs:[]});
  let raw='';
  for(const par of paragraphs){
    const pr=first(par,'pPr'),level='lvl'+(num(pr,'lvl')+1)+'pPr',sources=[pr,first(first(body,'lstStyle'),level),first(first(lb,'lstStyle'),level),first(style,level)].filter(Boolean);
    const align=sources.map(z=>attr(z,'algn')).find(Boolean)||'l';
    const defaults=sources.map(z=>first(z,'defRPr')).filter(Boolean);
    const margin=num(pr,'marL')*k,limit=Math.max(W-margin,W*.25);
    const runs=[];
    for(const node of list(par)){
      if(node.localName==='br'){runs.push(null);continue;}
      const value=first(node,'t')?.textContent;
      if(!value)continue;
      const rp=first(node,'rPr'),styles=[rp,...defaults,first(par,'endParaRPr')].filter(Boolean);
      const find=k=>styles.find(s=>s.hasAttribute(k)),findEl=k=>styles.map(s=>first(s,k)).find(Boolean);
      const size=clamp(num(find('sz'),'sz',title?3600:1800)*pt/100,1,4096);
      const fontName=attr(findEl('ea'),'typeface')||attr(findEl('latin'),'typeface');
      const family=window.JiniFonts?.family(fontName)||'JiniSans',weight=yes(find('b'),'b')||/bold|굵게/i.test(fontName)?700:/light/i.test(fontName)?300:400,italic=yes(find('i'),'i');
      const font=/^Arial Black$/i.test(fontName)?'900 '+size+'px "Arial Black", JiniSans':/맑은 고딕|Malgun Gothic/i.test(fontName)?(italic?'italic ':'')+weight+' '+size+'px "Malgun Gothic", JiniSans':/^(바탕|Batang)$/i.test(fontName)?(italic?'italic ':'')+weight+' '+size+'px "Batang", JiniSerif':window.JiniFonts?.font(size,family,weight,italic)||weight+' '+size+'px '+family;
      const ink=color(findEl('solidFill'),colors,color(fontRef,colors,'#'+(colors.tx1||'000000')));
      const tracking=num(find('spc'),'spc')*pt/100;
      runs.push({value,font,size,ink,tracking,weight,italic,family:fontName||family,latin:attr(findEl('latin'),'typeface')||fontName||family,underline:attr(find('u'),'u','none')!=='none'});
    }
    if(raw)raw+='\n';raw+=runs.map(q=>q?.value??'\n').join('');
    let line;
    const begin=()=>{line={runs:[],margin,limit,width:0,size:0,align,before:0,after:0};lines.push(line);};
    const start=lines.length;
    begin();
    const bullet=attr(first(pr,'buChar'),'char');
    if(bullet&&runs[0])runs.unshift({...runs[0],value:bullet+' '});
    meta.paragraphs.push({
      align,margin,lnSpc:storeSpace(first(pr,'lnSpc')),spcBef:storeSpace(first(pr,'spcBef')),spcAft:storeSpace(first(pr,'spcAft')),
      runs:runs.map(v=>v&&({text:v.value,size:v.size,color:v.ink,spacing:v.tracking,weight:v.weight,italic:v.italic,underline:v.underline,latin:v.latin,family:v.family}))
    });
    for(const run of runs){
      if(!run){begin();continue;}
      ctx.font=run.font;
      if('letterSpacing' in ctx)ctx.letterSpacing=run.tracking+'px';
      // 원문 단락 수에 맞는 높이만 있는 글상자에서는 추가 줄바꿈을 만들지 않는다.
      const wrap=attr(bp,'wrap','square')!=='none'&&!first(bp,'normAutofit')&&H>run.size*(paragraphs.length+1)*1.025;
      const values=wrap?run.value.split(/(\s+)/u).flatMap(word=>ctx.measureText(word).width>limit*1.04&&/[가-힣]/.test(word)?[...word]:[word]):[run.value];
      for(const value of values){
        if(!value)continue;
        const width=ctx.measureText(value).width;
        if(wrap&&line.width&&line.width+width>limit*1.025&&value.trim())begin();
        line.runs.push({...run,value,width});line.width+=width;line.size=Math.max(line.size,run.size);
      }
    }
    for(let i=start;i<lines.length;i++){
      const row=lines[i];row.size||=num(first(par,'endParaRPr'),'sz',1800)*pt/100;
      row.height=spacing(first(pr,'lnSpc'),row.size*1.16);
    }
    lines[start].before=spacing(first(pr,'spcBef'));line.after=spacing(first(pr,'spcAft'));
  }
  if(!raw.trim())return;
  const total=lines.reduce((sum,row)=>sum+row.height+row.before+row.after,0);
  const ratio=attr(inside(shape,'cNvPr'),'descr')==='JiniLayer:text'?1:lines.reduce((v,row)=>Math.min(v,row.limit/(row.width||1)),Math.min(1,H/Math.max(1,total)));
  // 미리보기에서 축소한 글자는 내보낸 뒤에도 같은 행 너비와 간격을 유지한다.
  if(ratio<.99995)for(const par of meta.paragraphs){
    for(const run of par.runs)if(run){run.size*=ratio;run.spacing*=ratio;}
    for(const key of ['lnSpc','spcBef','spcAft'])if(par[key]?.px)par[key].px*=ratio;
  }
  y+=(H-total*ratio)*(anchor==='ctr'?0.5:anchor==='b'?1:0);
  ctx.save();
  ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();
  for(const line of lines){
    let left=x+line.margin+(line.limit-line.width*ratio)*(line.align==='ctr'?0.5:line.align==='r'?1:0);
    y+=line.before*ratio;
    const baseline=y+ratio*(line.height/2+line.size*.345);
    ctx.save();ctx.translate(left,baseline);ctx.scale(ratio,ratio);
    for(const run of line.runs){
      if('letterSpacing' in ctx)ctx.letterSpacing=run.tracking+'px';
      ctx.font=run.font;ctx.fillStyle=run.ink;ctx.fillText(run.value,0,0);
      if(run.underline)ctx.fillRect(0,run.size*.1,run.width,Math.max(run.size*.05,1));
      ctx.translate(run.width,0);
    }
    ctx.restore();
    y+=(line.after+line.height)*ratio;
  }
  ctx.restore();
  meta.text=raw;
  return raw;
}
function trim(layer){
  const {canvas:c}=layer,w=c.width,h=c.height,ctx=c.getContext('2d'),pixels=ctx.getImageData(0,0,w,h).data;
  let left=w,top=h,right=-1,bottom=-1;
  for(let y=0;y<h;y++){
    for(let x=0,i=4*y*w+3;x<w;x++,i+=4){
      if(!pixels[i])continue;
      if(x<left)left=x;if(x>right)right=x;
      if(y<top)top=y;if(y>bottom)bottom=y;
    }
  }
  if(right<0){c.width=c.height=1;return;}
  if(left===0&&top===0&&right+1===w&&bottom+1===h)return layer;
  const cropped=canvas(right-left+1,bottom-top+1);
  cropped.getContext('2d').drawImage(c,-left,-top);c.width=c.height=1;
  return {...layer,x:layer.x+left,y:layer.y+top,w:cropped.width,h:cropped.height,canvas:cropped};
}
function bounded(w,h,m,W,H,pad=1){
  const pts=[[0,0],[w,0],[0,h],[w,h]].map(([x,y])=>m.transformPoint({x,y}));
  const xs=pts.map(z=>z.x),ys=pts.map(z=>z.y);
  const x=Math.max(0,Math.floor(Math.min(...xs)-pad+1e-6)),y=Math.max(0,Math.floor(Math.min(...ys)-pad+1e-6));
  const width=Math.min(W,Math.ceil(Math.max(...xs)+pad-1e-6))-x,height=Math.min(H,Math.ceil(Math.max(...ys)+pad-1e-6))-y;
  if(!(width>0&&height>0))return;
  const c=canvas(width,height),ctx=c.getContext('2d',{willReadFrequently:true});
  ctx.translate(-x,-y);ctx.transform(m.a,m.b,m.c,m.d,m.e,m.f);
  return {ctx,layer:{x,y,w:width,h:height,canvas:c}};
}

const shapes=n=>list(n).flatMap(el=>{
  if(el.localName==='AlternateContent')return shapes(first(el,'Fallback')||first(el,'Choice'));
  if(!['pic','sp','grpSp','cxnSp','graphicFrame'].includes(el.localName)||yes(inside(el,'cNvPr'),'hidden'))return [];
  return [el];
});
const tree=o=>first(first(o?.root,'cSld'),'spTree');
const bgProps=o=>first(first(o?.root,'cSld'),'bg');
const equalBox=(g,w,h,tol=.02)=>g&&g.m.a===1&&g.m.d===1&&Math.abs(g.m.e)<w*tol&&Math.abs(g.m.f)<h*tol&&Math.abs(g.w-w)<w*tol&&Math.abs(g.h-h)<h*tol;
function rectangular(prop){
  if(!first(prop,'custGeom'))return attr(first(prop,'prstGeom'),'prst','rect')==='rect';
  const paths=list(inside(prop,'pathLst'),'path');
  if(paths.length!==1)return false;
  const path=paths[0],w=num(path,'w'),h=num(path,'h');
  const points=list(path).filter(t=>t.localName!=='close');
  return w>0&&h>0&&(points.length===4||points.length===5)&&points.every((cmd,i)=>{
    const pt=first(cmd,'pt');
    return pt&&num(pt,'x')===[0,w,w,0,0][i]&&num(pt,'y')===[0,0,h,h,0][i];
  });
}
function getColors(master,layout,owner,theme){
  const colors={...themeColors};
  for(const node of list(inside(theme,'clrScheme'))){
    const c=first(node),value=attr(c,'lastClr',attr(c,'val'));
    if(/^[0-9A-Fa-f]{6}$/.test(value))colors[node.localName]=value;
  }
  const map=inside(owner,'overrideClrMapping')||inside(layout,'overrideClrMapping')||first(master,'clrMap');
  for(const [k,d] of Object.entries({bg1:'lt1',bg2:'lt2',tx1:'dk1',tx2:'dk2'}))colors[k]=colors[attr(map,k,d)]||colors[d];
  return colors;
}
async function render(doc,path,emuW,emuH){
  const owner=await doc.get(path),layout=await doc.get(owner.slideLayout),master=await doc.get(layout.slideMaster);
  if(!owner.root)throw Error('PPTX에서 일부 슬라이드를 찾지 못했습니다.');
  const colors=getColors(master.root,layout.root,owner.root,(await doc.get(master.theme||'ppt/theme/theme1.xml')).root);
  const nodes=shapes(tree(owner)),bgOwner=[owner,layout,master].find(o=>bgProps(o)),bg=bgProps(bgOwner),props=first(bg,'bgPr'),bgFill=first(props,'blipFill');
  const base=new DOMMatrix(),warnings=[];
  let one=nodes[0],g=one&&geometry(one,base,1),fill=first(one,'blipFill')||first(first(one,'spPr'),'blipFill');
  const showLayout=!['0','false'].includes(attr(owner.root,'showMasterSp'));
  const showMaster=showLayout&&!['0','false'].includes(attr(layout.root,'showMasterSp'));
  const inherited=showLayout&&[layout,...(showMaster?[master]:[])].some(o=>shapes(tree(o)).some(n=>!inside(n,'ph')));
  const marked=attr(inside(one,'cNvPr'),'descr').startsWith('JiniLayer:');
  let hasFlat=!marked&&!inherited&&nodes.length===1&&fill&&equalBox(g,emuW,emuH)&&!inside(one,'t')&&rectangular(first(one,'spPr'));
  if(!nodes.length&&bgFill&&!inherited){hasFlat=true;fill=bgFill;g=null;}
  const fullFirst=fill&&equalBox(g,emuW,emuH,.002);
  const firstBitmap=(hasFlat||fullFirst)?await doc.image(g?owner:bgOwner,fill):null;
  const image=hasFlat?firstBitmap:null;
  let w=Math.min(1920,Math.round(3400*emuW/emuH)),h=Math.round(w*emuH/emuW),frame;
  if(firstBitmap&&fullFirst&&Math.abs(firstBitmap.naturalHeight/firstBitmap.naturalWidth-emuH/emuW)<.001){
    w=Math.min(2560,firstBitmap.naturalWidth,Math.round(3840*emuW/emuH));
    h=Math.round(w*emuH/emuW);
  }
  if(image){
    w=Math.min(image.naturalWidth,2560,Math.round(3840*emuW/emuH));
    h=Math.round(w*emuH/emuW);
    const noCrop=!['l','r','t','b'].some(v=>num(first(fill,'srcRect'),v)||num(inside(fill,'fillRect'),v));
    if(noCrop&&Math.abs(w*image.naturalHeight/image.naturalWidth-h)<h*.025){
      h=Math.round(w*image.naturalHeight/image.naturalWidth);
      if(g)frame={x:g.m.e,y:g.m.f,w:g.w,h:g.h};
    }
  }
  if(!(w>=1&&h>=1&&w*h<=14000000))throw Error('유효하지 않은 슬라이드 크기입니다.');
  const k=w/emuW,layers=[],original=canvas(w,h),output=original.getContext('2d');
  const back=image?original:canvas(w,h),ctx=back.getContext('2d');
  ctx.fillStyle=paint(ctx,props,colors,w,h)||color(first(bg,'bgRef'),colors,'#'+colors.bg1);
  ctx.fillRect(0,0,w,h);
  if(bgFill&&!(hasFlat&&!g)){
    const im=await doc.image(bgOwner,bgFill);
    if(im)bitmap(ctx,im,bgFill,w,h);else warnings.push('배경 그림 형식');
  }
  if(image)bitmap(ctx,image,fill,w,h);
  layers.push({name:'배경',type:'background',bitmap:!!bgFill||!!image,canvas:back,x:0,y:0,w,h});
  const slide={w,h,emuW,emuH,frame,layers,flat:!!image,original,warnings};
  if(image)return slide;
  const phs=shapes(tree(layout)).filter(e=>inside(e,'ph'));
  function commit(layer){
    const result=trim(layer);
    if(result){
      if(result.native){
        const n=result.native;
        Object.assign(n,{x:result.x,y:result.y,w:result.w,h:result.h,box:result.box});
        const mx=n.scaleX||1,my=n.scaleY||1;
        if(n.insets)n.insets=n.insets.map((a,i)=>a*(i%2?my:mx));
        for(const par of n.paragraphs||[]){
          par.margin*=mx;
          for(const key of ['lnSpc','spcBef','spcAft'])if(par[key]?.px)par[key].px*=my;
          for(const run of par.runs)if(run){run.size*=my;run.spacing*=mx;}
        }
      }
      layers.push(result);
      return result;
    }
  }
  async function visit(n,o,base,isMaster=false){
    const ph=inside(n,'ph'),phNode=ph&&phs.find(z=>num(inside(z,'ph'),'idx')===num(ph,'idx'));
    if(isMaster&&ph)return;
    const geom=geometry(n,base,k,phNode);
    if(!geom)return;
    const {m,w:W,h:H}=geom;
    if(n.localName==='grpSp'){
      for(const child of shapes(n))await visit(child,o,m,isMaster);
      return;
    }
    const prop=first(n,'spPr'),style=first(n,'style'),nv=inside(n,'cNvPr');
    const title=attr(nv,'name')||'개체 '+layers.length;
    const blip=first(n,'blipFill')||first(prop,'blipFill'),line=first(prop,'ln');
    // transformPoint()가 CSS 픽셀을 반올림하는 환경에서도 EMU 정밀도를 유지한다.
    const rotation=Math.atan2(m.b,m.a)*180/Math.PI,mid={x:m.e+(m.a*W+m.c*H)/2,y:m.f+(m.b*W+m.d*H)/2};
    const localOff=first(first(prop,'xfrm'),'off');
    if(base.isIdentity&&localOff){mid.x=num(localOff,'x')*k+W/2;mid.y=num(localOff,'y')*k+H/2;}
    const dw=W*Math.hypot(m.a,m.b),dh=H*Math.hypot(m.c,m.d);
    const box={x:mid.x-dw/2,y:mid.y-dh/2,w:dw,h:dh,rotation};
    // 투명 자유형 PNG의 원래 픽셀 격자와 투명 여백까지 보존한다.
    const exactGrid=blip&&rotation===0&&m.a===1&&m.d===1&&[m.e,m.f,W,H].every(z=>Math.abs(z-Math.round(z))<.0001);
    const lw=num(line,'w',12700)*k;
    const xy=bounded(W,H,m,w,h,exactGrid&&!line?0:lw+1);
    if(!xy)return;
    const {layer,ctx:brush}=xy;
    if(n.localName==='graphicFrame'){
      const tableStart=layers.length,table=inside(n,'tbl');
      if(!table){warnings.push('차트·SmartArt 등 미지원 개체');return;}
      const widths=list(first(table,'tblGrid'),'gridCol').map(col=>num(col,'w')*k);
      let y=0,ri=0;
      const trs=list(table,'tr'),nativeCells=slide.nativeCells??=[];
      const tableId=slide.nativeTables=(slide.nativeTables||0)+1;
      for(const row of trs){
        const rowH=num(row,'h')*k;
        let x=0,j=0;
        for(const tc of list(row,'tc')){
          const ci=j++,step=widths[ci]||0,cell=first(tc,'tcPr');
          if(yes(tc,'hMerge')||yes(tc,'vMerge')){x+=step;continue}
          const tw=widths.slice(ci,ci+Math.max(1,num(tc,'gridSpan',1))).reduce((a,b)=>a+b,0);
          const th=trs.slice(ri,ri+Math.max(1,num(tc,'rowSpan',1))).reduce((a,b)=>a+num(b,'h')*k,0);
          brush.save();brush.translate(x,y);
          brush.fillStyle=paint(brush,cell,colors,tw,th)||'#ffffff';brush.fillRect(0,0,tw,th);
          brush.strokeStyle='#c5ccd5';brush.strokeRect(0,0,tw,th);brush.restore();
          const bounds=bounded(tw,th,m.translate(x,y),w,h);
          if(bounds){
            const native={scaleX:Math.hypot(m.a,m.b),scaleY:Math.hypot(m.c,m.d)};
            const text=textRuns(bounds.ctx,first(tc,'txBody'),tc,null,master.root,colors,tw,th,k,native);
            const c=m.transformPoint({x:x+tw/2,y:y+th/2}),cw=tw*native.scaleX,ch=th*native.scaleY;
            const gridCell={x:c.x-cw/2,y:c.y-ch/2,w:cw,h:ch,table:tableId-1,row:ri,col:ci};
            nativeCells.push(gridCell);
            if(text)commit({...bounds.layer,cell:gridCell,type:'text',name:text.slice(0,40),text,native,box:{x:c.x-cw/2,y:c.y-ch/2,w:cw,h:ch,rotation}});
          }
          x+=step;
        }
        y+=rowH;ri++;
      }
      const tableLayer=trim({...layer,name:title,type:'object',nativeTable:true});
      if(tableLayer)layers.splice(tableStart,0,tableLayer);
      return;
    }
    const path=shapePath(prop,W,H),f=paint(brush,prop,colors,W,H,first(style,'fillRef')),stroke=paint(brush,line,colors,W,H,first(style,'lnRef'));
    let sourcePNG;
    if(f){brush.fillStyle=f;brush.fill(path);}
    if(blip){
      const img=(n===one&&firstBitmap)||await doc.image(o,blip);
      if(img){
        brush.save();brush.clip(path);bitmap(brush,img,blip,W,H);brush.restore();
        if(img.png&&!stroke&&!f&&rectangular(prop)&&!first(blip,'tile')&&!list(first(blip,'blip')).length&&
           !['l','r','t','b'].some(key=>num(first(blip,'srcRect'),key)||num(inside(blip,'fillRect'),key))&&
           m.a*m.d-m.b*m.c>0&&Math.abs(m.a*m.c+m.b*m.d)<1e-6&&
           [[0,0],[W,0],[W,H],[0,H]].every(([x,y])=>{
             const pt=m.transformPoint({x,y});return pt.x>=-.01&&pt.y>=-.01&&pt.x<=w+.01&&pt.y<=h+.01;
           }))sourcePNG=img;
      }else warnings.push('외부 링크 또는 지원하지 않는 이미지');
    }
    if(stroke&&lw>0){brush.strokeStyle=stroke;brush.lineWidth=lw;brush.stroke(path);}
    const txt=first(n,'txBody');
    if(blip||f||stroke){
      const desc=attr(nv,'descr'),full=equalBox(geom,w,h,.002);
      if(!isMaster&&layers.length===1&&full&&rectangular(prop)&&(blip||f)&&desc!=='JiniLayer:object'&&desc!=='JiniLayer:text'){
        ctx.drawImage(layer.canvas,layer.x,layer.y);layer.canvas.width=1;
        if(blip)layers[0].bitmap=true;
        if(sourcePNG&&!bgFill&&Math.abs(dw-w)<.01&&Math.abs(dh-h)<.01)rememberPicture(layers[0],sourcePNG,box);
      }else{
        const taggedBg=desc==='JiniLayer:background';if(taggedBg&&layers.length===1&&!bgFill)layers.shift();const item={...layer,name:title,type:taggedBg?'background':desc==='JiniLayer:text'?'text':'object',box};
        item.bitmap=!!blip;item.nativeTable=desc==='JiniLayer:table';
        const geo=first(prop,'prstGeom');
        if(!blip&&attr(geo,'prst')==='roundRect'&&typeof f==='string'&&(!stroke||typeof stroke==='string')){
          const rounded=Number(attr(inside(geo,'gd'),'fmla','val 16667').split(' ').pop()),fillInfo=inkParts(f);
          item.type='panel';item.native={};
          item.panel={radius:Math.min(dw,dh)*rounded/1e5,opacity:fillInfo.opacity,color:'#'+fillInfo.hex,stroke,strokeWidth:lw};
        }
        if(sourcePNG||exactGrid&&!line)layers.push(item);else commit(item);
        if(sourcePNG)rememberPicture(item,sourcePNG,box);
      }
    }else layer.canvas.width=1;
    if(txt&&inside(txt,'t')){
      const box=bounded(W,H,m,w,h);
      if(!box)return;
      const native={scaleX:Math.hypot(m.a,m.b),scaleY:Math.hypot(m.c,m.d)};
      const text=textRuns(box.ctx,txt,n,phNode,master.root,colors,W,H,k,native);
      if(text)commit({...box.layer,name:text.trim().slice(0,60),type:'text',text,native,box:{x:mid.x-dw/2,y:mid.y-dh/2,w:dw,h:dh,rotation}});
    }
  }
  if(!['0','false'].includes(attr(owner.root,'showMasterSp'))){
    if(!['0','false'].includes(attr(layout.root,'showMasterSp')))for(const node of shapes(tree(master)))await visit(node,master,base,true);
    for(const node of shapes(tree(layout)))await visit(node,layout,base,true);
  }
  for(const node of nodes)await visit(node,owner,base);
  for(const layer of layers)output.drawImage(layer.canvas,layer.x,layer.y);
  return slide;
}
async function read(file,progress=()=>{}){
  if(!window.JSZip)throw Error('PPTX 모듈을 불러오지 못했습니다.');
  let zip;
  try{zip=await JSZip.loadAsync(file.arrayBuffer?await file.arrayBuffer():file);}
  catch{throw Error('파일을 열 수 없습니다. 암호가 없는 PPTX를 선택해 주세요.');}
  let total=0;
  for(const entry of Object.values(zip.files)){
    const size=entry._data?.uncompressedSize||0;
    total+=size;
    if(size>268435456||total>1073741824||(/\.xml$/i.test(entry.name)&&size>33554432))throw Error('압축 해제한 파일이 너무 큽니다. 슬라이드를 나누어 주세요.');
  }
  const doc=resources(zip),pres=await doc.get('ppt/presentation.xml');
  if(!pres.root)throw Error('올바른 PowerPoint 파일이 아닙니다.');
  const ids=list(first(pres.root,'sldIdLst'),'sldId'),size=first(pres.root,'sldSz'),emuW=num(size,'cx',12192000),emuH=num(size,'cy',6858000);
  if(!ids.length)throw Error('슬라이드가 없습니다.');
  if(!emuW||!emuH)throw Error('슬라이드 크기를 확인해 주세요.');
  await window.JiniFonts?.ready();
  const slides=[];
  for(const id of ids){
    const slide=await render(doc,pres.refs.get(rid(id)),emuW,emuH);
    slides.push(slide);progress(slides.length,ids.length);
    await new Promise(resolve=>setTimeout(resolve,0));
  }
  return slides;
}
window.Office=Object.freeze({read,write});
})();

'use strict';
let api,M;
async function boot(){
 try{importScripts('tesseract-core-simd-lstm.wasm.js')}catch{importScripts('tesseract-core-lstm.wasm.js')}
 try{M=await TesseractCore({TesseractProgress:()=>{}})}catch{importScripts('tesseract-core-lstm.wasm.js');M=await TesseractCore({TesseractProgress:()=>{}})}
 await Promise.all(['kor','eng'].map(async lang=>{
 const file=lang+'.traineddata',r=await fetch(file,{cache:'force-cache'});
 if(!r.ok)throw Error(file+' HTTP '+r.status);
 const raw=new Uint8Array(await r.arrayBuffer());
 if(raw.length!==(lang==='kor'?1677415:4113088))throw Error(file+' 용량 오류');
 M.FS.writeFile('/'+file,raw)
 }));
 api=new M.TessBaseAPI();
 if(api.Init(null,'kor+eng',1,null)!==0)throw Error('한글·영문 모델을 읽을 수 없습니다.');
 api.SetVariable('user_defined_dpi','250');
 api.SetVariable('preserve_interword_spaces','1');
}
onmessage=async ({data})=>{
 try{
 if(!api)await boot();
 if(data.bytes){
 M.FS.writeFile('/input',new Uint8Array(data.bytes));
 api.SetVariable('tessedit_pageseg_mode',String(data.mode||11));
 if(api.SetImageFile(1,0)===1)throw Error('이미지를 읽지 못했습니다.');
 api.Recognize(null);
 let tsv=api.GetTSVText(0);
 api.Clear();M.FS.unlink('/input');
 postMessage({tsv});
 }else postMessage({ready:true})
 }catch(e){postMessage({error:String(e?.message||e)})}
};
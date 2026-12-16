/* Thorsten-Stimme direkt im Browser (Piper, läuft komplett auf dem Gerät).
   Dateien liegen alle hier im Ordner tts/, es wird nichts von fremden Servern geladen. */
(function(){
  const BASE=new URL(".",document.currentScript.src).href;
  const CACHE="thorsten-v1";
  let ready=null,cfg=null,sess=null,phon=null,busy=Promise.resolve();
  async function getBuf(name,onProg){let c=null;try{c=await caches.open(CACHE);const hit=await c.match(BASE+name);if(hit)return await hit.arrayBuffer()}catch(e){}
    const r=await fetch(BASE+name);if(!r.ok)throw new Error("load "+name);const total=+r.headers.get("Content-Length")||0;
    const rd=r.body.getReader();const parts=[];let got=0;for(;;){const {done,value}=await rd.read();if(done)break;parts.push(value);got+=value.length;onProg&&onProg(got,total)}
    const blob=new Blob(parts);try{c&&await c.put(BASE+name,new Response(blob))}catch(e){}return await blob.arrayBuffer()}
  function loadScript(src){return new Promise((res,rej)=>{if(window.ort)return res();const s=document.createElement("script");s.src=src;s.onload=res;s.onerror=rej;document.head.appendChild(s)})}
  let dataBuf=null,wasmBuf=null;
  function load(onProg){if(ready)return ready;ready=(async()=>{
    await loadScript(BASE+"ort.wasm.min.js");ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=BASE;
    const prog={};const tick=(k)=>(g,t)=>{prog[k]=[g,t];if(onProg){let a=0,b=0;for(const v of Object.values(prog)){a+=v[0];b+=v[1]}onProg(a,b)}};
    cfg=JSON.parse(new TextDecoder().decode(await getBuf("thorsten.onnx.json")));
    const [model,d,w]=await Promise.all([getBuf("thorsten.onnx",tick("m")),getBuf("piper_phonemize.data",tick("d")),getBuf("piper_phonemize.wasm",tick("w"))]);
    dataBuf=d;wasmBuf=w;
    sess=await ort.InferenceSession.create(model,{executionProviders:["wasm"]});
    phon=(await import(BASE+"piper-phonemize.js")).createPiperPhonemize;return true})();
    ready.catch(()=>{ready=null});return ready}
  function phonemes(text){return new Promise((resolve,reject)=>{phon({
      print:d=>{try{resolve(JSON.parse(d).phoneme_ids)}catch(e){reject(e)}},printErr:m=>{},
      getPreloadedPackage:(n)=>dataBuf.slice(0),instantiateWasm:(imports,cb)=>{WebAssembly.instantiate(wasmBuf,imports).then(r=>cb(r.instance));return {}},
      locateFile:u=>BASE+(u.endsWith(".wasm")?"piper_phonemize.wasm":u.endsWith(".data")?"piper_phonemize.data":u)
    }).then(m=>m.callMain(["-l",cfg.espeak.voice,"--input",JSON.stringify([{text}]),"--espeak_data","/espeak-ng-data"])).catch(reject)})}
  async function synth(text,rate){await load();const ids=await phonemes(text);const inf=cfg.inference;
    const feeds={input:new ort.Tensor("int64",BigInt64Array.from(ids.map(BigInt)),[1,ids.length]),input_lengths:new ort.Tensor("int64",BigInt64Array.from([BigInt(ids.length)])),
      scales:new ort.Tensor("float32",Float32Array.from([inf.noise_scale,inf.length_scale/(rate||1),inf.noise_w]))};
    const out=await sess.run(feeds);return {pcm:out.output.data,rate:cfg.audio.sample_rate}}
  function toWav(pcm,sr){const n=pcm.length,v=new DataView(new ArrayBuffer(44+n*2));const w=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i))};
    w(0,"RIFF");v.setUint32(4,36+n*2,true);w(8,"WAVE");w(12,"fmt ");v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,sr,true);v.setUint32(28,sr*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);w(36,"data");v.setUint32(40,n*2,true);
    for(let i=0;i<n;i++){const s=Math.max(-1,Math.min(1,pcm[i]));v.setInt16(44+i*2,s*32767,true)}return new Blob([v],{type:"audio/wav"})}
  async function wav(text,rate){const parts=text.match(/[^.!?]+[.!?]*/g)||[text];const all=[];let sr=22050;
    for(const p of parts){const t=p.trim();if(!t)continue;const r=await synth(t,rate);sr=r.rate;all.push(r.pcm,new Float32Array(Math.round(sr*.18)))}
    const len=all.reduce((a,b)=>a+b.length,0),m=new Float32Array(len);let o=0;for(const a of all){m.set(a,o);o+=a.length}return toWav(m,sr)}
  async function cached(){try{const c=await caches.open(CACHE);return !!(await c.match(BASE+"thorsten.onnx"))}catch(e){return false}}
  window.ThorstenTTS={load,wav,cached,get ready(){return !!sess}};
})();

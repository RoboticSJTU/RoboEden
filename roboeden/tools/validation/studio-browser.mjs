// Bounded Chromium UI smoke. Start Studio first; supply a Chromium executable.
import {spawn} from 'node:child_process';
import {mkdtemp,rm,writeFile,mkdir} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {once} from 'node:events';
const [bin,url='http://127.0.0.1:8765',out='runs/local/verification']=process.argv.slice(2);
const job=process.env.ROBOEDEN_BROWSER_JOB || 'smoke-cd001-learned';
if (!bin) throw Error('Pass a Chromium executable');
await mkdir(out,{recursive:true});const profile=await mkdtemp(join(resolve(out),'browser-'));
const child=spawn(bin,['--headless','--no-sandbox','--disable-gpu','--no-first-run','--disable-background-networking','--remote-debugging-port=0','--remote-allow-origins=*','--user-data-dir='+profile,'about:blank']);
const delay=ms=>new Promise(r=>setTimeout(r,ms));let socket;
try{
 const address=await new Promise((ok,fail)=>{const t=setTimeout(()=>fail(Error('Chrome startup timed out')),10000);child.stderr.on('data',b=>{const m=b.toString().match(/DevTools listening on (ws:\/\/[^\s]+)/);if(m){clearTimeout(t);ok(m[1])}})});
 const tabs=await(await fetch('http://'+new URL(address).host+'/json/list')).json();socket=new WebSocket(tabs[0].webSocketDebuggerUrl);await once(socket,'open');
 let id=0;const calls=new Map();socket.onmessage=e=>{const m=JSON.parse(e.data);if(calls.has(m.id)){const [ok,err]=calls.get(m.id);calls.delete(m.id);m.error?err(Error(m.error.message)):ok(m.result)}};
 function call(method,params={}){return new Promise((ok,err)=>{let i=++id;calls.set(i,[ok,err]);socket.send(JSON.stringify({id:i,method,params}))})}
 const evalJS=async expression=>(await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})).result.value;
 async function until(expr){for(let i=0;i<60;i++){if(await evalJS(expr))return;await delay(100)}throw Error('Browser condition timed out: '+expr)}
 await call('Emulation.setDeviceMetricsOverride',{width:1366,height:900,deviceScaleFactor:1,mobile:false});
 for(const [path,title] of [['/planning','Online planning.'],['/offline','Offline learning.']]){
  await call('Page.navigate',{url:url+path});await until('document.querySelector("#title")?.textContent==='+JSON.stringify(title)+' && document.querySelector("#scene")?.options.length===4');
  if(path==='/offline'){
   await until("[...document.querySelector('#phase').options].map(o=>o.value).join(',')==='all,capture,reconstruct,tasks,graph,develop'");
   await until("document.querySelector('#phase option[value=graph]').textContent.startsWith('02') && document.querySelector('#phase option[value=develop]').textContent.startsWith('03')");
  }
  if(path==='/planning'){
   await evalJS("document.querySelector('#history').value="+JSON.stringify(job)+";document.querySelector('#history').dispatchEvent(new Event('change'))");
   await until("document.querySelector('#status')?.textContent==='finished' && document.querySelector('figure img')?.naturalWidth>0");
   await until("document.querySelector('#fieldImage')?.naturalWidth>0 && document.querySelectorAll('.plannerCamera img').length===2 && [...document.querySelectorAll('.plannerCamera img')].every(i=>i.naturalWidth>0)");
   const evidence=await(await fetch(url+'/api/jobs/'+job)).json(), external=evidence.planner.calls.at(-1).boxes.find(b=>b.camera==='external').xyxy;
   await until("Number(document.querySelector('[data-camera=external] rect')?.getAttribute('x'))==="+String(external[0]*1000)+" && !document.querySelector('[data-camera=wrist] rect') && document.querySelector('#choice').textContent.includes('view_localized_target')");
   await evalJS("document.querySelector('#timeline button').click();document.querySelector('#moment').value='after';document.querySelector('#moment').dispatchEvent(new Event('change'))");
   await until("!document.querySelector('.plannerCamera rect') && [...document.querySelectorAll('.plannerCamera img')].filter(i=>i.naturalWidth>0 && !i.src.includes('/initial-')).length===2");
   await evalJS("document.querySelector('#follow').click()");
   await until("!!document.querySelector('[data-camera=external] rect') && document.querySelector('#follow').getAttribute('aria-pressed')==='true'");
   await evalJS("document.querySelector('#settings').click()");await until("document.querySelector('dialog').open && !!document.querySelector('[name=model]').value");await evalJS("document.querySelector('#cancel').click()");
  }
  const shot=await call('Page.captureScreenshot',{format:'png'});await writeFile(join(out,path.slice(1)+'.png'),Buffer.from(shot.data,'base64'));
 }
 console.log('Passed: pages, scenes, settings, simulator image, two planner cameras, correct camera/box, post-action frames and timeline follow.');
}finally{socket?.close();const closed=once(child,'close');child.kill('SIGTERM');await closed;await rm(profile,{recursive:true,force:true})}

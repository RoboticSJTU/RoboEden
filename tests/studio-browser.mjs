// Bounded Chromium UI smoke. Start Studio first; supply a Chromium executable.
import {spawn} from 'node:child_process';
import {mkdtemp,rm,writeFile,mkdir} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {once} from 'node:events';
const [bin,url='http://127.0.0.1:8765',out='runs/local/verification']=process.argv.slice(2);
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
  if(path==='/planning'){
   await evalJS("document.querySelector('#history').value='smoke-cd001-learned';document.querySelector('#history').dispatchEvent(new Event('change'))");
   await until("document.querySelector('#status')?.textContent==='finished' && document.querySelector('figure img')?.naturalWidth>0");
   await evalJS("document.querySelector('#settings').click()");await until("document.querySelector('dialog').open && !!document.querySelector('[name=model]').value");await evalJS("document.querySelector('#cancel').click()");
  }
  const shot=await call('Page.captureScreenshot',{format:'png'});await writeFile(join(out,path.slice(1)+'.png'),Buffer.from(shot.data,'base64'));
 }
 console.log('Passed: both pages, four scenes, settings dialog, real evidence and completed job.');
}finally{socket?.close();const closed=once(child,'close');child.kill('SIGTERM');await closed;await rm(profile,{recursive:true,force:true})}

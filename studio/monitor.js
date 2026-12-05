// Keep the field camera live independently from the selected planner decision.
const decisionMonitor=(()=>{
  const get=id=>document.getElementById(id), ns='http://www.w3.org/2000/svg';
  let job='',state,selected=null,signature='',busy=false,worldURL='',etag='',ready=false,done=false;
  function node(tag,text){const n=document.createElement(tag);n.textContent=text;return n}
  function svgNode(tag,attrs){const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n}
  function clear(){
    document.body.classList.remove('monitoring');job='';state=null;selected=null;signature='';etag='';ready=false;done=false;
    get('fieldImage').removeAttribute('src');get('fieldImage').hidden=true;get('fieldWait').hidden=false;
    get('composite').hidden=true;if(worldURL)URL.revokeObjectURL(worldURL);worldURL='';
  }
  async function field(){
    if(!job||busy||document.hidden||(!ready)||(done&&etag))return;
    busy=true;const id=job;
    try{
      const r=await fetch('/artifacts/'+id+'/live.jpg',{cache:'no-store',headers:etag?{'If-None-Match':etag}:{}});
      if(!r.ok||r.status===304||id!==job)return;
      const blob=await r.blob();if(job!==id)return;
      const next=URL.createObjectURL(blob),img=get('fieldImage'),prev=worldURL;
      worldURL=next;img.src=next;img.hidden=false;get('fieldWait').hidden=true;
      if(prev)URL.revokeObjectURL(prev);etag=r.headers.get('ETag')||'';
    }catch{/* Keep the last genuine frame during service interruptions. */}finally{busy=false}
  }
  function drawCamera(cam,frame,boxes){
    const f=node('figure','');f.className='plannerCamera';f.dataset.camera=cam;
    const view=node('div','');view.className='frameLayer';
    const img=node('img','');img.alt='Planner observation: '+cam;img.src='/planner-media/'+job+'/'+encodeURIComponent(frame.media);
    view.append(img);const relevant=boxes.filter(b=>b.camera===cam);
    if(relevant.length){
      const svg=svgNode('svg',{viewBox:'0 0 1000 1000',preserveAspectRatio:'none','aria-label':'Planner boxes on '+cam,role:'img'});
      for(const b of relevant){
        const [x1,y1,x2,y2]=b.xyxy,r=svgNode('rect',{x:x1*1000,y:y1*1000,width:(x2-x1)*1000,height:(y2-y1)*1000,'vector-effect':'non-scaling-stroke'});
        r.append(svgNode('title',{}));r.firstChild.textContent=b.label+' · '+b.xyxy.join(', ');svg.append(r);
      }view.append(svg);
    }
    const cap=node('figcaption','');cap.append(node('b',cam),node('span',frame.source));f.append(view,cap);return f;
  }
  function render(){
    if(!state)return;const calls=state.calls, last=calls.at(-1),call=selected===null?last:calls.find(c=>c.number===selected);
    const mode=get('moment').value,inputs=mode==='before';
    const frames=call?(inputs?call.before:call.after):state.initial,boxes=call&&inputs?call.boxes:[];
    const key=JSON.stringify([job,mode,selected,calls,frames]);
    if(key===signature)return;signature=key;
    const views=get('plannerViews');views.replaceChildren();
    for(const [camera,frame] of Object.entries(frames))views.append(drawCamera(camera,frame,boxes));
    if(!Object.keys(frames).length)views.append(node('p',call&&!inputs?'No new camera image block was returned by this action.':'Waiting for planner input.'));
    get('choice').textContent=call?'#'+call.number+' · '+(call.label?call.tool+' / '+call.label:call.tool):'Waiting for a decision';
    let text=call?['Tool call: '+call.status,call.receipt?'Skill receipt: '+call.receipt:'',call.target].filter(Boolean).join(' · '):'Camera frames will appear when the initial packet reaches the planner.';
    if(call){
      if(!inputs)text+=' · Post-action images, without decision boxes.';
      else if(!boxes.length)text+=' · No valid image box supplied.';
      else text+=' · '+boxes.map(b=>b.camera+' '+b.label.replaceAll('_',' ')+' ['+b.xyxy.join(', ')+']').join('; ');
    }
    get('choiceInfo').textContent=text;
    get('moment').disabled=!call;
    get('follow').setAttribute('aria-pressed',String(selected===null));
    const strip=get('timeline');strip.replaceChildren();
    for(const c of calls){
      const b=node('button',c.number+' · '+(c.label||c.tool));b.type='button';b.setAttribute('aria-pressed',String(c===call));b.onclick=()=>{selected=c.number;get('moment').value='before';render()};strip.append(b);
    }
  }
  get('moment').onchange=render;
  get('follow').onclick=()=>{selected=null;get('moment').value='before';render()};
  setInterval(field,300);
  return {clear, update(d){
    if(job!==d.id){clear();job=d.id;get('moment').value='before'}
    document.body.classList.add('monitoring');get('composite').hidden=false;
    state=d.planner;ready=d.artifacts.includes('live.jpg');
    const ended=['finished','stopped','failed'].includes(d.status);
    if(ended&&!done)etag='';done=ended;
    get('worldTag').textContent=done?'Last simulator frame':selected===null?'Live field camera':'Live field camera · not rewound';
    render();field();
  }};
})();

/* Expected-path playback. Loaded inside the report's viewer script. */
let playback = null;
let edgeColors = new Map();
let edgeProgresses = new Map();

function stepColor(taskId, fraction) {
 const base = color(taskId).slice(1).match(/../g).map(value => parseInt(value, 16));
 // Interpolate between a light task color and a dark shade of the same color.
 const tint = treeMode() ? .42 : .72;
 return 'rgb('+base.map(value => Math.round((value*(1-tint)+255*tint)*(1-fraction)+value*.42*fraction)).join(',')+')';
}
function prepareStepColors() {
 edgeColors = new Map();edgeProgresses = new Map();
 for(const task of scene.tasks)for(const path of task.paths){
  const edges=scene.edges.filter(edge=>edge.task_id===task.id&&edge.path_id===path.path_id);
  const steps=[...new Set(edges.map(edge=>edge.step.index))].sort((a,b)=>a-b);
  for(const edge of edges){const progress=steps.length>1?steps.indexOf(edge.step.index)/(steps.length-1):1;edgeProgresses.set(edge.id,progress);edgeColors.set(edge.id,stepColor(task.id,progress));}
 }
}
function edgeProgress(edge){return edgeProgresses.get(edge.id)||0;}
function edgeColor(edge){return edgeColors.get(edge.id)||color(edge.task_id);}
function trajectoryEdges(){
 const taskId=Number(byId('play-task').value),pathId=byId('play-path').value;
 return scene.edges.filter(edge=>edge.task_id===taskId&&edge.path_id===pathId&&!isAdditional(edge)).sort((a,b)=>a.step.index-b.step.index||a.id-b.id);
}
function updatePlaybackPaths(){
 const task=scene.tasks.find(task=>task.id===Number(byId('play-task').value));
 byId('play-path').replaceChildren();
 for(const path of task?.paths||[]){const option=document.createElement('option');option.value=path.path_id;option.textContent=path.path_id+((path.complete??task.feasible)?(path.atomic_steps?.length===0?playbackLabels.initialComplete:''):playbackLabels.incomplete);byId('play-path').append(option);}
 updatePlaybackControls();updateStepStrip();
}
function setupPlayback(){
 byId('play-task').replaceChildren();
 for(const task of scene.tasks){const option=document.createElement('option');option.value=task.id;option.textContent='T'+(task.id+1)+' · '+(task.instruction_zh||task.instruction||task.name);byId('play-task').append(option);}
 const first=scene.tasks.find(task=>scene.edges.some(edge=>edge.task_id===task.id&&!isAdditional(edge)));
 if(first)byId('play-task').value=first.id;
 updatePlaybackPaths();
}
function updatePlaybackControls(){
 const edges=trajectoryEdges();byId('play-toggle').disabled=!edges.length;
 byId('play-restart').disabled=!edges.length;byId('play-path').disabled=!byId('play-path').options.length;
 byId('play-toggle').textContent=playback?.running?playbackLabels.pause:playback?.complete?playbackLabels.replay:playback?playbackLabels.resume:playbackLabels.play;
 const task=scene.tasks.find(task=>task.id===Number(byId('play-task').value));
 const path=task?.paths.find(path=>path.path_id===byId('play-path').value);
 if(!playback)byId('play-status').textContent=edges.length?playbackLabels.expectedOnly:task?.feasible===true&&(path?.complete??task?.feasible)===true&&path.atomic_steps?.length===0?playbackLabels.initialGoal:playbackLabels.noActions;
}
function stopPlayback(){
 if(playback)cancelAnimationFrame(playback.frame);
 playback=null;
 world.querySelectorAll('[data-edge]').forEach(element=>{
  const edge=edgeRows[Number(element.dataset.edge)];if(!edge)return;
  element.querySelector('.edge-line').setAttribute('stroke',edgeColor(edge));
  byId('arrow-edge-'+edge.id)?.querySelector('path').setAttribute('fill',edgeColor(edge));
  element.style.setProperty('--step-width',(1.1+2*edgeProgress(edge))+'px');
  const badge=element.querySelector('.edge-step');if(badge){badge.querySelector('circle').setAttribute('stroke',edgeColor(edge));badge.querySelector('text').textContent=edge.step.index;}
 });
 world.querySelectorAll('.playback-dot').forEach(element=>element.remove());
 world.querySelectorAll('.playback-current,.playback-done,.playback-other,.playback-state').forEach(element=>element.classList.remove('playback-current','playback-done','playback-other','playback-state'));
 updatePlaybackControls();updateStepStripProgress();
}
function pausePlayback(){
 if(!playback?.running)return;
 cancelAnimationFrame(playback.frame);playback.running=false;updatePlaybackControls();
}
function startPlayback(restart=false){
 if(playback&&!restart&&!playback.complete){
  if(playback.running){pausePlayback();return;}
  playback.running=true;playback.lastTime=performance.now();updatePlaybackControls();playback.frame=requestAnimationFrame(advancePlayback);return;
 }
 stopPlayback();const edges=trajectoryEdges();if(!edges.length)return;
 // Never invent a transition when a stored sequence is incomplete or malformed.
 if(edges.some((edge,index)=>index>0&&edges[index-1].target!==edge.source)){
  byId('play-status').textContent=playbackLabels.disconnected;return;
 }
 const task=scene.tasks.find(task=>task.id===edges[0].task_id);
 const path=task.paths.find(path=>path.path_id===edges[0].path_id);
 enabled=new Set([edges[0].task_id]);byId('show-outcomes').checked=false;byId('show-operators').checked=true;
 selected=null;updateLegend();defaultPanel();render();
 const placements=new Map(edges.map(edge=>[edge.id,edgePlacement(displayedEdge(edge))]));
 if(edges.some(edge=>!placements.get(edge.id))){byId('play-status').textContent=playbackLabels.missingState;return;}
 playback={edges,placements,index:0,elapsed:0,running:true,complete:false,pathComplete:(path.complete??task.feasible),frame:null,lastTime:performance.now()};
 render();fit();updatePlaybackControls();playback.frame=requestAnimationFrame(advancePlayback);
}
function advancePlayback(now){
 if(!playback?.running)return;
 // Do not skip an entire trajectory when returning from a background tab.
 playback.elapsed+=Math.min(100,now-playback.lastTime)*Number(byId('play-speed').value);playback.lastTime=now;
 const duration=1600;
 while(playback.elapsed>=duration&&!playback.complete){
  playback.elapsed-=duration;
  if(playback.index+1<playback.edges.length)playback.index++;
  else{playback.complete=true;playback.running=false;playback.elapsed=duration;updatePlaybackControls();}
 }
 paintPlayback();if(playback.running)playback.frame=requestAnimationFrame(advancePlayback);
}
function paintPlayback(){
 if(!playback)return;
 const current=playback.edges[playback.index],past=new Set(playback.edges.slice(0,playback.index+(playback.complete?1:0)).map(operatorKey));
 const fraction=playback.complete?1:Math.min(1,playback.elapsed/1250);
 const placement=playback.placements.get(current.id),stateKey=fraction>=1?placement.end.key:placement.start.key;
 world.querySelectorAll('[data-edge]').forEach(element=>{
  const edge=edgeRows[Number(element.dataset.edge)],key=operatorKey(edge),isCurrent=key===operatorKey(current);
  element.classList.toggle('playback-current',isCurrent&&!playback.complete);
  element.classList.toggle('playback-done',past.has(key)&&(!isCurrent||playback.complete));element.classList.toggle('playback-other',!past.has(key)&&!isCurrent);
  // A shared operator can occur at several steps; animate the current occurrence's shade and label.
  const appearance=isCurrent?current:edge,line=element.querySelector('.edge-line');
  line.setAttribute('stroke',edgeColor(appearance));byId('arrow-edge-'+edge.id).querySelector('path').setAttribute('fill',edgeColor(appearance));
  element.style.setProperty('--step-width',(1.1+2*edgeProgress(appearance))+'px');
  const badge=element.querySelector('.edge-step');if(badge){badge.querySelector('circle').setAttribute('stroke',edgeColor(appearance));badge.querySelector('text').textContent=appearance.step.index;}
 });
 world.querySelectorAll('[data-node]').forEach(element=>element.classList.toggle('playback-state',element.dataset.occurrence===stateKey));
 const line=world.querySelector('[data-edge="'+displayedEdge(current).id+'"] .edge-line');
 if(line){
  let dot=world.querySelector('.playback-dot');if(!dot)dot=svgElement('circle',{class:'playback-dot',r:4/view.scale,stroke:'#fff','stroke-width':1.5,'vector-effect':'non-scaling-stroke','pointer-events':'none'},world);
  const point=line.getPointAtLength(line.getTotalLength()*fraction);dot.setAttribute('cx',point.x);dot.setAttribute('cy',point.y);dot.setAttribute('fill',edgeColor(current));
 }
 const status=playback.complete?(playback.pathComplete?playbackLabels.completed:playbackLabels.prefixCompleted)+' · '+playback.edges.length+playbackLabels.steps:playbackLabels.ordinal+(playback.index+1)+' / '+playback.edges.length+playbackLabels.stepOf+current.step.instruction;
 if(byId('play-status').textContent!==status)byId('play-status').textContent=status;
 updateStepStripProgress();
}
function updateStepStrip(){
 const strip=byId('step-strip');strip.replaceChildren();
 const taskId=Number(byId('play-task').value);
 byId('step-scale').querySelectorAll('i').forEach((item,index)=>item.style.background=stepColor(taskId,index/4));
 trajectoryEdges().forEach((edge,index)=>{
  const button=document.createElement('button');button.className='step-chip';button.textContent=edge.step.index;button.dataset.index=index;
  button.style.setProperty('--step-color',edgeColor(edge));button.title=playbackLabels.step+edge.step.index+' · '+edge.step.instruction;
  button.setAttribute('aria-label',button.title);button.addEventListener('click',()=>{
   if(!playback)startPlayback(true);if(!playback)return;pausePlayback();playback.index=index;playback.elapsed=0;playback.complete=false;
   selectEdge(edge.id);paintPlayback();updatePlaybackControls();
  });strip.append(button);
 });updateStepStripProgress();
}
function updateStepStripProgress(){
 byId('step-strip').querySelectorAll('button').forEach(button=>{
  const index=Number(button.dataset.index),current=Boolean(playback&&!playback.complete&&index===playback.index);
  button.classList.toggle('current',current);button.classList.toggle('done',Boolean(playback&&(playback.complete||index<playback.index)));
  if(current)button.setAttribute('aria-current','step');else button.removeAttribute('aria-current');
 });
}
byId('play-task').onchange=()=>{stopPlayback();updatePlaybackPaths();};
byId('play-path').onchange=()=>{stopPlayback();updateStepStrip();};
byId('play-toggle').onclick=()=>startPlayback();
byId('play-restart').onclick=()=>startPlayback(true);
// Filters or a scene change invalidate the current visual occurrence chain.
for(const id of ['scene-select','graph-mode','show-outcomes','show-operators'])byId(id).addEventListener('change',stopPlayback,true);
for(const id of ['show-all','hide-all','focus-merged','focus-outcome','reset'])byId(id).addEventListener('click',stopPlayback,true);
byId('legend').addEventListener('change',stopPlayback,true);
byId('legend').addEventListener('click',event=>{if(event.target.closest('button'))stopPlayback();},true);
byId('panel').addEventListener('click',event=>{if(event.target.closest('[data-focus-region]'))stopPlayback();},true);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pausePlayback();});

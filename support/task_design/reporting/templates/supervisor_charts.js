// Series retain their identity and visibility across live-feed updates.
const hiddenSeries={task:new Set(),skill:new Set()};
const plotColors=['#2668ac','#177b68','#ae482e','#8052a2','#8f6916','#167b93','#b0356e','#597833'];
const chartColor=(name,idx)=>plotColors[(idx??Array.from(name).reduce((hash,c)=>(hash*31+c.codePointAt(0))>>>0,0))%plotColors.length];
const num=new Intl.NumberFormat('en-US',{maximumFractionDigits:1});
const compactTokens=new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:1});
function renderPlot(kind,series,xlabel){
 const svg=el(kind+'-plot'),legend=el(kind+'-key'),hidden=hiddenSeries[kind];
 const width=Math.max(330,Math.round(svg.getBoundingClientRect().width)||860),h=285,l=65,r=width-22,t=32,b=h-44;
 const add=(tag,attrs={},label,parent=svg)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(label!=null)n.textContent=label;parent.appendChild(n);return n};
 svg.setAttribute('viewBox',`0 0 ${width} ${h}`);svg.replaceChildren();
 const visible=series.filter(g=>!hidden.has(g.key)),pts=visible.flatMap(g=>g.points);
 const xmax=Math.max(1,pts.reduce((m,p)=>Math.max(m,p.x),0)),ymax=Math.max(1,pts.reduce((m,p)=>Math.max(m,p.y),0));
 const base=10**Math.floor(Math.log10(ymax/4)),step=Math.max(1,([1,2,5,10].find(v=>v*base>=ymax/4)||10)*base),top=Math.ceil(ymax/step)*step;
 const X=x=>l+(r-l)*x/xmax,Y=y=>b-(b-t)*y/top;
 const txt=(x,y,label,anchor='middle')=>add('text',{x,y,'text-anchor':anchor,fill:'#50685f','font-size':12},label);
 txt(4,16,'Tokens','start');
 for(let y=0;y<=top;y+=step){add('line',{x1:l,x2:r,y1:Y(y),y2:Y(y),stroke:'#dbe5df'});txt(l-7,Y(y)+4,y>=100000?compactTokens.format(y):num.format(y),'end')}
 for(let x=0;x<=xmax;x+=Math.max(1,Math.ceil(xmax/9)))txt(X(x),b+18,x);
 txt((l+r)/2,h-4,xlabel);
 for(const g of visible){if(g.line.length)add('polyline',{points:g.line.map(p=>X(p.x)+','+Y(p.y)).join(' '),fill:'none',stroke:g.color,'stroke-width':2});
  for(const p of g.points){const dot=add('circle',{cx:X(p.x),cy:Y(p.y),r:3.6,fill:g.color});
   add('title',{},(p.title||g.title)+' · '+xlabel+' · '+p.x+' · '+num.format(p.y)+' tokens',dot)}}
 if(!pts.length)txt((l+r)/2,(t+b)/2,series.some(g=>g.points.length)?'No selected series has data':'No data available');
 const key=JSON.stringify(series.map(g=>[g.key,g.title,g.color,hidden.has(g.key)]));if(legend.dataset.key===key)return;
 legend.dataset.key=key;legend.replaceChildren();
 const button=(label,title,on)=>{const btn=document.createElement('button');btn.type='button';btn.title=title;btn.textContent=label;btn.onclick=()=>{on();drawTokenCharts(live.jobs)};legend.append(btn);return btn};
 if(series.length)button('Select all','Show all series',()=>hidden.clear());
 for(const g of series){const btn=button(g.key,g.title,()=>hidden.has(g.key)?hidden.delete(g.key):hidden.add(g.key));
  btn.setAttribute('aria-pressed',String(!hidden.has(g.key)));const dot=document.createElement('span');dot.textContent='● ';dot.style.color=g.color;btn.prepend(dot)}
}
function drawTokenCharts(jobs){
 const mode=el('token-axis').value;
 const tasks=jobs.map(j=>{const key=taskLabel(j),points=j.usage.curves?.[mode]||[];return {key,title:j.task,color:chartColor(key,j.task_id),points,line:points}});
 renderPlot('task',tasks,mode==='completed'?'Distinct action edges completed for this task':'Distinct action edges started for this task');
 const groups=new Map();
 for(const j of jobs)for(const e of j.usage.edges){
  if(!e.action_skill||!Number.isInteger(e.completed_edges_at_start)||e.total==null)continue;
  const points=groups.get(e.action_skill)||[],ref=JSON.parse(e.edge)[1];
  points.push({x:e.completed_edges_at_start,y:e.total,title:taskLabel(j)+' · '+workName(ref)});groups.set(e.action_skill,points);
 }
 const skills=Array.from(groups,([key,points])=>{const buckets=new Map();
  for(const p of points){const b=buckets.get(p.x)||[0,0];b[0]+=p.y;b[1]++;buckets.set(p.x,b)}
  const line=Array.from(buckets,([x,[sum,n]])=>({x,y:sum/n})).sort((a,b)=>a.x-b.x);
  return {key,title:key,color:chartColor(key),line,points}}).sort((a,b)=>a.key.localeCompare(b.key));
 renderPlot('skill',skills,'Distinct edges completed by action start');
}
window.addEventListener('resize',()=>{if(live)drawTokenCharts(live.jobs)});

/* The live task roster is authoritative. Retain source IDs for telemetry and playback. */
function projectDevelopmentView(graph, names) {
 const tasks = graph.tasks.filter(t => names.has(t.name));
 const ids = new Set(tasks.map(t => t.id));
 const member = id => ids.has(id);
 const occurs = xs => xs.filter(x => member(x.task_id));
 function trimNode(n) {
  const task_ids = n.task_ids.filter(member);
  if (!task_ids.length) return null;
  const node = {...n, task_ids, occurrences: occurs(n.occurrences)};
  if (n.state_variants) {
   node.state_variants = n.state_variants.map(trimNode).filter(Boolean);
   node.original_node_ids = node.state_variants.map(v => v.id);
  }
  return node;
 }
 const nodes = graph.nodes.map(trimNode).filter(Boolean);
 const edges = graph.edges.filter(e => member(e.task_id));
 const result = {...graph, tasks, nodes, edges};
 if (graph.edge_groups) {
  const indexed = new Map(edges.map(e => [e.id, e]));
  result.edge_groups = graph.edge_groups.map(g => {
   const edge_ids = g.edge_ids.filter(id => indexed.has(id));
   if (!edge_ids.length) return null;
   const instructions = [...new Set(edge_ids.map(id => indexed.get(id).step.instruction))];
   return {...g, edge_ids, representative_edge_id: edge_ids[0], instructions, instruction: instructions[0],
           task_ids: g.task_ids.filter(member), occurrences: occurs(g.occurrences)};
  }).filter(Boolean);
 }
 if (graph.subset_relations) {
  const owners = new Map(nodes.map(n => [n.id, n.task_ids]));
  const retained = graph.subset_relations.filter(r => owners.has(r.narrower) && owners.has(r.broader));
  const parents = new Map(nodes.map(n => [n.id, new Set()]));
  for (const r of retained) parents.get(r.narrower).add(r.broader);
  result.subset_relations = retained.map(r => ({...r,
   direct: ![...parents.get(r.narrower)].some(m => parents.get(m).has(r.broader)),
   cross_task: owners.get(r.narrower).some(a => owners.get(r.broader).some(b => a !== b))}));
 }
 return result;
}

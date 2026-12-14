/* Circle containment views for a region DAG. No subset edges are drawn.
 * Multiple parents produce linked visual occurrences of the same region ID.
 */
(function (root) {
    'use strict';

    function pack(circles, gap) {
        const ordered = [...circles].sort((a, b) => b.r - a.r || a.nodeId - b.nodeId);
        const placed = [];
        for (const circle of ordered) {
            let best = null;
            if (!placed.length) best = {x: 0, y: 0};
            for (const neighbour of placed) {
                const distance = neighbour.r + circle.r + gap;
                for (let step = 0; step < 32; step++) {
                    const angle = step * Math.PI / 16;
                    const x = neighbour.x + distance * Math.cos(angle);
                    const y = neighbour.y + distance * Math.sin(angle);
                    if (placed.some(other => Math.hypot(x - other.x, y - other.y)
                        < circle.r + other.r + gap - 1e-6)) continue;
                    const extent = Math.hypot(x, y) + circle.r;
                    if (!best || extent < best.extent) best = {x, y, extent};
                }
            }
            // A rightmost tangent always exists even for an unusually dense pack.
            if (!best) best = {x: Math.max(...placed.map(p => p.x + p.r)) + circle.r + gap, y: 0};
            circle.x = best.x;
            circle.y = best.y;
            placed.push(circle);
        }
        if (!placed.length) return 0;
        const cx = (Math.min(...placed.map(c => c.x - c.r)) + Math.max(...placed.map(c => c.x + c.r))) / 2;
        const cy = (Math.min(...placed.map(c => c.y - c.r)) + Math.max(...placed.map(c => c.y + c.r))) / 2;
        for (const circle of placed) { circle.x -= cx; circle.y -= cy; }
        return Math.max(...placed.map(c => Math.hypot(c.x, c.y) + c.r));
    }

    function arrangeBySequence(roots, nodes, edges) {
        const byId = new Map(nodes.map(node => [node.id, node]));
        const activeTasks = new Set(edges.map(edge => edge.task_id));
        const expected = item => !item.outcome_id || item.outcome_id === 'expected';
        const lanes = new Map();
        const members = new Map();
        for (const circle of roots) {
            const ids = new Set();
            const collect = item => { ids.add(item.nodeId); item.children.forEach(collect); };
            collect(circle);
            members.set(circle.key, ids);
            const positions = [...ids].flatMap(id => byId.get(id).occurrences || []).filter(item => activeTasks.has(item.task_id));
            const main = positions.filter(expected);
            const counts = new Map();
            for (const item of main.length ? main : positions) counts.set(item.task_id, (counts.get(item.task_id) || 0) + 1);
            const rootTasks = (byId.get(circle.nodeId).occurrences || []).filter(item => activeTasks.has(item.task_id) && expected(item)).map(item => item.task_id);
            circle.lane = rootTasks.length ? Math.min(...rootTasks) : [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a) || a - b)[0] ?? 0;
            const own = (main.length ? main : positions).filter(item => item.task_id === circle.lane);
            circle.order = own.length ? Math.min(...own.map(item => Number.parseFloat(item.position))) : 0;
            circle.branch = !main.length;
            if (!lanes.has(circle.lane)) lanes.set(circle.lane, []);
            lanes.get(circle.lane).push(circle);
        }
        let top = 0;
        for (const [taskId, circles] of [...lanes].sort((a, b) => a[0] - b[0])) {
            const main = circles.filter(circle => !circle.branch).sort((a, b) => a.order - b.order || a.nodeId - b.nodeId);
            const branches = circles.filter(circle => circle.branch).sort((a, b) => a.order - b.order || a.nodeId - b.nodeId);
            const mainRadius = Math.max(0, ...main.map(circle => circle.r));
            const branchRadius = Math.max(0, ...branches.map(circle => circle.r));
            let right = 0;
            for (const circle of main) {
                circle.x = right + circle.r;
                circle.y = top + mainRadius;
                right = circle.x + circle.r + 85;
            }
            right = 0;
            for (const circle of branches) {
                const incoming = edges.find(edge => edge.task_id === circle.lane && members.get(circle.key).has(edge.target) && !expected(edge));
                const source = (incoming && main.find(item => members.get(item.key).has(incoming.source))) || main.filter(item => item.order <= circle.order).at(-1) || main[0];
                circle.x = Math.max(right + circle.r, source ? source.x + 20 : circle.r);
                circle.y = top + mainRadius * 2 + 42 + branchRadius;
                right = circle.x + circle.r + 24;
            }
            top += mainRadius * 2 + (branches.length ? branchRadius * 2 + 42 : 0) + 85;
        }
        // Dense all-task overviews use columns of whole task lanes. Layout is
        // computed from all outcomes, so visibility toggles never move a node.
        if (lanes.size > 5) {
            const blocks = [...lanes].sort((a, b) => a[0] - b[0]).map(([taskId, circles]) => {
                const left = Math.min(...circles.map(c => c.x - c.r));
                const right = Math.max(...circles.map(c => c.x + c.r));
                const upper = Math.min(...circles.map(c => c.y - c.r));
                const lower = Math.max(...circles.map(c => c.y + c.r));
                return {taskId, circles, left, upper, width: right-left, height: lower-upper};
            });
            const columns = lanes.size > 10 ? 3 : 2;
            const perColumn = Math.ceil(blocks.length / columns);
            let x = 0;
            for (let index = 0; index < blocks.length; index += perColumn) {
                const column = blocks.slice(index, index + perColumn);
                let y = 0;
                for (const block of column) {
                    for (const circle of block.circles) {
                        circle.column = index / perColumn;
                        circle.x += x - block.left;
                        circle.y += y - block.upper;
                    }
                    y += block.height + 155;
                }
                x += Math.max(...column.map(block => block.width), 480) + 220;
            }
        }
    }

    function layout(nodes, relations, nested = true, edges = []) {
        const ids = new Set(nodes.map(node => node.id));
        const ancestors = new Map(nodes.map(node => [node.id, new Set()]));
        if (nested) for (const relation of relations) {
            if (ids.has(relation.narrower) && ids.has(relation.broader)) {
                ancestors.get(relation.narrower).add(relation.broader);
            }
        }
        // Reduce on the visible nodes, so hiding an intermediate region still
        // leaves a known descendant inside its visible ancestor.
        const children = new Map(nodes.map(node => [node.id, []]));
        const hasParent = new Set();
        for (const [narrower, broaderSet] of ancestors) {
            for (const broader of broaderSet) {
                if ([...broaderSet].some(middle => ancestors.get(middle).has(broader))) continue;
                children.get(broader).push(narrower);
                hasParent.add(narrower);
            }
        }
        for (const values of children.values()) values.sort((a, b) => a - b);
        const build = (nodeId, path) => {
            if (path.includes(nodeId)) throw new Error('Region inclusion must be acyclic');
            const branch = [...path, nodeId];
            const descendants = children.get(nodeId).map(id => build(id, branch));
            const r = descendants.length ? pack(descendants, 12) + 24 : 27;
            return {nodeId, key: branch.join('/'), r, x: 0, y: 0, children: descendants};
        };
        const roots = [...ids].filter(id => !hasParent.has(id)).sort((a, b) => a - b).map(id => build(id, []));
        if (ids.size && !roots.length) throw new Error('Region inclusion must be acyclic');
        if (edges.length) arrangeBySequence(roots, nodes, edges);
        else pack(roots, 32);
        const occurrences = [];
        function visit(circle, x, y, parent, rootKey, depth) {
            circle.x += x;
            circle.y += y;
            circle.parentKey = parent;
            circle.rootKey = rootKey;
            circle.depth = depth;
            occurrences.push(circle);
            for (const child of circle.children) visit(child, circle.x, circle.y, circle.key, rootKey, depth + 1);
        }
        for (const circle of roots) visit(circle, 0, 0, null, circle.key, 0);
        if (new Set(occurrences.map(c => c.nodeId)).size !== ids.size) throw new Error('Region inclusion contains a cycle');
        return {occurrences, roots};
    }

    const api = {layout};
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    else root.RegionCircleLayout = api;
})(typeof globalThis === 'undefined' ? this : globalThis);

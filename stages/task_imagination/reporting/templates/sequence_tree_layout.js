// Lay out action topology only. The parent forest reserves one row per leaf;
// it is not an edge filter: the viewer still draws every selected operator.
(function (root) {
    function layout(nodes, edges) {
        const outgoing = new Map(nodes.map(n => [n.id, new Set()]));
        const parents = new Map(nodes.map(n => [n.id, []]));
        for (const {source, target} of edges) {
            if (!outgoing.has(source) || !outgoing.has(target) || source === target ||
                outgoing.get(source).has(target)) continue;
            outgoing.get(source).add(target);
            parents.get(target).push(source);
        }

        const starts = new Set(nodes.filter(n => n.initial).map(n => n.id));
        const depth = new Map(nodes.map(n => [n.id, 0]));
        const degree = new Map(nodes.map(n => [n.id, starts.has(n.id) ? 0 : parents.get(n.id).length]));
        const order = nodes.map(n => n.id).filter(id => !degree.get(id));
        for (let i = 0; i < order.length; i++) {
            for (const next of outgoing.get(order[i])) {
                if (starts.has(next)) continue;
                depth.set(next, Math.max(depth.get(next), depth.get(order[i]) + 1));
                degree.set(next, degree.get(next) - 1);
                if (!degree.get(next)) order.push(next);
            }
        }

        // Cyclic graphs cannot put every arrow to the right. Use discovery
        // depth there; preserve back edges and never clone a shared state.
        if (order.length !== nodes.length) {
            const seeds = nodes.filter(n => starts.has(n.id) || !parents.get(n.id).length);
            depth.clear();
            const visit = queue => {
                for (const id of queue) depth.set(id, 0);
                for (let i = 0; i < queue.length; i++) {
                    for (const next of outgoing.get(queue[i])) if (!depth.has(next)) {
                        depth.set(next, depth.get(queue[i]) + 1);
                        queue.push(next);
                    }
                }
            };
            visit(seeds.map(n => n.id));
            for (const {id} of nodes) if (!depth.has(id)) visit([id]);
        }

        const children = new Map(nodes.map(n => [n.id, []])), roots = [];
        for (const {id} of nodes) {
            const parent = parents.get(id).find(p => depth.get(p) === depth.get(id) - 1);
            if (parent === undefined) roots.push(id);
            else children.get(parent).push(id);
        }
        const rows = new Map();
        let nextRow = 0;
        function assignRow(id) {
            const branch = children.get(id);
            for (const child of branch) assignRow(child);
            rows.set(id, branch.length ? (rows.get(branch[0]) + rows.get(branch.at(-1))) / 2 : nextRow++);
        }
        roots.forEach(assignRow);
        const linear = nextRow <= 1;
        const columns = [0];
        const occurrences = nodes.map(node => {
            const d = depth.get(node.id);
            while (columns.length <= d) {
                const step = columns.length;
                columns.push(columns.at(-1) + (linear ? 110 : step === 1 ? 260 : step === 2 ? 140 : step <= 12 ? 74 : 46));
            }
            const key = 'state-' + node.id;
            return {nodeId: node.id, key, rootKey: key, x: columns[d], y: rows.get(node.id) * 106,
                    r: node.initial ? 16 : 10, children: []};
        });
        return {occurrences, roots: occurrences.filter(item => depth.get(item.nodeId) === 0)};
    }

    // Parallel operators get distinct, parallel chords with endpoints on the
    // two circles, not virtual bend points. Loops use the viewer's loop path.
    function straight(start, end, index, count) {
        const dx = end.x - start.x, dy = end.y - start.y, length = Math.hypot(dx, dy);
        const ux = dx / length, uy = dy / length;
        const side = (count > 1 ? 2 * index / (count - 1) - 1 : 0) *
            Math.min(start.r, end.r) * .7 * (start.nodeId < end.nodeId ? 1 : -1);
        const a = Math.sqrt(start.r ** 2 - side ** 2), b = Math.sqrt(end.r ** 2 - side ** 2);
        const x1 = start.x + ux * a - uy * side, y1 = start.y + uy * a + ux * side;
        const x2 = end.x - ux * b - uy * side, y2 = end.y - uy * b + ux * side;
        return {path: `M ${x1} ${y1} L ${x2} ${y2}`, labelX: (x1+x2)/2, labelY: (y1+y2)/2-8};
    }
    const api = {layout, straight};
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    else root.SequenceTreeLayout = api;
})(globalThis);

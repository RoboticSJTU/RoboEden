"""Select task paths by exact action coverage and render development assignments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .views import render_view
from roboeden.stages.task_imagination.task_graph.path_cover import build_task_path_cover


def write_report(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = set(result['selected_path_ids'])
    coverage = {edge['id']: [] for edge in result['universe']}
    for path in result['candidates']:
        for edge in set(path['edge_ids']):
            coverage[edge].append(path['id'])
    for path in result['candidates']:
        path['exclusive_edge_ids'] = [edge for edge in path['edge_ids'] if coverage[edge] == [path['id']]]
    if result.get('development_plan'):
        with (output / 'development_assignments.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['edge_id', 'operator_id', 'kind'], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(result['development_plan']['assignments'])
    (output / 'path_cover.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    with (output / 'path_cover.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['scene_id', 'task_name', 'path_id', 'selected', 'steps', 'covered_edges', 'exclusive_edges'])
        writer.writeheader()
        for path in result['candidates']:
            writer.writerow(dict(scene_id=path['scene_id'], task_name=path['task_name'], path_id=path['path_id'],
                selected=path['id'] in selected, steps=path['step_count'], covered_edges=len(set(path['edge_ids'])), exclusive_edges=len(set(path['exclusive_edge_ids']))))
    (output / 'path_cover.html').write_text(render_view("path_report.html", data=result))
    link = render_view("path_link.html")
    for name, marker in [('index.html', '</nav>'), ('priority.html', '</header>'), ('report.html', '<a href="priority.html">')]:
        page = output / name
        if page.exists():
            content = page.read_text()
            if 'id="path-cover-link"' not in content and marker in content:
                if marker.startswith('</'):
                    content = content.replace(marker, ' · ' + link + marker, 1)
                else:
                    end = content.index('</a>', content.index(marker)) + len('</a>')
                    content = content[:end] + ' · ' + link + content[end:]
                page.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', type=Path, required=True)
    parser.add_argument('--decompositions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--coverage-mode', choices=('exact',), default='exact')
    args = parser.parse_args()
    result = build_task_path_cover(json.loads(args.graphs.read_text()),
        json.loads(args.decompositions.read_text()) if args.decompositions else None, coverage_mode=args.coverage_mode)
    result['inputs'] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (args.graphs, args.decompositions) if path is not None}
    write_report(result, args.output)
    print(json.dumps({'status': result['status'], 'optimal': result['optimal'], **result['stats']}, ensure_ascii=False))
    return 0 if result['optimal'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

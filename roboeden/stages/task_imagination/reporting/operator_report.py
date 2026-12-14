"""Render a standalone development-priority report from existing scene graphs."""
import argparse
import csv
import json
from pathlib import Path

from .views import render_view
from roboeden.stages.task_imagination.task_graph.operators import build_operator_priorities


def write_report(scenes, output, *, development=False):
    """Write JSON, CSV and an interactive HTML report without changing inputs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = build_operator_priorities(scenes)
    (output / 'priorities.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    with (output / 'priorities.csv').open('w', newline='') as stream:
        fields = ['rank', 'scene_id', 'group_id', 'source', 'target', 'occurrence_count', 'covered_group_count', 'covered_occurrence_count', 'instruction']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result['priorities'])
    (output / 'priority.html').write_text(render_view("operator_report.html", data={"result": result, "scenes": scenes}, development=development))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = write_report(json.loads(args.graphs.read_text()), args.output)
    print(json.dumps(result['stats'], ensure_ascii=False))


if __name__ == '__main__':
    main()

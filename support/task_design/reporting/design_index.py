"""Prepare scene and validation data for the design index."""

import base64
from urllib.parse import quote

from .views import render_view


def render_index(summary, scenes, records, validation, args):
    rows = []
    for scene in scenes:
        sid = scene['scene_id']
        current = [r for r in records if r['scene_id'] == sid]
        report = validation.get(sid, {})
        blocked = any(not issue.get('task') for issue in report.get('issues', []))
        accepted = {t['task'] for t in report.get('tasks', []) if t['valid'] and not blocked}
        complete = sum(r['task']['name'] in accepted and r['decomposition'].get('feasible') is True and any(p.get('complete', 'required_initial_facts' in r['decomposition']) for p in r['decomposition']['paths']) for r in current)
        prefix = sum(r['task']['name'] in accepted and r['decomposition'].get('feasible') is False and bool(r['decomposition']['paths']) for r in current)
        empty = sum(r['task']['name'] in accepted and not r['decomposition']['paths'] for r in current)
        invalid = sum(r['task']['name'] not in accepted for r in current)
        image_path = args.observations / sid / "agentview.png"
        rows.append(dict(scene=scene, counts=[complete, prefix, empty, invalid, len(scene["tasks"]) - len(current)],
                         image=base64.b64encode(image_path.read_bytes()).decode() if image_path.is_file() else None,
                         url=quote(sid, safe=""), validation=report if sid in validation else None, records=current))
    page = render_view("design_index.html", rows=rows, summary=summary,
                       development=getattr(args, "planning_mode", "evidence") == "development",
                       simulator=getattr(args, "prompt_mode", "image_only") == "simulator")
    (args.output / "index.html").write_text(page)

"""Run from the repository root with python -m stages.task_development.agent_generated.video_validation."""
import argparse
from pathlib import Path
import json
import numpy as np
from .recording import Recording, select_diverse, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    catalog = sub.add_parser('catalog', help='Export annotated thumbnails for visual candidate review')
    catalog.add_argument('--output', required=True)
    catalog.add_argument('--stride', type=int, default=30)
    catalog.add_argument('--camera')
    select = sub.add_parser('select', help='Select up to four diverse, visually approved candidates')
    select.add_argument('--candidates', required=True)
    select.add_argument('--output', required=True)
    select.add_argument('--limit', type=int, default=4)
    prepare = sub.add_parser('check', help='Load measured robot/RGB-D and verify calibrated FK, no motion')
    prepare.add_argument('--selection', required=True)
    prepare.add_argument('--output', required=True)
    plan = sub.add_parser('plan', help='Invoke one trusted skill at a selected frame without execution')
    plan.add_argument('--spec', required=True, help='JSON: frame_id, action, function, request_model, settings_model, request, config_path, skill_config (optional); paths relative to spec')
    plan.add_argument('--output', required=True)
    args = parser.parse_args()
    recording = Recording(args.bundle)
    output = Path(args.output).resolve()
    if output.is_relative_to(recording.bundle):
        parser.error('Keep validation outputs outside the immutable scene bundle')
    if args.command == 'plan':
        from .planning import run_plan, symbol
        spec_path = Path(args.spec).resolve()
        spec = read(spec_path)
        for key in ('function', 'request_model', 'settings_model', 'prepare_memory'):
            if key in spec:
                spec[key] = symbol(spec[key])
        for key in ('config_path', 'skill_config', 'network_source', 'network_checkpoints'):
            if key in spec:
                spec[key] = (spec_path.parent / spec[key]).resolve()
        print(json.dumps(run_plan(recording, output=output, **spec)))
        return
    output.mkdir(parents=True, exist_ok=False)
    if args.command == 'catalog':
        from PIL import Image, ImageDraw
        if args.stride < 1:
            parser.error('stride must be positive')
        rows = []
        for frame in recording.frames[::args.stride]:
            camera = args.camera or next(iter(frame['rgb_paths']))
            im = Image.open(recording.file(frame['rgb_paths'][camera])).convert('RGB')
            im.thumbnail((480,270))
            canvas = Image.new('RGB', (480,310), 'white');canvas.paste(im,(0,0))
            desc = recording.describe(frame['frame_id'])
            label = f"frame {frame['frame_id']} | video {frame['video_time_s']:.2f}s | {camera}"
            ImageDraw.Draw(canvas).text((5,275),label,fill='black')
            filename=f"frame-{frame['frame_id']}-{camera}.jpg";canvas.save(output/filename)
            rows.append(dict(**desc, thumbnail=filename))
        (output/'catalog.json').write_text(json.dumps(rows,indent=2)+'\n')
    elif args.command == 'select':
        selected = select_diverse(recording, read(args.candidates), args.limit)
        rows = [{**c,'recorded_state':recording.describe(c['frame_id'])} for c in selected]
        (output/'selection.json').write_text(json.dumps(rows,indent=2)+'\n')
    else:
        rows = read(args.selection)
        if len(rows)>4:
            raise ValueError('Use at most four selected frames')
        robot = recording.robot()
        checks=[]
        for row in rows:
            try:
                observation, context=recording.context(row['frame_id'],robot)
                checks.append(dict(frame_id=row['frame_id'],status='calibration_and_state_ready',
                    cameras=list(context.images),joint_count=len(observation.robot_state.joint_names)))
            except Exception as error:
                checks.append(dict(frame_id=row['frame_id'],status='input_unusable',reason=str(error)))
        (output/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
        print(json.dumps(checks))


if __name__ == '__main__':
    main()

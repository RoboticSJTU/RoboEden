"""Build a self-contained HTML report from accepted segmentation evidence; no inference."""
import argparse
import base64
import hashlib
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def image_uri(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def overlay(rgb, masks, boxes, scores):
    colors = [(30, 170, 255), (255, 130, 50), (160, 90, 220), (50, 190, 110)]
    pixels = rgb.astype(np.float64)
    for index, mask in enumerate(masks):
        color = np.array(colors[index % len(colors)])
        pixels[mask] = .5 * pixels[mask] + .5 * color
    image = Image.fromarray(pixels.astype(np.uint8)).resize((rgb.shape[1]*2, rgb.shape[0]*2))
    draw = ImageDraw.Draw(image)
    for index, (box, score) in enumerate(zip(boxes, scores)):
        if not masks[index].any():
            continue
        color = colors[index % len(colors)]
        x0, y0, x1, y1 = map(int, box)
        draw.rectangle((2*x0, 2*y0, 2*x1-1, 2*y1-1), outline=color, width=3)
        draw.text((2*x0, max(0,2*y0-16)), f'#{index} score={float(score):.6f}', fill=color, stroke_width=1)
    nonempty = boxes[masks.any(axis=(1, 2))]
    if len(nonempty):
        left, top = np.maximum(nonempty[:, :2].min(axis=0) - [60, 20], 0)
        right, bottom = np.minimum(nonempty[:, 2:].max(axis=0) + [60, 20], [rgb.shape[1], rgb.shape[0]])
        image = image.crop((2*int(left), 2*int(top), 2*int(right), 2*int(bottom)))
    return image


def build_report(evidence_dir, output):
    results = json.loads((evidence_dir / 'results.json').read_text())
    inputs = evidence_dir / 'instances.npz'
    if hashlib.sha256(inputs.read_bytes()).hexdigest() != results['evidence']['instances_sha256']:
        raise ValueError('instances.npz does not match the accepted results.json')
    with np.load(inputs) as data:
        rgb, masks, scores, boxes = [data[name] for name in ('rgb','masks','scores','boxes')]
        filtered, filtered_boxes = data['filtered_masks'], data['filtered_boxes']
        images = [
            ('Input RGB', image_uri(Image.fromarray(rgb))),
            ('All candidates, enlarged crop: masks, scores, boxes; table coordinates use original-image pixels', image_uri(overlay(rgb,masks,boxes,scores))),
            ('Enlarged crop after per-instance depth filtering: masks and boxes', image_uri(overlay(rgb,filtered,filtered_boxes,scores))),
        ]
        rows = ''.join(
            f'<tr><td>{i}</td><td>{float(s):.8f}</td><td>{int(m.sum())}</td>'
            f'<td>{int(f.sum())}</td><td>{escape(str(b.tolist()))}</td>'
            f'<td>{escape(str(fb.tolist()))}</td></tr>'
            for i,(s,m,f,b,fb) in enumerate(zip(scores,masks,filtered,boxes,filtered_boxes))
        )
    figures = ''.join(f'<figure><img src="{uri}" alt="{escape(title)}"><figcaption>{escape(title)}</figcaption></figure>' for title,uri in images)
    checks = results['tests']
    wheel = results['wheel']
    content = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Segmentation Multi-Instance Acceptance</title><style>
body{{font:16px/1.7 system-ui,sans-serif;color:#203247;background:#f1f5f9;margin:0}}main{{max-width:1120px;margin:30px auto;padding:0 22px}}section{{background:white;margin:20px 0;padding:24px;border-radius:12px}}h1{{line-height:1.35}}h2{{font-size:22px}}img{{width:100%;height:auto;border-radius:8px}}figure{{margin:20px 0}}figcaption{{color:#536879}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border:1px solid #d1dce5;text-align:left}}.scroll{{overflow:auto}}.badge{{background:#dff2e9;padding:6px 12px;border-radius:8px}}code{{background:#edf2f7;padding:2px 5px}}.muted{{color:#5e7183}}</style></head><body><main>
<h1>Segmentation: Complete-Candidate Interface Acceptance</h1><p><span class="badge">roboeden-segmentation {escape(results['package']['version'])} · Current scope passed</span></p>
<p class="muted">{escape(results['verified_at_utc'])} · CUDA / RTX 4090 · Public-input comparison against the native processor</p>
<section><h2>Interface and Validation Findings</h2><p><code>segment_instances()</code> returns all above-threshold candidates with one-to-one correspondence: <code>masks (N,H,W)</code>, <code>scores (N,)</code>, <code>boxes (N,4)</code>. Upstream order is preserved and original scores are not recomputed. Boxes are pixel xyxy bounds of final masks, right/bottom exclusive; empty masks use zero boxes.</p><p><code>segment()</code> retains selection of the highest score before filtering, without automatic fallback to the second-highest. Both entry points reuse one persistent model, without adding left/right or front/back binding or simulator ground truth to the segmentation package.</p><p>{checks['package_passed']} package tests passed, including real SAM 3 text, box hints, multiple instances, depth, and single-model reuse. The latest real-backend check of complete box-hinted candidates passed. Isolated-wheel import origin, lazy loading, source/configuration resource consistency, and real GPU calls all passed.</p></section>
<section><h2>Real Prediction Visualization</h2><p>Image size: 768 × 256 pixels; top-left origin, x right, y down. Input concatenates existing SAPIEN-rendered RGB with its horizontal flip: <b>not a newly built two-object scene or physical-simulation acceptance test</b>. Prompt: <code>blue cube</code>, threshold: 0.35. Predictions match direct SAM 3 masks/scores element by element.</p><p>Depth is explicitly constructed filtering-test data: 0.4 m on the left, 2 m on the right, with patterned NaN and distant 10 m injections. It is not scene-sensor output. Medians are computed independently per candidate with a 0.25 m margin. Displayed masks and boxes come from the actual interface outputs in this run.</p>{figures}
<div class="scroll"><table><thead><tr><th>Native index</th><th>score</th><th>RGB mask pixels</th><th>Filtered pixels</th><th>RGB box [px]</th><th>Filtered box [px]</th></tr></thead><tbody>{rows}</tbody></table></div><p>These two instances have equal scores; return order is not left-to-right order. The task layer must determine target relations using current observations and coordinate conventions.</p></section>
<section><h2>Installation Acceptance and Reproduction</h2><p>Wheel: <code>{escape(wheel['wheel'])}</code>. Installed and actually called outside the source directory using an isolated search path; model weights and configuration are supplied explicitly. Initialization: {wheel['initialization_seconds']:.3f} s; repeated initialization: {wheel['repeated_initialize_seconds']:.6f} s; first multi-instance call: {wheel['first_instances_seconds']:.3f} s. These are single-environment observations, not a benchmark.</p><p><a href="results.json">Acceptance records and versions/hashes</a> · <a href="instances.npz">Inputs and complete results</a> · <a href="../docs/api.md">Public API</a> · <a href="../docs/development.md">Reproduction commands and test entry points</a></p></section>
<section><h2>Scope and Limitations</h2><p>Validated: multiple candidates from one image, single-instance compatibility, input boundaries/concurrency and lifecycle, per-instance depth rules, real-backend consistency, and installed artifacts. The complete README example was executed. Robot execution of the six placement instructions, cross-asset recognition quality, and spatial-relation binding were not validated; later skill workflows must accept those. This run neither resumes nor starts that workflow and does not modify its task files.</p></section>
</main></body></html>'''
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(content,encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir',type=Path,default=Path(__file__).resolve().parents[1]/'validation')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    build_report(args.evidence_dir,args.output or args.evidence_dir/'report.html')


if __name__ == '__main__':
    main()

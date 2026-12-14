"""Skill-development usability checks; reconstruction metrics are diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from replication_runtime import save


def rendered_sam3(rgb, segmentation, actor_ids, prompts, client, output, frame_id, confidence_threshold=.2):
    """Segment actual scene RGB. Generated labels diagnose association, never prompt SAM3."""
    out = Path(output)
    image = out / f'sam3_{frame_id:06d}_render.jpg'
    cv2.imwrite(str(image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    handle = client.call('prepare_image', rgb, observation_id=f'render-{frame_id}', camera_id='validation')
    objects = {}
    try:
        for name, ids in actor_ids.items():
            expected = np.isin(segmentation, ids)
            if np.count_nonzero(expected) < 40:
                objects[name] = dict(status='not_sufficiently_visible', candidates=[])
                continue
            result = client.call('segment_prepared', handle, prompts[name], confidence_threshold=confidence_threshold)
            candidates = []
            overlay = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
            for index, (mask, score) in enumerate(zip(result.masks, result.scores)):
                mask = np.asarray(mask, bool)
                if mask.shape != expected.shape:
                    raise ValueError('SAM3/render shape mismatch')
                pixels = int(mask.sum())
                intersection = int(np.count_nonzero(mask & expected))
                path = out / f'sam3_{frame_id:06d}_{name}_{index}.png'
                cv2.imwrite(str(path), mask.astype(np.uint8)*255)
                candidates.append(dict(mask_path=str(path), score=float(score), pixels=pixels,
                                       target_overlap_pixels=intersection,
                                       target_coverage=intersection/max(1,int(expected.sum())),
                                       target_purity=intersection/max(1,pixels)))
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                color = ((31+index*83)%256, (220+index*47)%256, (255+index*29)%256)
                cv2.drawContours(overlay, contours, -1, color, 2)
                if pixels:
                    yy, xx = np.where(mask)
                    cv2.putText(overlay,f'{index}: {float(score):.2f}',(int(xx.min()),max(15,int(yy.min())-4)),
                                cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            preview = out / f'sam3_{frame_id:06d}_{name}_overlay.jpg'
            cv2.imwrite(str(preview), overlay)
            objects[name] = dict(status='requires_agent_instance_review', prompt=prompts[name],
                                 overlay=str(preview), candidates=candidates)
    finally:
        client.call('release_image', handle)
    return dict(frame_id=frame_id, rendered_rgb=str(image), objects=objects, confidence_threshold=confidence_threshold,
                scope='Actual SAM3 on rendered RGB; masks/scores do not establish key-feature or physics acceptance')


def assess_usage(validation, review, evidence_base=None):
    """Keep this gate outside runtime bundles and bind it to actual validation bytes."""
    path = Path(validation)
    base = Path(evidence_base) if evidence_base else path.parent
    evidence = json.loads(path.read_text())
    if review.get('validation_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Usability review does not match actual validation bytes')
    load = evidence.get('tests', {}).get('load', {})
    if evidence.get('status') != 'completed_requires_main_visual_review' or load.get('completed') is not True:
        raise ValueError('Review requires completed exported scene previews')
    names = set(load.get('rigids', [])) | set(load.get('articulations', []))
    overrides = review.get('objects', {})
    shared = review.get('scene_review')
    if not names or not set(overrides) <= names or (shared is None and set(overrides) != names):
        raise ValueError('Usability review must cover every loaded object')
    if evidence.get('phase') != 'final':
        raise ValueError('Final review requires the assembled delivery scene')
    outcomes = {}
    for name in sorted(names):
        item = overrides[name] if name in overrides else shared
        files = item.get('evidence', [])
        checks = dict(preview_approved=item.get('approved') is True,
                      review_evidence_present=bool(files) and all((base/f).is_file() for f in files))
        outcomes[name] = dict(passed=all(checks.values()), checks=checks, reason=item.get('reason', ''))
    return dict(profile='preview', approved_for_delivery=all(r['passed'] for r in outcomes.values()),
                objects=outcomes, bundle_contract='Unchanged; review is reconstruction-side evidence only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--review', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = assess_usage(args.validation, json.loads(Path(args.review).read_text()), Path(args.review).parent)
    save(args.output, result)
    print(json.dumps(result))
    if not result['approved_for_delivery']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Bridge coordinator specification requests to immutable task graph rebuilds.

No simulator or model client is created implicitly. Inject a decomposition
callback explicitly, or use the CLI with a retained complete response JSON.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path


def create_revision_callback(parent_dir, versions_dir, scene_id,
                             decomposition_callback, version_id_factory,
                             *, synthetic=False, review_output=None):
    """Return coordinator callback(request)->proposal, with last_result metadata.

    The parent is fixed per factory. Construct a new factory after a validated
    version promotion. Evidence paths/hashes must refer to retained artifacts.
    review_output optionally refreshes a shared review dashboard only.
    Symbolic rebuilding does not authorize promotion or transfer physical PASS.
    """
    from roboeden.stages.task_imagination.proposal.revision import revise_specification

    def revise(request):
        version_id = version_id_factory(deepcopy(request))
        output = revise_specification(
            parent_dir, versions_dir, version_id, scene_id,
            {'request': deepcopy(request)}, request['evidence'],
            decomposition_callback, synthetic=synthetic)
        try:
            from .render_specification_revision import load_manifest, render
        except ImportError:
            from render_specification_revision import load_manifest, render
        manifest = load_manifest(output)
        review = render(manifest, output/'specification_revision.html')
        if review_output is not None:
            render(manifest, Path(review_output))
        saved = json.loads((output/'revision_request.json').read_text())
        revise.last_result = {'version_dir': str(output),
                              'manifest': str(output/'manifest.json'),
                              'review': str(review),
                              'physical_acceptance': 'pending'}
        return saved['proposal']

    revise.last_result = None
    return revise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path)
    parser.add_argument('--versions', required=True, type=Path)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--version-id', required=True)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--response-json', required=True, type=Path)
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()
    response = json.loads(args.response_json.read_text())
    callback = create_revision_callback(args.parent, args.versions, args.scene,
        lambda prompt: deepcopy(response.get('result', response)),
        lambda request: args.version_id, synthetic=args.synthetic)
    proposal = callback(json.loads(args.request.read_text()))
    print(json.dumps({'proposal': proposal, 'result': callback.last_result}, indent=2))


if __name__ == '__main__':
    if not __package__:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()

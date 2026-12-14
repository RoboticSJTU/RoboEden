"""Standalone isolated worker. Run with Blender's Python environment, never SAPIEN's."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    import bpy

    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('destination')
    args = parser.parse_args()
    source = Path(args.source).resolve()
    destination = Path(args.destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Disable automatic execution of embedded .blend Python scripts.
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = source.suffix.lower()
    if suffix == '.blend':
        bpy.ops.wm.open_mainfile(filepath=str(source), use_scripts=False)
    elif suffix in ('.usd', '.usda', '.usdc', '.usdz'):
        bpy.ops.wm.usd_import(filepath=str(source))
    elif suffix == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif suffix == '.dae':
        bpy.ops.wm.collada_import(filepath=str(source))
    elif suffix in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif suffix == '.obj':
        bpy.ops.wm.obj_import(filepath=str(source))
    elif suffix == '.stl':
        bpy.ops.wm.stl_import(filepath=str(source))
    elif suffix == '.ply':
        bpy.ops.wm.ply_import(filepath=str(source))
    else:
        raise ValueError('Unsupported input extension: ' + suffix)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not meshes or not any(len(obj.data.polygons) for obj in meshes):
        raise ValueError('Imported scene contains no polygon meshes')
    missing_images = []
    for image in bpy.data.images:
        if image.source == 'FILE' and not image.packed_file:
            path = Path(bpy.path.abspath(image.filepath))
            if not path.is_file():
                missing_images.append(str(path))
    bpy.ops.export_scene.gltf(
        filepath=str(destination), export_format='GLB',
        export_cameras=False, export_lights=False,
    )
    if not destination.is_file() or destination.stat().st_size < 100:
        raise RuntimeError('Exporter did not produce a usable GLB')
    metadata = {
        'source': str(source), 'output': str(destination),
        'blender': bpy.app.version_string,
        'method': 'Blender import then glTF 2.0 GLB export',
        'mesh_objects': len(meshes), 'missing_source_images': missing_images,
        'output_up_axis': 'Y', 'normalization_applied': False,
        'warnings': ['Blender converts materials to glTF PBR; procedural/custom shaders may require baking.']
                    + (['Source images are missing; texture fidelity is incomplete.'] if missing_images else []),
    }
    destination.with_suffix('.conversion.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
    # bpy 4.2 USD/Collada teardown has crashed after successful synchronous export.
    # This worker owns no persistent service state and every output file is closed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()

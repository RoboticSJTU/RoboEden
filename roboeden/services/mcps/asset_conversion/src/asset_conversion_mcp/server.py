"""stdio MCP server; Blender runs in a different interpreter and process."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import uuid
from typing import Any

from mcp.server.fastmcp import FastMCP

FORMATS = ('.blend', '.usd', '.usda', '.usdc', '.usdz', '.fbx', '.dae', '.obj', '.stl', '.ply', '.gltf', '.glb')
WORKER = Path(__file__).with_name('blender_worker.py')
DEFAULT_PYTHON = Path(sys.prefix).parent / 'roboeden-blender' / 'bin/python'
BLENDER_PYTHON = Path(os.environ.get('ASSET_CONVERTER_PYTHON', str(DEFAULT_PYTHON))).expanduser().resolve()
OUTPUT_DIR = Path(os.environ.get('ASSET_CONVERTER_OUTPUT_DIR', str(Path.cwd() / 'output' / 'asset_conversion_mcp' / 'converted'))).expanduser().resolve()
CONVERSION_LOCK = asyncio.Lock()
mcp = FastMCP('asset-conversion', instructions=Path(__file__).with_name('instructions.md').read_text(encoding='utf-8').strip())


def inspect_glb_file(path: Path) -> dict[str, Any]:
    """Inspect container/texture references without loading any graphics library."""
    with path.open('rb') as stream:
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError('Truncated GLB header')
        magic, version, length = struct.unpack('<4sII', header)
        if magic != b'glTF' or version != 2 or length != path.stat().st_size:
            raise ValueError('Invalid glTF 2.0 GLB header/length')
        chunk_length, chunk_type = struct.unpack('<II', stream.read(8))
        if chunk_type != 0x4E4F534A or chunk_length > length - 20:
            raise ValueError('Invalid GLB JSON chunk')
        doc = json.loads(stream.read(chunk_length))
    primitives = [primitive for mesh in doc.get('meshes', []) for primitive in mesh.get('primitives', [])]
    if not primitives:
        raise ValueError('GLB has no mesh primitives')
    return {
        'bytes': length, 'meshes': len(doc.get('meshes', [])), 'primitives': len(primitives),
        'materials': len(doc.get('materials', [])), 'images': len(doc.get('images', [])),
        'embedded_images': sum('bufferView' in image or image.get('uri', '').startswith('data:') for image in doc.get('images', [])),
        'external_image_uris': [image['uri'] for image in doc.get('images', []) if 'uri' in image and not image['uri'].startswith('data:')],
        'base_color_textured_materials': sum('baseColorTexture' in material.get('pbrMetallicRoughness', {}) for material in doc.get('materials', [])),
        'extensions_used': doc.get('extensionsUsed', []),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@mcp.tool(annotations={'readOnlyHint': True, 'openWorldHint': False})
def supported_formats() -> dict[str, Any]:
    """Return accepted input formats, GLB output convention and worker availability."""
    return {
        'input_extensions': list(FORMATS), 'output_extension': '.glb',
        'output_up_axis': 'Y', 'normalization_applied': False,
        'blender_python': str(BLENDER_PYTHON), 'worker_available': BLENDER_PYTHON.is_file(),
        'default_output_directory': str(OUTPUT_DIR),
        'tested_fixtures': ['.blend', '.usdc', '.obj', '.fbx'],
        'notes': ['Format acceptance is not a guarantee that every file or shader is supported.',
                  'STL has no standard texture support; missing source textures cannot be reconstructed.',
                  'No robot joints, camera calibration or collision shapes are generated.'],
    }


@mcp.tool(annotations={'readOnlyHint': True, 'openWorldHint': False})
def inspect_glb(path: str) -> dict[str, Any]:
    """Inspect a local GLB container, mesh/material counts and embedded texture references."""
    source = Path(path).expanduser()
    if not source.is_absolute() or not source.is_file():
        raise ValueError('path must be an existing absolute local file path')
    return {'path': str(source.resolve()), **inspect_glb_file(source)}


@mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': False})
async def convert_model(source: str, destination: str | None = None, timeout_seconds: int = 120) -> dict[str, Any]:
    """Convert a local model to GLB in isolated Blender. Use absolute paths; destination must not exist.

    Returns success/error, output path, texture/geometry inspection and full log path.
    Defaults to a unique output name. No resizing, collision generation or simulator dependencies.
    Existing files are never overwritten. Missing texture files are reported as warnings.
    """
    src = Path(source).expanduser()
    if not src.is_absolute() or not src.is_file():
        raise ValueError('source must be an existing absolute local file path')
    src = src.resolve()
    if src.suffix.lower() not in FORMATS:
        raise ValueError(f'Unsupported format {src.suffix}; query supported_formats')
    if not 1 <= timeout_seconds <= 600:
        raise ValueError('timeout_seconds must be between 1 and 600')
    if not BLENDER_PYTHON.is_file():
        raise ValueError('Set ASSET_CONVERTER_PYTHON to the Python executable with bpy installed')
    dest = Path(destination).expanduser() if destination else OUTPUT_DIR / f'{src.stem}-{uuid.uuid4().hex[:12]}.glb'
    if not dest.is_absolute() or dest.suffix.lower() != '.glb':
        raise ValueError('destination must be an absolute .glb file path')
    dest = dest.resolve()
    if dest.exists():
        raise ValueError('Destination already exists; choose a new path')
    async with CONVERSION_LOCK:
        dest.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='.conversion-', dir=dest.parent))
        temporary = work / 'model.glb'
        log_path = work / 'blender.log'
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        env['PYTHONNOUSERSITE'] = '1'
        start = time.perf_counter()
        with log_path.open('wb') as log:
            process = await asyncio.create_subprocess_exec(
                str(BLENDER_PYTHON), str(WORKER), str(src), str(temporary),
                stdout=log, stderr=asyncio.subprocess.STDOUT, env=env,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
            except (TimeoutError, asyncio.CancelledError) as error:
                if process.returncode is None:
                    process.kill()
                await process.wait()
                if isinstance(error, asyncio.CancelledError):
                    raise
                return {'success': False, 'error': 'Conversion timed out', 'log_path': str(log_path)}
        if process.returncode != 0:
            return {'success': False, 'returncode': process.returncode, 'error': 'Blender import/export failed',
                    'log_path': str(log_path), 'log_tail': log_path.read_text(errors='replace')[-4000:]}
        try:
            inspection = inspect_glb_file(temporary)
            metadata = json.loads(temporary.with_suffix('.conversion.json').read_text())
            # Atomic no-clobber publication on the destination filesystem.
            os.link(temporary, dest)
            temporary.unlink()
        except (OSError, ValueError) as error:
            return {'success': False, 'error': str(error), 'log_path': str(log_path)}
        return {'success': True, 'source': str(src), 'output_path': str(dest),
                'elapsed_seconds': time.perf_counter() - start,
                'log_path': str(log_path), 'inspection': inspection,
                'blender_version': metadata['blender'], 'output_up_axis': 'Y',
                'normalization_applied': False, 'missing_source_images': metadata['missing_source_images'],
                'warnings': metadata['warnings']}


def main():
    mcp.run(transport='stdio')


if __name__ == '__main__':
    main()

"""Real MCP handshake and conversion tests. Run in the MCP server environment."""
import asyncio
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[5]

def textured_triangle(directory):
    """Create an independent textured OBJ without access to host scene assets."""
    from PIL import Image

    Image.new("RGB", (4, 4), (18, 110, 240)).save(directory / "blue.png")
    (directory / "triangle.mtl").write_text("newmtl blue\nKd 1 1 1\nmap_Kd blue.png\n")
    source = directory / "triangle.obj"
    source.write_text(
        "mtllib triangle.mtl\no triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nusemtl blue\nf 1/1 2/2 3/3\n"
    )
    return source


async def main(evidence=None):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    (ROOT/'runs/support').mkdir(parents=True,exist_ok=True)
    evidence = Path(evidence).resolve() if evidence else Path(tempfile.mkdtemp(prefix='asset-conversion-',dir=ROOT/'runs/support'))
    evidence.mkdir(parents=True, exist_ok=True)
    if (evidence/'mcp_test_results.json').exists():raise FileExistsError('Use a new smoke output directory')
    output = Path(tempfile.mkdtemp(prefix='mcp-test-', dir=evidence))
    env['ASSET_CONVERTER_OUTPUT_DIR'] = str(output)
    params = StdioServerParameters(command=sys.executable, args=['-I', '-m', 'asset_conversion_mcp.server'], env=env)
    records = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {tool.name for tool in (await session.list_tools()).tools}
            assert names == {'supported_formats', 'convert_model', 'inspect_glb'}, names
            formats = await session.call_tool('supported_formats', {})
            assert formats.structuredContent['worker_available'], formats
            for extension in ['obj']:
                source = textured_triangle(evidence)
                dest = output/('\u6d4b\u8bd5 model '+extension+'.glb')
                response = await session.call_tool('convert_model', {'source': str(source), 'destination': str(dest)})
                assert not response.isError, response
                result = response.structuredContent
                assert result['success'], result
                assert result['inspection']['meshes'] > 0, result
                assert result['inspection']['base_color_textured_materials'] > 0, result
                assert result['inspection']['embedded_images'] > 0, result
                assert not result['missing_source_images'], result
                inspected = await session.call_tool('inspect_glb', {'path': str(dest)})
                assert inspected.structuredContent['sha256'] == result['inspection']['sha256']
                records.append(result)
                # An accidental retry must never clobber the previous conversion.
                retry = await session.call_tool('convert_model', {'source': str(source), 'destination': str(dest)})
                assert retry.isError, retry
            missing = await session.call_tool('convert_model', {'source': str(output/'missing.blend')})
            assert missing.isError
            bad = output/'invalid.blend'
            bad.write_bytes(b'not a Blender file')
            failed = await session.call_tool('convert_model', {'source': str(bad)})
            assert not failed.isError and not failed.structuredContent['success'], failed
            assert Path(failed.structuredContent['log_path']).is_file()
            records.append({'invalid_file_error': failed.structuredContent})
    (evidence/'mcp_test_results.json').write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print('PASS: real MCP handshake, textured OBJ conversion, inspect, Unicode/spaces, no-clobber and error handling')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    asyncio.run(main(parser.parse_args().output))

"""Apply appearance-only variants to existing URDF and GLB assets."""

import os
import xml.etree.ElementTree as ET

import numpy as np


def finish_furniture(source, destination, colors):
    """Rebase the same URDF meshes; recolor only visual materials of selected links/parts."""
    tree = ET.parse(source)
    for mesh in tree.iter("mesh"):
        original = (source.parent / mesh.get("filename")).resolve(strict=True)
        mesh.set("filename", os.path.relpath(original, destination.parent))
    used = set()
    for link in tree.findall("link"):
        for visual in link.findall("visual"):
            if visual.find("material[@name='porcelain_trim']") is not None:
                continue
            material = visual.find("material/color")
            if material is None:
                continue
            keys = (link.get("name") + "/" + visual.get("name"), link.get("name"))
            key = next((key for key in keys if key in colors), None)
            if key:
                material.set("rgba", " ".join(map(str, [*colors[key], 1])))
                used.add(key)
    if used != set(colors):
        raise ValueError(f"Unknown furniture finish: {set(colors) - used}")
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return destination


def finish_glb(source, destination, finishes, *, exclude_black_padding=False):
    """Change only selected PBR colors or texture pixels, keeping UVs and geometry intact."""
    import io
    import json
    import struct
    from PIL import Image, ImageColor

    data = source.read_bytes()
    n, tag = struct.unpack_from("<I4s", data, 12)
    assert data[:4] == b"glTF" and tag == b"JSON"
    doc = json.loads(data[20 : 20 + n])
    blob = bytearray(data[28 + n :])
    seen = set()
    for mat in doc["materials"]:
        name = mat.get("name", "__unnamed__")
        if name not in finishes and "name" not in mat:
            # Some procedural GLBs group distinct surfaces by their original
            # linear RGB factor rather than assigning material names.
            factor = mat["pbrMetallicRoughness"].get("baseColorFactor")
            if factor is not None:
                name = "rgb:" + bytes(round(c * 255) for c in factor[:3]).hex()
        if name not in finishes:
            continue
        seen.add(name)
        rgb = np.array(ImageColor.getrgb(finishes[name])) / 255
        pbr = mat["pbrMetallicRoughness"]
        if "baseColorTexture" not in pbr:
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
            pbr["baseColorFactor"] = [*linear, pbr.get("baseColorFactor", [1] * 4)[3]]
            continue
        tex = doc["textures"][pbr["baseColorTexture"]["index"]]
        image = doc["images"][tex["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as im:
            rgba = np.array(im.convert("RGBA"))
        lum = rgba[:, :, :3] @ [0.2126, 0.7152, 0.0722]
        # Scan UV atlases may be mostly unused black padding, not surface color.
        sample = lum[lum > 0] if exclude_black_padding and lum.any() else lum
        rgba[:, :, :3] = np.clip(
            lum[:, :, None] / max(np.percentile(sample, 65), 1) * (255 * rgb), 0, 255
        )
        png = io.BytesIO()
        Image.fromarray(rgba).save(png, format="PNG")
        patch = png.getvalue()
        image["bufferView"] = len(doc["bufferViews"])
        image["mimeType"] = "image/png"
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(blob), byteLength=len(patch))
        )
        blob.extend(patch + b"\0" * (-len(patch) % 4))
    if seen != set(finishes):
        raise ValueError(f"Unmatched finish materials: {set(finishes) - seen}")
    doc["buffers"][0]["byteLength"] = len(blob)
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(
        struct.pack(
            "<4sIIII", b"glTF", 2, 28 + len(header) + len(blob), len(header), 0x4E4F534A
        )
        + header
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )
    return destination

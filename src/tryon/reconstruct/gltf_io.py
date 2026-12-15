"""Minimal GLB 2.0 writer/reader for HALO-generated garments (no third-party glTF library).

The file is a standard skinned glTF that Blender or any viewer can open:
* one mesh node "HALO_Tshirt" with POSITION, NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0 and the
  custom attribute `_HALO_PANEL` (panel coordinates, see geometry.py);
* a skin whose joints are the 11 runtime bones in runtime index order with runtime names, so
  JOINTS_0 values are runtime bone indices directly; joint nodes carry the bind-pose bone frames;
* embedded PNGs: the front|back|plain albedo atlas and, for groomed garments, a tangent-space
  normal map and an ORM map (glTF occlusion + metallicRoughness) in the same layout, plus the raw
  (ungroomed) photo atlas referenced from extras["raw_albedo_texture"]; double-sided material;
* `asset.extras["halo"]` with the format marker and the garment metadata.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HALO_FORMAT = "halo.garment/1"
_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942
_COMP = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


@dataclass
class HaloGlb:
    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    uvs: np.ndarray  # (V, 2) float32, glTF convention (v = 0 at the top of the image)
    joints: np.ndarray  # (V, 4) uint8 runtime bone indices (only the first 2 slots are used)
    weights: np.ndarray  # (V, 4) float32
    panel: np.ndarray  # (V, 4) float32
    indices: np.ndarray  # (T, 3) uint32
    joint_names: list[str]
    bind_frames: np.ndarray  # (J, 4, 4) global joint matrices (column-vector convention)
    inverse_bind: np.ndarray  # (J, 4, 4)
    texture_rgb: np.ndarray  # (H, W, 3) uint8, row 0 = top
    extras: dict[str, Any]
    normal_rgb: np.ndarray | None = None  # tangent-space normal map, same layout as texture_rgb
    orm_rgb: np.ndarray | None = None  # R occlusion, G roughness, B metallic
    raw_rgb: np.ndarray | None = None  # ungroomed photo atlas


class _Builder:
    def __init__(self) -> None:
        self.blob = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def _view(self, data: bytes, target: int | None) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.blob.extend(data)
        self.views.append(view)
        return len(self.views) - 1

    def accessor(
        self, arr: np.ndarray, gl_type: str, comp: int, target: int | None, minmax: bool = False
    ) -> int:
        arr = np.ascontiguousarray(arr, dtype=_COMP[comp])
        count = arr.shape[0]
        acc: dict[str, Any] = {
            "bufferView": self._view(arr.tobytes(), target),
            "componentType": comp,
            "count": int(count),
            "type": gl_type,
        }
        if minmax:
            flat = arr.reshape(count, -1)
            acc["min"] = [float(v) for v in flat.min(axis=0)]
            acc["max"] = [float(v) for v in flat.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def image(self, png: bytes) -> int:
        return self._view(png, None)


def _col_major(m: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(m, np.float64).T.reshape(-1)]


def write_halo_glb(path: Path, g: HaloGlb, mesh_name: str = "HALO_Tshirt") -> None:
    b = _Builder()
    attrs = {
        "POSITION": b.accessor(g.positions, "VEC3", 5126, _ARRAY_BUFFER, minmax=True),
        "NORMAL": b.accessor(g.normals, "VEC3", 5126, _ARRAY_BUFFER),
        "TEXCOORD_0": b.accessor(g.uvs, "VEC2", 5126, _ARRAY_BUFFER),
        "JOINTS_0": b.accessor(g.joints, "VEC4", 5121, _ARRAY_BUFFER),
        "WEIGHTS_0": b.accessor(g.weights, "VEC4", 5126, _ARRAY_BUFFER),
        "_HALO_PANEL": b.accessor(g.panel, "VEC4", 5126, _ARRAY_BUFFER),
    }
    idx = b.accessor(g.indices.reshape(-1), "SCALAR", 5125, _ELEMENT_ARRAY_BUFFER)
    ibm = b.accessor(
        np.stack([np.asarray(m, np.float32).T for m in g.inverse_bind]).reshape(-1, 16), "MAT4", 5126, None
    )

    def png(rgb: np.ndarray) -> int:
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb, np.uint8)).save(buf, format="PNG")
        return b.image(buf.getvalue())

    images = [{"bufferView": png(g.texture_rgb), "mimeType": "image/png"}]
    material: dict[str, Any] = {
        "name": "HALO_Fabric",
        "doubleSided": True,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.9,
        },
    }
    extras = dict(g.extras)
    for key, arr in (("normal", g.normal_rgb), ("orm", g.orm_rgb), ("raw", g.raw_rgb)):
        if arr is None:
            continue
        if arr.shape != g.texture_rgb.shape:
            raise ValueError(f"{key} map {arr.shape} does not match the albedo atlas {g.texture_rgb.shape}")
        images.append({"bufferView": png(arr), "mimeType": "image/png"})
        tex_i = len(images) - 1
        if key == "normal":
            material["normalTexture"] = {"index": tex_i}
        elif key == "orm":
            material["occlusionTexture"] = {"index": tex_i}
            material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": tex_i}
            material["pbrMetallicRoughness"]["roughnessFactor"] = 1.0
        else:
            extras["raw_albedo_texture"] = tex_i

    n_j = len(g.joint_names)
    # node 0 = root, nodes 1..J = joints (children of root), node J+1 = mesh
    nodes: list[dict[str, Any]] = [{"name": "HALO_Rig", "children": list(range(1, n_j + 2))}]
    for name, m in zip(g.joint_names, g.bind_frames, strict=True):
        nodes.append({"name": name, "matrix": _col_major(m)})
    nodes.append({"name": mesh_name, "mesh": 0, "skin": 0})
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "HALO reconstruct", "extras": {"halo": extras}},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "skins": [
            {
                "name": "HALO_Skin",
                "joints": list(range(1, n_j + 1)),
                "inverseBindMatrices": ibm,
                "skeleton": 0,
            }
        ],
        "meshes": [
            {
                "name": mesh_name,
                "primitives": [{"attributes": attrs, "indices": idx, "material": 0, "mode": 4}],
            }
        ],
        "materials": [material],
        "textures": [{"source": i, "sampler": 0} for i in range(len(images))],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": images,
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": len(b.blob)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    blob = bytes(b.blob) + b"\0" * (-len(b.blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    out = struct.pack("<III", _MAGIC, 2, total) + struct.pack("<II", len(js), _JSON) + js
    out += struct.pack("<II", len(blob), _BIN) + blob
    path.write_bytes(out)


def _parse(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 28:
        raise ValueError(f"not a GLB file: {path}")
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != _MAGIC or version != 2:
        raise ValueError(f"not a glTF 2.0 binary: {path}")
    j_len, j_type = struct.unpack_from("<II", data, 12)
    if j_type != _JSON:
        raise ValueError("missing JSON chunk")
    gltf = json.loads(data[20 : 20 + j_len].decode("utf-8"))
    off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", data, off)
    if b_type != _BIN:
        raise ValueError("missing BIN chunk")
    return gltf, data[off + 8 : off + 8 + b_len]


def _read(gltf: dict[str, Any], blob: bytes, i: int) -> np.ndarray:
    acc = gltf["accessors"][i]
    view = gltf["bufferViews"][acc["bufferView"]]
    dt = np.dtype(_COMP[acc["componentType"]])
    nc = _NCOMP[acc["type"]]
    count = int(acc["count"])
    start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride", 0)) or nc * dt.itemsize
    if stride != nc * dt.itemsize:
        raise ValueError("interleaved accessors are not used by HALO garments")
    arr = np.frombuffer(blob, dtype=dt, count=count * nc, offset=start).reshape(count, nc).copy()
    if acc.get("normalized") and dt != np.float32:
        arr = arr.astype(np.float32) / float(np.iinfo(dt).max)
    return arr


def read_halo_glb(path: Path) -> HaloGlb:
    """Read a HALO garment GLB. Raises ValueError if it is not one."""
    gltf, blob = _parse(path)
    extras = ((gltf.get("asset") or {}).get("extras") or {}).get("halo")
    if not isinstance(extras, dict) or extras.get("format") != HALO_FORMAT:
        raise ValueError(f"{path} is not a HALO garment ({HALO_FORMAT} marker missing)")
    if len(gltf.get("meshes", [])) != 1 or len(gltf["meshes"][0]["primitives"]) != 1:
        raise ValueError("HALO garments contain exactly one mesh with one primitive")
    prim = gltf["meshes"][0]["primitives"][0]
    a = prim["attributes"]
    for key in ("POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0", "_HALO_PANEL"):
        if key not in a:
            raise ValueError(f"missing vertex attribute {key}")
    skin = gltf["skins"][0]
    names = [gltf["nodes"][j].get("name", "") for j in skin["joints"]]
    frames = []
    for j in skin["joints"]:
        m = gltf["nodes"][j].get("matrix")
        frames.append(np.asarray(m, np.float64).reshape(4, 4).T if m else np.eye(4))
    ibm = _read(gltf, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

    def image(tex_i: int | None) -> np.ndarray | None:
        if tex_i is None:
            return None
        img = gltf["images"][gltf["textures"][int(tex_i)]["source"]]
        view = gltf["bufferViews"][img["bufferView"]]
        o = int(view.get("byteOffset", 0))
        png = blob[o : o + int(view["byteLength"])]
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

    mat = (gltf.get("materials") or [{}])[0]
    pbr = mat.get("pbrMetallicRoughness", {})
    tex = image(pbr.get("baseColorTexture", {}).get("index", 0))
    return HaloGlb(
        positions=_read(gltf, blob, a["POSITION"]).astype(np.float32),
        normals=_read(gltf, blob, a["NORMAL"]).astype(np.float32),
        uvs=_read(gltf, blob, a["TEXCOORD_0"]).astype(np.float32),
        joints=_read(gltf, blob, a["JOINTS_0"]),
        weights=_read(gltf, blob, a["WEIGHTS_0"]).astype(np.float32),
        panel=_read(gltf, blob, a["_HALO_PANEL"]).astype(np.float32),
        indices=_read(gltf, blob, prim["indices"]).reshape(-1, 3).astype(np.uint32),
        joint_names=names,
        bind_frames=np.asarray(frames, np.float32),
        inverse_bind=ibm.astype(np.float32),
        texture_rgb=tex,
        extras=extras,
        normal_rgb=image(mat.get("normalTexture", {}).get("index")),
        orm_rgb=image(pbr.get("metallicRoughnessTexture", {}).get("index")),
        raw_rgb=image(extras.get("raw_albedo_texture")),
    )

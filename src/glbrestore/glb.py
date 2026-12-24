"""Minimal GLB 2.0 container: load, typed accessor access, append, prune, save."""
import copy
import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
CTYPE = {np.dtype(v): k for k, v in DTYPE.items()}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TYPE = {v: k for k, v in WIDTH.items()}
MAX_FILE_BYTES = 1 << 30
MAX_EMPTY_COUNT = 10_000_000  # elements in an accessor that has no data to back it
UNREADABLE = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")


class GlbError(Exception):
    """The file is not a GLB this tool can process safely."""


class Glb:
    def __init__(self, js, binary=b"", base_dir=None):
        self.json, self.bin, self.base_dir = js, bytearray(binary), base_dir

    @classmethod
    def load(cls, path):
        size = os.path.getsize(path)
        if size > MAX_FILE_BYTES:
            raise GlbError(f"file is {size} bytes; the limit is {MAX_FILE_BYTES}")
        g = cls.from_bytes(Path(path).read_bytes())
        g.base_dir = Path(path).resolve().parent
        return g

    @classmethod
    def from_bytes(cls, raw):
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise GlbError("not a binary glTF (.glb) file")
        version, total = struct.unpack_from("<II", raw, 4)
        if version != 2 or total > len(raw):
            raise GlbError(f"unsupported version {version} or truncated file ({len(raw)} of {total} bytes)")
        js, binary, off = None, b"", 12
        while off + 8 <= total:
            n, kind = struct.unpack_from("<I4s", raw, off)
            chunk = raw[off + 8:off + 8 + n]
            if len(chunk) != n:
                raise GlbError("truncated chunk")
            if kind == b"JSON":
                try:
                    js = json.loads(chunk, parse_constant=_reject_constant)
                except (ValueError, RecursionError) as e:
                    raise GlbError(f"invalid JSON chunk: {type(e).__name__}") from None
            elif kind == b"BIN\0":
                binary = chunk
            off += 8 + n
        if not isinstance(js, dict):
            raise GlbError("missing JSON chunk")
        try:
            check_references(js)
        except (TypeError, AttributeError, KeyError, ValueError, RecursionError) as e:
            raise GlbError(f"malformed glTF JSON ({type(e).__name__}: {e})") from None
        return cls(js, binary)

    def clone(self):
        return Glb(copy.deepcopy(self.json), bytes(self.bin), self.base_dir)

    def to_bytes(self):
        body = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        js = dict(self.json)
        if body:
            js["buffers"] = [{"byteLength": len(body)}]
        text = json.dumps(js, separators=(",", ":"), allow_nan=False).encode()
        text += b" " * (-len(text) % 4)
        chunks = struct.pack("<I4s", len(text), b"JSON") + text
        if body:
            chunks += struct.pack("<I4s", len(body), b"BIN\0") + body
        return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks

    def save(self, path):
        """Atomic: a failed write never leaves a half-written asset."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = self.to_bytes()
        handle, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(handle, "wb") as f:
                f.write(raw)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise

    # --- reading -----------------------------------------------------------------------------
    def view_bytes(self, i):
        v = self.json["bufferViews"][i]
        if v.get("buffer", 0) != 0 or "uri" in self.json.get("buffers", [{}])[0]:
            raise GlbError("external buffers are not supported; pack the asset as a self-contained .glb")
        a = v.get("byteOffset", 0)
        raw = bytes(self.bin[a:a + v["byteLength"]])
        if len(raw) != v["byteLength"]:
            raise GlbError(f"bufferView {i} exceeds the BIN chunk")
        return raw

    def accessor(self, i):
        """Accessor in its stored component type, shape (count, components)."""
        a = self.json["accessors"][i]
        if "sparse" in a:
            raise GlbError(f"accessor {i} is sparse, which BoneDry ignores; bake it before rigging")
        dt, w, n = np.dtype(DTYPE[a["componentType"]]).newbyteorder("<"), WIDTH[a["type"]], a["count"]
        if "bufferView" not in a:
            if n > MAX_EMPTY_COUNT:
                raise GlbError(f"accessor {i} declares a count of {n} without any data")
            return np.zeros((n, w), dt)
        raw = self.view_bytes(a["bufferView"])
        size = dt.itemsize * w
        stride = self.json["bufferViews"][a["bufferView"]].get("byteStride", size)
        off = a.get("byteOffset", 0)
        if stride < size:
            raise GlbError(f"accessor {i}: byteStride {stride} is smaller than its {size}-byte elements")
        if n and off + stride * (n - 1) + size > len(raw):
            raise GlbError(f"accessor {i} exceeds its bufferView")
        if n == 0:
            return np.zeros((0, w), dt)
        return np.ndarray((n, w), dt, raw, off, (stride, dt.itemsize)).copy()

    def floats(self, i):
        """Accessor as float64 with integer normalisation applied."""
        x = self.accessor(i)
        if x.dtype.kind != "f" and self.json["accessors"][i].get("normalized"):
            return np.maximum(x / np.iinfo(x.dtype).max, -1.0)
        return x.astype(np.float64)

    def image_bytes(self, i):
        return self.view_bytes(self.json["images"][i]["bufferView"])

    # --- writing -----------------------------------------------------------------------------
    def add_view(self, raw, **kw):
        self.bin += b"\0" * (-len(self.bin) % 4)
        views = self.json.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(raw), **kw})
        self.bin += raw
        return len(views) - 1

    def add_accessor(self, x, target=34962, minmax=False, normalized=False):
        x = np.ascontiguousarray(x)
        if x.dtype == np.float64:
            x = x.astype(np.float32)
        a = {"bufferView": self.add_view(x.tobytes(), target=target), "componentType": CTYPE[x.dtype], "count": len(x), "type": TYPE[x.shape[1]]}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"], a["max"] = x.min(0).tolist(), x.max(0).tolist()
        self.json.setdefault("accessors", []).append(a)
        return len(self.json["accessors"]) - 1

    # --- scene -------------------------------------------------------------------------------
    def world_matrices(self):
        """Node index -> 4x4 world matrix, for nodes reachable from the active scene."""
        nodes = self.json.get("nodes", [])
        scenes = self.json.get("scenes")
        if scenes:
            roots = scenes[self.json.get("scene", 0)].get("nodes", [])
        else:
            kids = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in kids]
        out, stack = {}, [(i, np.eye(4)) for i in reversed(roots)]
        while stack:
            i, parent = stack.pop()
            if i in out:
                raise GlbError(f"node {i} has more than one parent or is part of a cycle")
            out[i] = parent @ local_matrix(nodes[i])
            stack += [(c, out[i]) for c in reversed(nodes[i].get("children", []))]
        return out

    def prune(self):
        """Copy with only the materials, textures, accessors and bufferViews still in use."""
        g = self.clone()
        j = g.json

        def keep(table, used):
            order = sorted(used)
            if table in j:
                j[table] = [j[table][i] for i in order]
                if not j[table]:
                    del j[table]
            return {old: new for new, old in enumerate(order)}

        prims = [p for m in j.get("meshes", []) for p in m["primitives"]]
        m = keep("materials", {p["material"] for p in prims if "material" in p})
        for p in prims:
            if "material" in p:
                p["material"] = m[p["material"]]
        infos = [t for x in j.get("materials", []) for t in texture_infos(x)]
        m = keep("textures", {t["index"] for t in infos})
        for t in infos:
            t["index"] = m[t["index"]]
        slots = [d for t in j.get("textures", []) for d in texture_sources(t)]
        m = keep("images", {d["source"] for d in slots})
        for d in slots:
            d["source"] = m[d["source"]]
        with_sampler = [t for t in j.get("textures", []) if "sampler" in t]
        m = keep("samplers", {t["sampler"] for t in with_sampler})
        for t in with_sampler:
            t["sampler"] = m[t["sampler"]]

        refs = [(d, k) for p in prims for d in [p["attributes"], *p.get("targets", [])] for k in d]
        refs += [(p, "indices") for p in prims if "indices" in p]
        refs += [(s, "inverseBindMatrices") for s in j.get("skins", []) if "inverseBindMatrices" in s]
        refs += [(s, k) for a in j.get("animations", []) for s in a["samplers"] for k in ("input", "output")]
        m = keep("accessors", {d[k] for d, k in refs})
        for d, k in refs:
            d[k] = m[d[k]]
        holders = [x for x in j.get("accessors", []) + j.get("images", []) if "bufferView" in x]
        used = sorted({x["bufferView"] for x in holders})
        old, src = j.get("bufferViews", []), self
        g.bin, j["bufferViews"] = bytearray(), []
        m = {}
        for i in used:
            extra = {k: v for k, v in old[i].items() if k not in ("buffer", "byteOffset", "byteLength")}
            m[i] = g.add_view(src.view_bytes(i), **extra)
        for x in holders:
            x["bufferView"] = m[x["bufferView"]]
        return g


def _reject_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def check_references(j):
    """Reject wrong types and out-of-range indices up front (Python would let -1 wrap around)."""
    tables = ("scenes", "nodes", "meshes", "skins", "animations", "materials", "textures", "images", "samplers", "accessors", "bufferViews")
    size = {}
    for t in tables:
        rows = j.get(t, [])
        if not isinstance(rows, list) or not all(isinstance(x, dict) for x in rows):
            raise GlbError(f"'{t}' must be an array of objects")
        size[t] = len(rows)

    def ref(holder, key, table, limit=None):
        if key in holder:
            whole(holder[key], key, (size[table] if limit is None else limit) - 1)

    def whole(v, what, top=None):
        if type(v) is not int or v < 0 or top is not None and v > top:
            raise GlbError(f"{what}: {v!r} is not a valid index or size")

    ref(j, "scene", "scenes")
    for s in j.get("scenes", []):
        for n in s.get("nodes", []):
            whole(n, "scene node", size["nodes"] - 1)
    for n in j.get("nodes", []):
        ref(n, "mesh", "meshes")
        ref(n, "skin", "skins")
        for c in n.get("children", []):
            whole(c, "child node", size["nodes"] - 1)
        for k, w in (("matrix", 16), ("rotation", 4), ("translation", 3), ("scale", 3)):
            if k in n and (len(n[k]) != w or not all(type(x) in (int, float) and abs(x) < 1e30 for x in n[k])):
                raise GlbError(f"node {k} is not {w} finite numbers")
        if not isinstance(n.get("name", ""), str):
            raise GlbError("node name is not a string")
    for m in j.get("meshes", []):
        for p in m["primitives"]:
            ref(p, "indices", "accessors")
            ref(p, "material", "materials")
            for d in [p["attributes"], *p.get("targets", [])]:
                for k in d:
                    ref(d, k, "accessors")
    for s in j.get("skins", []):
        ref(s, "inverseBindMatrices", "accessors")
        for n in s["joints"]:
            whole(n, "joint node", size["nodes"] - 1)
    for a in j.get("animations", []):
        for s in a["samplers"]:
            ref(s, "input", "accessors")
            ref(s, "output", "accessors")
        for c in a["channels"]:
            whole(c["sampler"], "animation sampler", len(a["samplers"]) - 1)
            ref(c["target"], "node", "nodes")
    for m in j.get("materials", []):
        for t in texture_infos(m):
            ref(t, "index", "textures")
    for t in j.get("textures", []):
        ref(t, "sampler", "samplers")
        for d in texture_sources(t):
            ref(d, "source", "images")
    for x in j.get("images", []):
        ref(x, "bufferView", "bufferViews")
    for a in j.get("accessors", []):
        ref(a, "bufferView", "bufferViews")
        whole(a["count"], "accessor count")
        whole(a.get("byteOffset", 0), "accessor byteOffset")
        if a["componentType"] not in DTYPE or a["type"] not in (*WIDTH, "MAT2", "MAT3"):
            raise GlbError(f"unknown accessor type {a['componentType']!r}/{a['type']!r}")
    for v in j.get("bufferViews", []):
        for k in ("buffer", "byteOffset", "byteStride"):
            whole(v.get(k, 0), k)
        whole(v["byteLength"], "byteLength")


def local_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = np.array(n.get("rotation", (0, 0, 0, 1)), float) / (np.linalg.norm(n.get("rotation", (0, 0, 0, 1))) or 1)
    m = np.eye(4)
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", (1, 1, 1)), float)
    m[:3, 3] = n.get("translation", (0, 0, 0))
    return m


def texture_infos(x):
    """Every textureInfo dict inside a material, including those nested in extensions."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k.lower().endswith("texture") and isinstance(v, dict) and "index" in v:
                yield v
            yield from texture_infos(v)
    elif isinstance(x, list):
        for v in x:
            yield from texture_infos(v)


def texture_sources(t):
    """Dicts holding an image index: the texture itself and e.g. KHR_texture_basisu."""
    return [d for d in [t, *t.get("extensions", {}).values()] if isinstance(d, dict) and "source" in d]

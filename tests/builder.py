"""Test-only GLB builder. Deliberately independent of glbrestore's own reader/writer."""
import json
import struct

import numpy as np

CT = {np.dtype("u1"): 5121, np.dtype("u2"): 5123, np.dtype("u4"): 5125, np.dtype("f4"): 5126}
TY = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}
PNG_A = b"\x89PNG\r\n\x1a\nAAAA-first-image"
PNG_B = b"\x89PNG\r\n\x1a\nBBBB-second"


class Builder:
    def __init__(self):
        self.j = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [],
                  "meshes": [], "accessors": [], "bufferViews": []}
        self.b = bytearray()

    def view(self, raw):
        while len(self.b) % 4:
            self.b.append(0)
        self.j["bufferViews"].append({"buffer": 0, "byteOffset": len(self.b), "byteLength": len(raw)})
        self.b += raw
        return len(self.j["bufferViews"]) - 1

    def acc(self, a, normalized=False):
        a = np.asarray(a)
        a = a.reshape(len(a), -1)
        d = {"bufferView": self.view(a.tobytes()), "componentType": CT[a.dtype], "count": len(a), "type": TY[a.shape[1]]}
        if normalized:
            d["normalized"] = True
        if a.shape[1] == 3 and a.dtype == np.float32:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.j["accessors"].append(d)
        return len(self.j["accessors"]) - 1

    def prim(self, idx=None, material=None, mode=None, targets=None, **attrs):
        p = {"attributes": {k: (v if isinstance(v, int) else self.acc(v)) for k, v in attrs.items()}}
        if idx is not None:
            p["indices"] = self.acc(np.asarray(idx, np.uint32).reshape(-1))
        if material is not None:
            p["material"] = material
        if mode is not None:
            p["mode"] = mode
        if targets:
            p["targets"] = [{"POSITION": self.acc(t)} for t in targets]
        return p

    def node(self, name, prims=None, root=True, **kw):
        n = {"name": name, **kw}
        if prims is not None:
            self.j["meshes"].append({"name": name, "primitives": prims})
            n["mesh"] = len(self.j["meshes"]) - 1
        self.j["nodes"].append(n)
        i = len(self.j["nodes"]) - 1
        if root:
            self.j["scenes"][0]["nodes"].append(i)
        return i

    def textures(self, *pngs):
        self.j["images"] = [{"mimeType": "image/png", "bufferView": self.view(p)} for p in pngs]
        self.j["samplers"] = [{"wrapS": 33071, "wrapT": 10497}]
        self.j["textures"] = [{"source": i, "sampler": 0} for i in range(len(pngs))]

    def bytes(self):
        while len(self.b) % 4:
            self.b.append(0)
        j = dict(self.j, buffers=[{"byteLength": len(self.b)}])
        s = json.dumps(j).encode()
        s += b" " * (-len(s) % 4)
        return (b"glTF" + struct.pack("<II", 2, 28 + len(s) + len(self.b)) + struct.pack("<I4s", len(s), b"JSON") + s
                + struct.pack("<I4s", len(self.b), b"BIN\0") + bytes(self.b))


def cube_sphere(n=4, radius=1.0, center=(0, 0, 0)):
    """Cube-sphere: 6 UV charts, vertices split along chart seams, UVs unique everywhere."""
    P, UV, T = [], [], []
    g = np.linspace(-1, 1, n + 1)
    for f in range(6):
        base = len(P)
        ax, s = f // 2, 1 if f % 2 else -1
        for i in range(n + 1):
            for k in range(n + 1):
                v = np.zeros(3)
                v[ax], v[(ax + 1) % 3], v[(ax + 2) % 3] = s, g[i], g[k]
                P.append(v / np.linalg.norm(v))
                UV.append(((f % 3 + .05 + .9 * i / n) / 3, (f // 3 + .05 + .9 * k / n) / 2))
        for i in range(n):
            for k in range(n):
                a, b, c, d = base + i * (n + 1) + k, base + (i + 1) * (n + 1) + k, base + (i + 1) * (n + 1) + k + 1, base + i * (n + 1) + k + 1
                T += [(a, b, c), (a, c, d)] if s > 0 else [(a, c, b), (a, d, c)]
    N = np.array(P, np.float32)
    return dict(P=(np.array(P) * radius + center).astype(np.float32), N=N, UV=np.array(UV, np.float32), T=np.array(T, np.uint32))


def source_glb(mesh, *, materials=1, name="body", node_kw=None, extra=None, uv=None, split=None):
    """Textured source. materials=2 splits triangles into two primitives with different textures."""
    b = Builder()
    b.textures(PNG_A, PNG_B)
    b.j["materials"] = [
        {"name": "suit", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "doubleSided": True},
        {"name": "skin", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
    ][:materials]
    uv = mesh["UV"] if uv is None else uv
    prims = []
    parts = np.array_split(mesh["T"], materials) if split is None else [mesh["T"][:split], mesh["T"][split:]]
    for m, t in enumerate(parts):
        used, inv = np.unique(t, return_inverse=True)
        prims.append(b.prim(inv.reshape(-1, 3), m, POSITION=mesh["P"][used], NORMAL=mesh["N"][used], TEXCOORD_0=uv[used]))
    b.node(name, prims, **(node_kw or {}))
    if extra:
        extra(b)
    return b.bytes()


def flat(mesh, materials=1):
    """What BoneDry's importer does with a multi-primitive mesh: concatenate."""
    P, T, base = [], [], 0
    for t in np.array_split(mesh["T"], materials):
        used, inv = np.unique(t, return_inverse=True)
        P.append(mesh["P"][used])
        T.append(inv.reshape(-1, 3) + base)
        base += len(used)
    return np.concatenate(P), np.concatenate(T)


def rigged_glb(P, T, *, name="body", skinned=True, targets=None, link_kw=None, more=None):
    """BoneDry-shaped output: flat link nodes, one skinned mesh, one clip, no UVs or textures."""
    P = np.asarray(P, np.float32)
    b = Builder()
    root = b.node("rig", children=[])
    b.j["materials"] = [{"name": "suit", "pbrMetallicRoughness": {"baseColorFactor": [.68, .72, .78, 1]}}]
    N = np.tile(np.array([0, 0, 1], np.float32), (len(P), 1))
    a = b.node("bone_a", root=False, translation=[0, -1, 0])
    c = b.node("bone_b", root=False, translation=[0, 1, 0])
    kids = [a, c]
    if skinned:
        w = np.clip(P[:, 1] * .5 + .5, 0, 1).astype(np.float32)
        W = np.stack([1 - w, w, 0 * w, 0 * w], 1).astype(np.float32)
        J = np.tile(np.array([0, 1, 0, 0], np.uint16), (len(P), 1))
        ibm = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        ibm[0, 3, 1], ibm[1, 3, 1] = 1, -1  # column-major storage
        b.j["skins"] = [{"inverseBindMatrices": b.acc(ibm.reshape(2, 16)), "joints": [a, c]}]
        kids.append(b.node(name, [b.prim(T, 0, targets=targets, POSITION=P, NORMAL=N, JOINTS_0=J, WEIGHTS_0=W)], root=False, skin=0))
    else:
        kids.append(b.node(name, [b.prim(T, 0, POSITION=P, NORMAL=N)], root=False, **(link_kw or {})))
    b.j["nodes"][root]["children"] = kids
    q = np.array([[0, 0, 0, 1], [0, 0, .5, .8660254]], np.float32)
    b.j["animations"] = [{"name": "walk", "samplers": [{"input": b.acc(np.array([0, 1], np.float32)), "output": b.acc(q), "interpolation": "LINEAR"}],
                          "channels": [{"sampler": 0, "target": {"node": c, "path": "rotation"}}], "extras": {"bonedry": {"events": ["step"]}}}]
    if more:
        more(b)
    return b.bytes()

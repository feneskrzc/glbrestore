"""Prepare sources for BoneDry and graft lost asset data back onto its output."""
import copy
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import numpy as np

from .glb import UNREADABLE, GlbError, texture_infos, texture_sources
from .match import CorrespondenceError, match_triangles

SUFFIX = "__glbrestore"  # hides `_LOD<n>` from BoneDry's importer so bind_skin() also skins the LODs
LOD = re.compile(r"^(.*?)_?LOD([1-9]\d*)$", re.I)
GENERATED = ("cloth_", "PROP_")


@dataclass(frozen=True)
class Options:
    scale: float = 1.0           # factor BoneDry applied to the rig, e.g. scale_rig(0.65)
    tolerance: float = 1e-5      # relative to the source mesh's bounding-box diagonal
    normals: str = "source"      # "source" also restores tangents; "keep" leaves BoneDry's normals
    allow_unmatched: tuple = ()  # node names that may stay unrepaired / be missing


def real_name(name):
    return name[:-len(SUFFIX)] if name.endswith(SUFFIX) else name


def is_hull(name):
    return name[:4].upper() == "UCX_"


def mesh_nodes(g):
    """(node index, name, world matrix) for each mesh instance in the scene."""
    n = g.json.get("nodes", [])
    return [(i, n[i].get("name") or f"node_{i}", w) for i, w in g.world_matrices().items() if "mesh" in n[i]]


def check_readable(g):
    for e in UNREADABLE:
        if e in g.json.get("extensionsRequired", []) or e in g.json.get("extensionsUsed", []):
            raise GlbError(f"{e} is not supported here or by BoneDry; decompress the asset first")


def check_rig(g):
    """Pruning renumbers accessors, views and materials, so refuse constructs whose references we do not follow."""
    j = g.json
    for a in j.get("accessors", []):
        if "sparse" in a:
            raise GlbError("the rigged file has sparse accessors; BoneDry never writes these")
    prims = [p for m in j.get("meshes", []) for p in m["primitives"]]
    for x in [j, *j.get("nodes", []), *j.get("meshes", []), *prims, *j.get("skins", []), *j.get("animations", [])]:
        for e in x.get("extensions", {}):
            if e != "KHR_lights_punctual":
                raise GlbError(f"the rigged file uses {e}, which cannot be rewritten safely")


def read_mesh(g, mesh_index):
    """Concatenate a mesh's primitives the way BoneDry's importer does."""
    P, T, prim_of_tri, attrs, base = [], [], [], [], 0
    if not g.json["meshes"][mesh_index]["primitives"]:
        raise GlbError("mesh has no primitives")
    for k, p in enumerate(g.json["meshes"][mesh_index]["primitives"]):
        if p.get("mode", 4) != 4:
            raise GlbError(f"primitive mode {p['mode']} is not a triangle list; BoneDry misreads it, so triangulate first")
        pos = g.floats(p["attributes"]["POSITION"])
        if not np.isfinite(pos).all():
            raise GlbError("vertex positions are not finite")
        idx = g.accessor(p["indices"]).reshape(-1).astype(np.int64) if "indices" in p else np.arange(len(pos))
        if len(idx) % 3:
            raise GlbError("index count is not a multiple of 3")
        if len(idx) and idx.max() >= len(pos):
            raise GlbError("vertex index out of range")
        for n, a in p["attributes"].items():
            if g.json["accessors"][a]["count"] != len(pos):
                raise GlbError(f"{n} count differs from POSITION count")
        P.append(pos)
        T.append(idx.reshape(-1, 3) + base)
        prim_of_tri.append(np.full(len(idx) // 3, k))
        attrs.append(p["attributes"])
        base += len(pos)
    return np.concatenate(P), np.concatenate(T), np.concatenate(prim_of_tri), attrs


def visual_attributes(g, attrs, counts, normals):
    """Stack NORMAL/TANGENT/TEXCOORD_n/COLOR_n of all primitives into one float table."""
    names = sorted({n for a in attrs for n in a if n.startswith(("TEXCOORD_", "COLOR_")) or (normals and n in ("NORMAL", "TANGENT"))})
    table = {}
    for n in names:
        width = max(g.accessor(a[n]).shape[1] for a in attrs if n in a)
        cols = []
        for a, c in zip(attrs, counts):
            x = np.ones((c, width)) if n.startswith("COLOR_") else np.zeros((c, width))
            if n in a:
                v = g.floats(a[n])
                x[:, :v.shape[1]] = v
            cols.append(x)
        table[n] = np.concatenate(cols)
    return table


def vertex_matrices(g, node, world, count):
    """Per-vertex mesh-local -> bind-pose-world matrices (skinning evaluated at the rest pose)."""
    n = g.json["nodes"][node]
    if "skin" not in n:
        return np.broadcast_to(world[node], (count, 4, 4))
    skin = g.json["skins"][n["skin"]]
    joint = np.stack([world[j] for j in skin["joints"]])
    if "inverseBindMatrices" in skin:
        joint = joint @ g.floats(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    out, total = np.zeros((count, 4, 4)), np.zeros(count)
    a = g.json["meshes"][n["mesh"]]["primitives"][0]["attributes"]
    k = 0
    while f"JOINTS_{k}" in a:
        J, W = g.accessor(a[f"JOINTS_{k}"]).astype(np.int64), g.floats(a[f"WEIGHTS_{k}"])
        for c in range(4):
            out += W[:, c, None, None] * joint[J[:, c]]
            total += W[:, c]
        k += 1
    if (total < 1e-6).any():
        raise GlbError("skinned mesh has vertices without weights")
    return out / total[:, None, None]


class Grafter:
    """Copies materials with their textures, samplers and image bytes from one GLB into another."""

    def __init__(self, src, dst):
        self.src, self.dst, self.done, self.extensions = src, dst, {}, set()

    def _once(self, table, i, build):
        if (table, i) not in self.done:
            item = build(copy.deepcopy(self.src.json[table][i]))
            self._note_extensions(item)
            self.dst.json.setdefault(table, []).append(item)
            self.done[table, i] = len(self.dst.json[table]) - 1
        return self.done[table, i]

    def _note_extensions(self, x):
        if isinstance(x, dict):
            self.extensions |= set(x.get("extensions", {}))
            for v in x.values():
                self._note_extensions(v)
        elif isinstance(x, list):
            for v in x:
                self._note_extensions(v)

    def material(self, i):
        def build(m):
            for t in texture_infos(m):
                t["index"] = self.texture(t["index"])
            return m
        return self._once("materials", i, build)

    def texture(self, i):
        def build(t):
            for d in texture_sources(t):
                d["source"] = self.image(d["source"])
            if "sampler" in t:
                t["sampler"] = self._once("samplers", t["sampler"], lambda s: s)
            return t
        return self._once("textures", i, build)

    def image(self, i):
        def build(m):
            if "bufferView" in m:
                m["bufferView"] = self.dst.add_view(self.src.view_bytes(m["bufferView"]))
            elif not m.get("uri", "").startswith("data:"):
                uri = unquote(m.pop("uri", ""))
                # Judge the text first: merely resolving a UNC path such as //host/share contacts that host.
                if not uri or any(c in uri for c in "\\:\0") or uri.startswith("/") or ".." in PurePosixPath(uri).parts:
                    raise GlbError(f"external image {uri!r} is not a plain relative path")
                root = Path(self.src.base_dir or ".").resolve()
                path = (root / uri).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise GlbError(f"external image {uri!r} is missing or outside the source folder")
                m["mimeType"] = {".png": "image/png", ".ktx2": "image/ktx2", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
                m["bufferView"] = self.dst.add_view(path.read_bytes())
            return m
        return self._once("images", i, build)

    def mesh(self, i, name):
        """Copy a whole mesh verbatim."""
        m = {"name": name, "primitives": []}
        for p in self.src.json["meshes"][i]["primitives"]:
            q = {"attributes": {n: self._accessor(a, n == "POSITION") for n, a in p["attributes"].items() if not n.startswith(("JOINTS_", "WEIGHTS_"))}}
            if "indices" in p:
                q["indices"] = self.dst.add_accessor(self.src.accessor(p["indices"]), target=34963)
            if "material" in p:
                q["material"] = self.material(p["material"])
            m["primitives"].append(q)
        self.dst.json.setdefault("meshes", []).append(m)
        return len(self.dst.json["meshes"]) - 1

    def _accessor(self, i, minmax):
        x, a = self.src.accessor(i), self.src.json["accessors"][i]
        if x.itemsize * x.shape[1] % 4:  # vertex attributes must be 4-byte aligned
            return self.dst.add_accessor(self.src.floats(i), minmax=minmax)
        return self.dst.add_accessor(x, minmax=minmax, normalized=a.get("normalized", False))

    def finish(self):
        for key in ("extensionsUsed", "extensionsRequired"):
            have = set(self.dst.json.get(key, []))
            add = self.extensions if key == "extensionsUsed" else self.extensions & set(self.src.json.get(key, []))
            if have | add:
                self.dst.json[key] = sorted(have | add)


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 1e-20)


class _Pair:
    """A verified source mesh <-> rigged mesh correspondence."""

    def __init__(self, src, s_node, s_world, rig, r_node, r_world, opt):
        S = np.diag([opt.scale] * 3 + [1.0]) @ s_world
        self.src, self.rig, self.opt = src, rig, opt
        self.s_mesh, self.r_mesh = src.json["nodes"][s_node]["mesh"], rig.json["nodes"][r_node]["mesh"]
        sp, st, self.s_prim, self.s_attrs = read_mesh(src, self.s_mesh)
        rp, self.rt, _, r_attrs = read_mesh(rig, self.r_mesh)
        if len(r_attrs) != 1:
            raise GlbError("rigged mesh has several primitives; BoneDry always writes one, is this file already repaired?")
        counts = [src.json["accessors"][a["POSITION"]]["count"] for a in self.s_attrs]
        self.attr = visual_attributes(src, self.s_attrs, counts, opt.normals == "source")
        rows = np.concatenate([np.repeat(np.arange(len(counts)), counts)[:, None], *self.attr.values()], 1)
        self.record = np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1)  # equal iff primitive and all attributes equal
        self.M = vertex_matrices(rig, r_node, r_world, len(rp))
        self.S = S
        sw = sp @ S[:3, :3].T + S[:3, 3]
        rw = np.einsum("nij,nj->ni", self.M[:, :3, :3], rp) + self.M[:, :3, 3]
        if not len(st) or not len(self.rt):
            raise GlbError("mesh has no triangles")
        diag = float(np.linalg.norm(np.ptp(sw, axis=0)))
        if not diag > 0 or not np.isfinite(rw).all():
            raise GlbError("mesh has zero size or a degenerate transform")
        try:
            tri, self.corner, self.stats = match_triangles(sw, st, self.record[st], rw, self.rt, opt.tolerance * diag)
        except CorrespondenceError as e:
            if e.code == "POSITION_MISMATCH" and diag > 0:
                k = float(np.linalg.norm(np.ptp(rw[self.rt], axis=(0, 1)))) / diag
                if abs(k - 1) > 1e-4:
                    try:
                        match_triangles(sw * k, st, self.record[st], rw, self.rt, 1e-4 * diag * k)
                        e.args = (f"{e}. The rig is a uniformly scaled copy: re-run with --scale {k * opt.scale:.6g}",)
                    except CorrespondenceError:
                        pass
            raise
        self.tri_prim = self.s_prim[tri]
        self.stats["index_order_was_identical"] = bool(len(rp) == len(sp) and (self.corner == self.rt).all())

    def apply(self, out, graft):
        prim = out.json["meshes"][self.r_mesh]["primitives"][0]
        nv = len(self.M)
        flat_v, flat_s = self.rt.reshape(-1), self.corner.reshape(-1)
        rec = self.record[flat_s]
        # One output vertex per (rigged vertex, attribute record); the first record keeps the original vertex.
        code = flat_v * (self.record.max() + 1) + rec
        _, first, inv = np.unique(code, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
        v_of, s_of = flat_v[first], flat_s[first]
        new_id, origin, sample = np.empty(len(first), np.int64), list(range(nv)), np.full(nv, -1, np.int64)
        extra = []
        for k in order:
            v = v_of[k]
            if sample[v] < 0:
                sample[v], new_id[k] = s_of[k], v
            else:
                new_id[k] = nv + len(extra)
                origin.append(v)
                extra.append(s_of[k])
        origin = np.array(origin)
        sample = np.concatenate([sample, np.array(extra, np.int64)])
        tri = new_id[inv.reshape(-1)].reshape(-1, 3)
        known = sample >= 0  # unreferenced vertices have no sample and keep defaults

        shared = dict(prim["attributes"])
        targets = prim.get("targets")
        if extra:
            shared = {n: self._extend(out, a, origin, n == "POSITION") for n, a in shared.items()}
            if targets:
                targets = [{n: self._extend(out, a, origin, n == "POSITION") for n, a in t.items()} for t in targets]
        visual = {}
        M3 = self.M[origin][:, :3, :3]
        S3 = self.S[:3, :3]
        for n, table in self.attr.items():
            x = np.ones((len(origin), table.shape[1])) if n.startswith("COLOR_") else np.zeros((len(origin), table.shape[1]))
            x[known] = table[sample[known]]
            if n == "NORMAL":
                x = unit(np.einsum("nji,nj->ni", M3, x @ np.linalg.inv(S3)))  # n_local ~ M^T S^-T n
                missing = np.linalg.norm(x, axis=1) < .5
                x[missing] = out.floats(shared["NORMAL"])[missing]
            elif n == "TANGENT":
                w = x[:, 3:] * np.sign(np.linalg.det(S3)) * np.sign(np.linalg.det(M3))[:, None]
                t = unit(np.linalg.solve(M3, (x[:, :3] @ S3.T)[:, :, None])[:, :, 0])
                t[np.linalg.norm(t, axis=1) < .5] = (1, 0, 0)
                x = np.concatenate([t, np.where(w < 0, -1.0, 1.0)], 1)
            visual[n] = out.add_accessor(x)

        source_prims = self.src.json["meshes"][self.s_mesh]["primitives"]
        result = []
        for k, sp in enumerate(source_prims):
            sel = self.tri_prim == k
            if not sel.any():
                continue
            q = {"attributes": {**shared, **{n: visual[n] for n in self.s_attrs[k] if n in visual}}}
            q["indices"] = prim["indices"] if sel.all() and not extra else out.add_accessor(tri[sel].reshape(-1, 1).astype(np.uint32), target=34963)
            if targets:
                q["targets"] = targets
            if "material" in sp:
                q["material"] = graft.material(sp["material"])
            result.append(q)
        out.json["meshes"][self.r_mesh]["primitives"] = result
        self.stats.update(vertices=nv, vertices_added_by_splits=len(extra), primitives=len(result), restored_attributes=sorted(visual))
        return self.stats

    @staticmethod
    def _extend(out, a, origin, minmax):
        return out.add_accessor(out.accessor(a)[origin], minmax=minmax, normalized=out.json["accessors"][a].get("normalized", False))


def restore(source, rigged, options=Options()):
    """Return (repaired Glb, report). Raises CorrespondenceError instead of guessing."""
    opt, warnings = options, []
    if not (np.isfinite(opt.scale) and opt.scale > 0 and 0 < opt.tolerance <= 1e-2):
        raise GlbError("scale must be a positive number and tolerance must be in (0, 0.01]")
    for g in (source, rigged):
        check_readable(g)
    check_rig(rigged)
    out = rigged.clone()
    graft = Grafter(source, out)
    s_nodes = {i: (n, w) for i, n, w in mesh_nodes(source)}
    r_world = rigged.world_matrices()
    s_names = {real_name(n) for n, _ in s_nodes.values()}
    candidates = {i: x for i, x in s_nodes.items() if not is_hull(x[0])}
    matched, reports, untouched, skipped = {}, [], [], []

    for r, name, _ in mesh_nodes(rigged):
        if is_hull(name) or (name.startswith(GENERATED) and real_name(name) not in s_names):
            skipped.append(name)
            continue
        free = [i for i in candidates if i not in matched]
        same = [i for i in free if real_name(candidates[i][0]) == real_name(name)]
        failure, hits = None, []
        for group in (same, [i for i in free if i not in same]):
            for i in group:
                try:
                    hits.append((i, _Pair(source, i, candidates[i][1], rigged, r, r_world, opt)))
                except CorrespondenceError as e:
                    if i in same or failure is None and len(candidates) == 1:
                        failure = failure or e
            if hits:
                break
        if len(hits) > 1:
            raise CorrespondenceError("AMBIGUOUS", f"'{name}' matches several source nodes: " + ", ".join(candidates[i][0] for i, _ in hits))
        if not hits:
            if real_name(name) in opt.allow_unmatched:
                untouched.append(real_name(name))
                continue
            if failure:
                failure.args = (f"'{real_name(name)}': {failure}",)
                raise failure
            raise CorrespondenceError("NO_SOURCE", f"rigged mesh '{name}' matches no source node; if BoneDry generated it, "
                                      f"pass --allow-unmatched {name}")
        i, pair = hits[0]
        matched[i] = r
        if np.linalg.det(candidates[i][1][:3, :3]) < 0:
            warnings.append(f"'{name}': source node is mirrored (negative scale); BoneDry turns its faces inside out")
        reports.append({"mesh": real_name(name), "source_node": real_name(candidates[i][0]), **pair.apply(out, graft)})
        for k, uv in pair.attr.items():
            if k.startswith("TEXCOORD_") and np.ptp(uv, axis=0).max() < 1e-6:
                warnings.append(f"'{real_name(name)}': {k} is constant in the source itself, so textures cannot show detail")

    reattached = []
    for i, (name, world) in s_nodes.items():
        if i in matched or real_name(name) in opt.allow_unmatched:
            continue
        if is_hull(name):
            if not any(is_hull(n) for n in skipped):
                warnings.append(f"collision hull '{name}' was dropped by BoneDry (bind_skin ignores hulls)")
            continue
        lod = LOD.match(real_name(name))
        owners = [r for s, r in matched.items() if lod and (real_name(candidates[s][0]) == lod[1] or not lod[1] and len(matched) == 1)]
        if len(owners) == 1 and "skin" not in rigged.json["nodes"][owners[0]]:
            local = np.linalg.inv(r_world[owners[0]]) @ np.diag([opt.scale] * 3 + [1.0]) @ world
            node = {"name": real_name(name), "mesh": graft.mesh(source.json["nodes"][i]["mesh"], real_name(name))}
            if not np.allclose(local, np.eye(4), atol=1e-7):
                node["matrix"] = local.T.reshape(-1).tolist()
            out.json["nodes"].append(node)
            out.json["nodes"][owners[0]].setdefault("children", []).append(len(out.json["nodes"]) - 1)
            reattached.append(real_name(name))
            continue
        hint = " Run `prepare` on the source before BoneDry so that LODs are skinned too." if lod else ""
        raise CorrespondenceError("SOURCE_NODE_LOST", f"source mesh '{name}' is missing from the rigged file.{hint} "
                                  f"To accept the loss, pass --allow-unmatched {real_name(name)}")

    renamed = [n for n in out.json["nodes"] if "mesh" in n]  # never touch bones
    for x in renamed + out.json.get("meshes", []) + out.json.get("skins", []):
        if SUFFIX in x.get("name", ""):
            x["name"] = x["name"].replace(SUFFIX, "")
    for i in matched:
        for p in source.json["meshes"][source.json["nodes"][i]["mesh"]]["primitives"]:
            if p.get("targets"):
                warnings.append(f"'{candidates[i][0]}': source morph targets are not restored")
            if p.get("extensions"):
                warnings.append(f"'{candidates[i][0]}': primitive extensions not restored: {', '.join(p['extensions'])}")
    graft.finish()
    return out.prune(), {"meshes": reports, "lods_reattached": reattached, "left_untouched": untouched,
                         "generated_meshes_skipped": skipped, "warnings": sorted(set(warnings))}


def visual_node(g, what):
    v = [(i, n, w) for i, n, w in mesh_nodes(g) if not is_hull(n) and not LOD.match(real_name(n))]
    if len(v) != 1:
        raise GlbError(f"{what} must contain exactly one visual mesh to bundle LODs, found {len(v)}")
    return v[0]


def prepare(source, lods=None):
    """Copy of `source` whose LOD nodes survive BoneDry's skinning. lods: {level: Glb} to bundle."""
    check_readable(source)
    out = source.clone()
    for i, name, _ in mesh_nodes(source):
        if LOD.match(name):
            out.json["nodes"][i]["name"] = name + SUFFIX
    if lods:
        owner = visual_node(source, "the source")[1]
        for level, g in sorted(lods.items()):
            check_readable(g)
            name = f"{owner}_LOD{level}"
            if any(real_name(n.get("name", "")) == name for n in out.json["nodes"]):
                raise GlbError(f"the source already contains '{name}'; export it without lod()")
            i, _, world = visual_node(g, f"LOD {level}")
            graft = Grafter(g, out)
            node = {"name": name + SUFFIX, "mesh": graft.mesh(g.json["nodes"][i]["mesh"], name + SUFFIX)}
            if not np.allclose(world, np.eye(4), atol=1e-9):
                node["matrix"] = world.T.reshape(-1).tolist()
            graft.finish()
            out.json["nodes"].append(node)
            out.json["scenes"][out.json.get("scene", 0)]["nodes"].append(len(out.json["nodes"]) - 1)
    return out

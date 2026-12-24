"""Independent validation. Shares only the GLB reader with the repair code, not its matching.

Preservation compares rigged vs repaired data bit for bit. Restoration re-derives correspondence by
a plain sorted-window scan over triangle corners, so a bug in match.py cannot vouch for itself.
"""
import hashlib

import numpy as np

from .glb import GlbError
from .restore import LOD, is_hull, mesh_nodes, read_mesh, real_name, vertex_matrices

RIG_ATTRS = ("POSITION", "JOINTS_0", "WEIGHTS_0", "JOINTS_1", "WEIGHTS_1")


def _texture_hashes(g, prim):
    """slot name -> sha256 of the image it shows."""
    out = {}

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k.lower().endswith("texture") and isinstance(v, dict) and "index" in v:
                    t = g.json["textures"][v["index"]]
                    i = t.get("source", next((e["source"] for e in t.get("extensions", {}).values() if "source" in e), None))
                    im = g.json["images"][i]
                    raw = g.image_bytes(i) if "bufferView" in im else im.get("uri", "").encode()
                    out[f"{path}{k}"] = hashlib.sha256(raw).hexdigest()
                walk(v, f"{path}{k}.")
    if "material" in prim:
        walk(g.json["materials"][prim["material"]], "")
    return out


def _strip(x):
    """Material without indices, for comparing factors and flags."""
    return {k: _strip(v) for k, v in x.items() if k != "index"} if isinstance(x, dict) else x


def _world_corners(g, node, world, scale):
    P, T, prim, attrs = read_mesh(g, g.json["nodes"][node]["mesh"])
    M = vertex_matrices(g, node, world, len(P)) if len(attrs) == 1 or "skin" not in g.json["nodes"][node] else None
    if M is None:  # repaired multi-primitive meshes share one vertex buffer
        n = g.json["accessors"][attrs[0]["POSITION"]]["count"]
        M = np.tile(vertex_matrices(g, node, world, n), (len(attrs), 1, 1))
    W = (np.einsum("nij,nj->ni", M[:, :3, :3], P) + M[:, :3, 3]) * scale
    N = None
    if all("NORMAL" in a for a in attrs):
        n = np.concatenate([g.floats(a["NORMAL"]) for a in attrs])
        N = np.linalg.solve(M[:, :3, :3].transpose(0, 2, 1), n[:, :, None])[:, :, 0]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        N = N[T]
    uv = np.concatenate([g.floats(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else np.full((g.json["accessors"][a["POSITION"]]["count"], 2), np.nan) for a in attrs])
    return W[T], N, uv[T], prim


def _rig_rows(g, mesh):
    """Sorted, order-free multiset of triangles as raw rig bytes per corner."""
    rows = []
    for p in g.json["meshes"][mesh]["primitives"]:
        v = np.concatenate([g.accessor(p["attributes"][n]).view(np.uint8).reshape(g.json["accessors"][p["attributes"][n]]["count"], -1)
                            for n in RIG_ATTRS if n in p["attributes"]], 1)
        rows.append(v[g.accessor(p["indices"]).reshape(-1).astype(np.int64)])
    v = np.concatenate(rows)
    v = np.ascontiguousarray(v).view(f"V{v.shape[1]}").reshape(-1, 3)
    tris = []
    for t in v:
        c = [x.tobytes() for x in t]
        k = min(range(3), key=lambda i: c[i:] + c[:i])
        tris.append(b"".join(c[k:] + c[:k]))
    return sorted(tris)


def structure_problems(g):
    """glTF structural checks relevant to importers."""
    bad = []
    j = g.json
    for i, a in enumerate(j.get("accessors", [])):
        try:
            x = g.accessor(i)
        except (GlbError, KeyError, IndexError) as e:
            bad.append(f"accessor {i}: {e}")
            continue
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            bad.append(f"accessor {i} has non-finite values")
        if "min" in a and x.size and not (np.allclose(a["min"], x.min(0), atol=1e-6) and np.allclose(a["max"], x.max(0), atol=1e-6)):
            bad.append(f"accessor {i} min/max do not match its data")
    for m in j.get("meshes", []):
        for p in m["primitives"]:
            at = p["attributes"]
            n = {j["accessors"][a]["count"] for a in at.values()}
            if len(n) != 1:
                bad.append(f"{m.get('name')}: attribute counts differ {n}")
            if "indices" in p and g.accessor(p["indices"]).max(initial=0) >= min(n):
                bad.append(f"{m.get('name')}: index out of range")
            for name in ("NORMAL", "TANGENT"):
                if name in at and abs(np.linalg.norm(g.floats(at[name])[:, :3], axis=1) - 1).max() > 5e-3:
                    bad.append(f"{m.get('name')}: {name} not unit length")
            if "WEIGHTS_0" in at and abs(sum(g.floats(at[k]).sum(1) for k in at if k.startswith("WEIGHTS_")) - 1).max() > 1e-3:
                bad.append(f"{m.get('name')}: weights do not sum to 1")
            if "material" in p and p["material"] >= len(j.get("materials", [])):
                bad.append(f"{m.get('name')}: missing material")
    return bad


def verify(source, rigged, repaired, scale=1.0, tolerance=1e-5):
    checks = []

    def check(name, ok, **info):
        checks.append({"check": name, "ok": bool(ok), **info})

    check("valid GLB structure", not (p := structure_problems(repaired)), problems=p)

    # --- preservation of everything BoneDry produced --------------------------------------------
    a, b = rigged.json["nodes"], repaired.json["nodes"]

    def same_node(x, y):
        extra = [b[c]["name"] for c in y.get("children", [])[len(x.get("children", [])):]]
        return ({k: v for k, v in x.items() if k not in ("name", "children")} == {k: v for k, v in y.items() if k not in ("name", "children")}
                and real_name(x.get("name", "")) == y.get("name", "") and x.get("children", []) == y.get("children", [])[:len(x.get("children", []))]
                and all(LOD.match(n) for n in extra))
    check("node hierarchy unchanged", len(b) >= len(a) and all(map(same_node, a, b)), nodes=len(a))
    sa, sb = rigged.json.get("skins", []), repaired.json.get("skins", [])
    check("skins and inverse bind matrices unchanged", len(sa) == len(sb) and all(
        x["joints"] == y["joints"] and rigged.accessor(x["inverseBindMatrices"]).tobytes() == repaired.accessor(y["inverseBindMatrices"]).tobytes()
        for x, y in zip(sa, sb)), skins=len(sa))

    def anim(g):
        return [(x.get("name"), x["channels"], x.get("extras"), [(s.get("interpolation"), g.accessor(s["input"]).tobytes(), g.accessor(s["output"]).tobytes())
                                                                for s in x["samplers"]]) for x in g.json.get("animations", [])]
    check("animations unchanged", anim(rigged) == anim(repaired), clips=len(rigged.json.get("animations", [])),
          channels=sum(len(x["channels"]) for x in rigged.json.get("animations", [])))

    # --- restoration against the source ---------------------------------------------------------
    s_nodes = [(i, real_name(n)) for i, n, _ in mesh_nodes(source) if not is_hull(n)]
    s_world, g_world = source.world_matrices(), repaired.world_matrices()
    r_mesh = {i: rigged.json["nodes"][i]["mesh"] for i, _, _ in mesh_nodes(rigged)}
    for node, name, _ in mesh_nodes(repaired):
        same = [i for i, n in s_nodes if n == name]
        if len(same) != 1:
            continue
        mesh = repaired.json["nodes"][node]["mesh"]
        if node in r_mesh:
            check(f"{name}: geometry and skin weights unchanged", _rig_rows(rigged, r_mesh[node]) == _rig_rows(repaired, mesh))
        sP, sN, sUV, sPrim = _world_corners(source, same[0], s_world, scale)
        gP, gN, gUV, gPrim = _world_corners(repaired, node, g_world, 1.0)
        tol = 2 * tolerance * float(np.linalg.norm(np.ptp(sP, axis=(0, 1))))
        s_tex = [(_texture_hashes(source, p), _strip(source.json["materials"][p["material"]]) if "material" in p else None)
                 for p in source.json["meshes"][source.json["nodes"][same[0]]["mesh"]]["primitives"]]
        g_tex = [(_texture_hashes(repaired, p), _strip(repaired.json["materials"][p["material"]]) if "material" in p else None)
                 for p in repaired.json["meshes"][mesh]["primitives"]]
        rolled = []
        # Sort along a skewed unit direction so that candidates are a short slice, even for axis-aligned sheets.
        axis = np.array([.5377, .6121, .5799])
        axis /= np.linalg.norm(axis)
        where = gP[:, 0] @ axis
        for k in range(3):  # each possible starting corner
            order = np.argsort(sP[:, k] @ axis, kind="stable")
            P = np.roll(sP, -k, 1)[order]
            along = P[:, 0] @ axis
            rolled.append((P, np.roll(sUV, -k, 1)[order], None if sN is None else np.roll(sN, -k, 1)[order], sPrim[order],
                           np.searchsorted(along, where - tol, "left"), np.searchsorted(along, where + tol, "right")))
        uv_err, n_err, unmatched, tex_bad = 0.0, 0.0, 0, 0
        for t in range(len(gP)):
            best = None
            for P, UV, N, prim_of, lo, hi in rolled:
                if lo[t] == hi[t]:
                    continue
                gap = P[lo[t]:hi[t]] - gP[t]
                for s in lo[t] + np.flatnonzero(((gap * gap).sum(2) <= tol * tol).all(1)):
                    e = np.abs(UV[s] - gUV[t]).max()
                    e = 0.0 if np.isnan(UV[s]).all() and np.isnan(gUV[t]).all() else np.inf if np.isnan(e) else e
                    tex = s_tex[prim_of[s]] == g_tex[gPrim[t]]
                    d = 0.0 if N is None or gN is None else float(np.degrees(np.arccos(np.clip((N[s] * gN[t]).sum(1), -1, 1))).max())
                    if best is None or (not tex, e, d) < best:
                        best = (not tex, e, d)
            if best is None:
                unmatched += 1
            else:
                tex_bad += best[0]
                uv_err, n_err = max(uv_err, best[1]), max(n_err, best[2])
        check(f"{name}: every triangle found in source", unmatched == 0, triangles=len(gP), unmatched=unmatched)
        check(f"{name}: UVs match source", uv_err <= 2e-5, max_uv_error=float(uv_err) if np.isfinite(uv_err) else "missing")
        check(f"{name}: textures match source", tex_bad == 0, mismatching_triangles=tex_bad, texture_slots=sorted({k for h, _ in g_tex for k in h}))
        checks.append({"check": f"{name}: normals match source", "ok": bool(n_err <= .5), "advisory": True, "max_angle_deg": round(n_err, 3)})
    return {"ok": all(c["ok"] or c.get("advisory") for c in checks), "checks": checks}


def summary(g, source=None):
    """Compact before/after description of a GLB."""
    def describe(h):
        out = {}
        for i, name, _ in mesh_nodes(h):
            if is_hull(name):
                continue
            prims = h.json["meshes"][h.json["nodes"][i]["mesh"]]["primitives"]
            slots = sorted({k for p in prims for k in _texture_hashes(h, p)})
            out[real_name(name)] = {
                "triangles": sum(h.json["accessors"][p["indices"] if "indices" in p else p["attributes"]["POSITION"]]["count"] // 3 for p in prims),
                "vertices": max(h.json["accessors"][p["attributes"]["POSITION"]]["count"] for p in prims),
                "primitives": len(prims), "attributes": sorted({k for p in prims for k in p["attributes"]}), "textures": slots,
                "skinned": "skin" in h.json["nodes"][i]}
        return out
    d = describe(g)
    out = {"meshes": d, "images": len(g.json.get("images", [])), "nodes": len(g.json.get("nodes", [])),
           "skins": len(g.json.get("skins", [])), "animations": {a.get("name", ""): len(a["channels"]) for a in g.json.get("animations", [])}}
    if source is not None:
        s = describe(source)
        out["missing_meshes"] = sorted(set(s) - set(d))
        for n, m in d.items():
            if n in s:
                m["missing_vs_source"] = sorted((set(s[n]["attributes"]) - set(m["attributes"])) - {"JOINTS_0", "WEIGHTS_0"}) + sorted(set(s[n]["textures"]) - set(m["textures"]))
    return out

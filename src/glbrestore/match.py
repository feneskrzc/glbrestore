"""Triangle correspondence from geometry. Vertex indices are never trusted on their own.

Both meshes are placed in bind-pose world space, vertices are identified by position within a
tolerance, and triangles by their three positions *and* cyclic order (so back faces stay distinct).
Every rigged triangle must pair with exactly one source triangle and vice versa, or matching fails.
"""
import itertools

import numpy as np


class CorrespondenceError(Exception):
    """Safe vertex correspondence could not be established; nothing should be written."""

    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.details = code, details


def pairs_within(a, b, tol):
    """All (i, j, distance) with |a[i] - b[j]| <= tol, via a hashed grid."""
    cell = 2 * tol  # a query ball of radius tol then touches at most two cells per axis
    prime = np.array([73856093, 19349663, 83492791], np.int64)

    def key(p):
        return (np.floor(p / cell).astype(np.int64) * prime).sum(1)

    kb = key(b)
    order = np.argsort(kb, kind="stable")
    kb = kb[order]
    hits_a, hits_b = [], []
    for s in itertools.product((-tol, tol), repeat=3):
        ka = key(a + np.array(s))
        lo, hi = np.searchsorted(kb, ka, "left"), np.searchsorted(kb, ka, "right")
        n = hi - lo
        if n.sum() > 64 * (len(a) + len(b)) + 1_000_000:
            raise CorrespondenceError("TOO_DENSE", "too many distinct vertices lie within the position tolerance of each other")
        i = np.repeat(np.arange(len(a)), n)
        j = order[np.repeat(lo - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum())]
        near = ((a[i] - b[j]) ** 2).sum(1) <= tol * tol
        hits_a.append(i[near])
        hits_b.append(j[near])
    code = np.unique(np.concatenate(hits_a) * len(b) + np.concatenate(hits_b))
    i, j = code // len(b), code % len(b)
    return i, j, np.linalg.norm(a[i] - b[j], axis=1)


def position_ids(p, tol):
    """Cluster positions closer than tol. Returns unique positions and their cluster id, plus id per row."""
    u, inv = np.unique(p, axis=0, return_inverse=True)
    parent = np.arange(len(u))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    i, j, _ = pairs_within(u, u, tol)
    for x, y in zip(i[i < j], j[i < j]):
        parent[find(y)] = find(x)
    root = np.array([find(x) for x in range(len(u))])
    return u, root, root[inv.reshape(-1)]


def canonical(tri_ids, base):
    """Rotation-invariant (but winding-sensitive) triangle code, and the rotation that produces it."""
    codes = np.stack([(tri_ids[:, k] * base + tri_ids[:, (k + 1) % 3]) * base + tri_ids[:, (k + 2) % 3] for k in range(3)], 1)
    rot = codes.argmin(1)
    return codes[np.arange(len(codes)), rot], rot


def match_triangles(sp, st, signature, rp, rt, tol):
    """Pair rigged triangles (rp, rt) with source triangles (sp, st).

    signature: (triangles, k) ints per source *triangle corner layout*, equal iff two source
    triangles carry identical attributes; used to tell harmless duplicates from ambiguous ones.
    Returns (source triangle per rigged triangle, source vertex per rigged corner, stats).
    """
    if len(st) != len(rt):
        raise CorrespondenceError("TRIANGLE_COUNT", f"source has {len(st)} triangles, rigged mesh has {len(rt)}; "
                                  "the mesh was decimated, remeshed or merged and cannot be mapped 1:1")
    uniq, root, sid = position_ids(sp, tol)
    if len(uniq) > 2_000_000:
        raise CorrespondenceError("TOO_LARGE", "more than 2,000,000 distinct positions in one mesh")
    used = np.unique(rt)
    i, j, d = pairs_within(rp[used], uniq, tol)
    order = np.lexsort((d, i))
    i, j = i[order], j[order]
    first = np.unique(i, return_index=True)[1]
    rid = np.full(len(rp), -1, np.int64)
    rid[used[i[first]]] = root[j[first]]
    lost = int((rid[used] < 0).sum())
    if lost:
        raise CorrespondenceError("POSITION_MISMATCH", f"{lost} of {len(used)} rigged vertices have no source vertex within "
                                  f"{tol:.3g} m in bind pose", unmatched_vertices=lost)

    s_code, s_rot = canonical(sid[st], len(uniq))
    r_code, r_rot = canonical(rid[rt], len(uniq))
    _, group = np.unique(np.concatenate([s_code, r_code]), return_inverse=True)
    sg, rg = group[:len(st)], group[len(st):]
    n = group.max() + 1
    cs, cr = np.bincount(sg, minlength=n), np.bincount(rg, minlength=n)
    if (cs != cr).any():
        bad = int(np.maximum(cr - cs, 0).sum())
        raise CorrespondenceError("TOPOLOGY_MISMATCH", f"all vertices match but {bad} of {len(rt)} rigged triangles have no "
                                  "source triangle with the same corners and winding", unmatched_triangles=bad)

    so, ro = np.argsort(sg, kind="stable"), np.argsort(rg, kind="stable")  # within a group: ascending index
    src = np.empty(len(rt), np.int64)
    src[ro] = so
    # Groups with several members are fine if all members carry the same attributes.
    canon_sig = signature[np.arange(len(st))[:, None], (s_rot[:, None] + np.arange(3)) % 3]
    head = so[np.concatenate([[0], np.cumsum(cs)[:-1]])]  # first source triangle of each group
    differs = (canon_sig != canon_sig[head[sg]]).any(1)
    ambiguous = np.zeros(n, bool)
    ambiguous[sg[differs]] = True
    ids = sid[st]
    degenerate = (ids[:, 0] == ids[:, 1]) | (ids[:, 1] == ids[:, 2]) | (ids[:, 2] == ids[:, 0])
    ambiguous[sg[degenerate]] = False  # zero area: never visible, any member will do
    amb = ambiguous[rg]
    if amb.any():
        # Order may break ties only if every unambiguous triangle proves that order was preserved.
        single = cr[rg] == 1
        t = np.arange(len(rt))
        certified = (single.sum() * 2 >= len(rt) and (src[single] == t[single]).all()
                     and (s_rot[single] == r_rot[single]).all() and (sg[amb] == rg[amb]).all())
        if not certified:
            raise CorrespondenceError("AMBIGUOUS", f"{int(amb.sum())} rigged triangles coincide with several source triangles "
                                      "that carry different UVs or materials, and triangle order does not settle which is which",
                                      ambiguous_triangles=int(amb.sum()))
        src[amb] = t[amb]

    corner = np.empty_like(rt, dtype=np.int64)
    rows = np.arange(len(rt))
    for k in range(3):
        corner[rows, (r_rot + k) % 3] = st[src, (s_rot[src] + k) % 3]
    residual = float(np.linalg.norm(sp[corner] - rp[rt], axis=2).max()) if len(rt) else 0.0
    if residual > 2 * tol:  # only possible when clusters chain together
        raise CorrespondenceError("POSITION_MISMATCH", f"matched corners are up to {residual:.3g} m apart")
    return src, corner, {"triangles": len(rt), "max_position_residual": residual, "tolerance": tol,
                         "triangles_resolved_by_certified_order": int(amb.sum()), "degenerate_triangles": int(degenerate.sum())}

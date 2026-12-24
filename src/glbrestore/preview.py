"""Small software renderer: skinned pose, base-colour texture, smooth shading. For human inspection."""
import io

import numpy as np

from .glb import Glb
from .restore import mesh_nodes, real_name


def pose(g, time):
    """Copy of g with the first clip's node transforms sampled (linearly) at `time` seconds."""
    g = g.clone()
    for a in g.json.get("animations", [])[:1]:
        for c in a["channels"]:
            path = c["target"]["path"]
            if path == "weights":
                continue
            s = a["samplers"][c["sampler"]]
            t, v = g.floats(s["input"])[:, 0], g.floats(s["output"])
            i = int(np.clip(np.searchsorted(t, time) - 1, 0, max(len(t) - 2, 0)))
            k = min(i + 1, len(t) - 1)
            f = np.clip((time - t[i]) / max(t[k] - t[i], 1e-9), 0, 1)
            x = v[i] * (1 - f) + v[k] * (f if path != "rotation" or v[i] @ v[k] >= 0 else -f)
            g.json["nodes"][c["target"]["node"]][path] = (x / np.linalg.norm(x) if path == "rotation" else x).tolist()
    return g


def triangles(g, node):
    """Posed world corners, normals, UVs and texture per primitive."""
    from .restore import vertex_matrices
    world, n = g.world_matrices(), g.json["nodes"][node]
    for p in g.json["meshes"][n["mesh"]]["primitives"]:
        at = p["attributes"]
        P, N = g.floats(at["POSITION"]), g.floats(at["NORMAL"])
        M = vertex_matrices(g, node, world, len(P))
        idx = g.accessor(p["indices"]).reshape(-1, 3).astype(int)
        W = np.einsum("nij,nj->ni", M[:, :3, :3], P) + M[:, :3, 3]
        N = np.einsum("nij,nj->ni", M[:, :3, :3], N)
        mat = g.json["materials"][p["material"]] if "material" in p else {}
        pbr = mat.get("pbrMetallicRoughness", {})
        tex = None
        if "baseColorTexture" in pbr and "TEXCOORD_0" in at:
            from PIL import Image
            im = Image.open(io.BytesIO(g.image_bytes(g.json["textures"][pbr["baseColorTexture"]["index"]]["source"])))
            tex = np.asarray(im.convert("RGB"), float) / 255
        uv = g.floats(at["TEXCOORD_0"])[idx] if "TEXCOORD_0" in at else np.zeros((*idx.shape, 2))
        yield W[idx], N[idx], uv, tex, np.array(pbr.get("baseColorFactor", (1, 1, 1, 1)))[:3]


def render(g, node, size, yaw, time=None):
    if time is not None:
        g = pose(g, time)
    a = np.radians(yaw)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])  # glTF is Y-up, camera looks down -Z
    parts = [(P @ R.T, N @ R.T, uv, tex, col) for P, N, uv, tex, col in triangles(g, node)]
    pts = np.concatenate([p[0].reshape(-1, 3) for p in parts])
    lo, hi = pts.min(0), pts.max(0)
    k = size * .92 / max(hi[0] - lo[0], hi[1] - lo[1])
    mid = (lo + hi) / 2
    img, depth = np.full((size, size, 3), .13), np.full((size, size), -np.inf)
    light = np.array([.45, .6, .66])
    for P, N, UV, tex, col in parts:
        X = np.stack([(P[..., 0] - mid[0]) * k + size / 2, size / 2 - (P[..., 1] - mid[1]) * k, P[..., 2]], -1)
        for t in range(len(X)):
            (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = X[t]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if area >= -1e-9:  # back face (screen y points down)
                continue
            x_lo, r = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 2, size)
            u, d = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 2, size)
            yy, xx = np.mgrid[u:d, x_lo:r] + .5
            b1 = ((xx - x0) * (y2 - y0) - (x2 - x0) * (yy - y0)) / area
            b2 = ((x1 - x0) * (yy - y0) - (xx - x0) * (y1 - y0)) / area
            b0 = 1 - b1 - b2
            z = b0 * z0 + b1 * z1 + b2 * z2
            hit = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6) & (z > depth[u:d, x_lo:r])
            if not hit.any():
                continue
            B = np.stack([b0[hit], b1[hit], b2[hit]], 1)
            n = B @ N[t]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            c = np.tile(col, (len(B), 1))
            if tex is not None:
                uv = B @ UV[t]
                h, w = tex.shape[:2]
                c = c * tex[(uv[:, 1] % 1 * h).astype(int) % h, (uv[:, 0] % 1 * w).astype(int) % w]
            img[u:d, x_lo:r][hit] = c * (.3 + .8 * np.clip(n @ light, 0, 1))[:, None]
            depth[u:d, x_lo:r][hit] = z[hit]
    return np.clip(img, 0, 1)


def parse_panel(spec):
    """FILE[:NODE[:TIME]]; tolerates a Windows drive letter."""
    head, rest = (spec[:2], spec[2:]) if spec[1:2] == ":" else ("", spec)
    f, *more = rest.split(":")
    return head + f, more[0] if more and more[0] else None, float(more[1]) if len(more) > 1 else None


def render_panels(output, specs, size, yaw):
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (size * len(specs), size + 22), (20, 20, 22))
    draw = ImageDraw.Draw(sheet)
    for i, spec in enumerate(specs):
        path, name, time = parse_panel(spec)
        g = Glb.load(path)
        nodes = [(k, real_name(n)) for k, n, _ in mesh_nodes(g)]
        node = next((k for k, n in nodes if n == name), None) if name else nodes[0][0]
        if node is None:
            raise ValueError(f"{path} has no mesh node '{name}'")
        sheet.paste(Image.fromarray((render(g, node, size, yaw, time) * 255).astype(np.uint8)), (size * i, 22))
        draw.text((size * i + 6, 5), f"{path.replace(chr(92), '/').rsplit('/', 1)[-1]} {name or ''} " + ("" if time is None else f"t={time:g}s"), fill=(230, 230, 230))
    sheet.save(output)

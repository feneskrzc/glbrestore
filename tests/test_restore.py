import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from builder import PNG_A, PNG_B, Builder, cube_sphere, flat, rigged_glb, source_glb

from glbrestore import CorrespondenceError, Glb, GlbError, Options, prepare, restore
from glbrestore.restore import SUFFIX

RNG = np.random.default_rng(7)


def run(src, rig, **o):
    s, r = Glb.from_bytes(src), Glb.from_bytes(rig)
    out, rep = restore(s, r, Options(**o))
    return Glb.from_bytes(out.to_bytes()), rep


def corners(g, name, attr):
    """(triangle corner positions, attribute, material name) for a node, primitive by primitive."""
    n = next(n for n in g.json["nodes"] if n.get("name") == name and "mesh" in n)
    P, A, M = [], [], []
    for p in g.json["meshes"][n["mesh"]]["primitives"]:
        i = g.accessor(p["indices"]).reshape(-1)
        P.append(g.accessor(p["attributes"]["POSITION"])[i])
        A.append(g.accessor(p["attributes"][attr])[i])
        M += [g.json["materials"][p["material"]]["name"]] * len(i)
    return np.concatenate(P), np.concatenate(A), M


def table(P, A, M=None):
    """Order-free triangle -> attribute table keyed by exact positions, rotation-normalised."""
    out = {}
    for t in range(0, len(P), 3):
        cs = [(tuple(P[t + k].tolist()), tuple(np.round(A[t + k], 5).tolist())) for k in range(3)]
        k = min(range(3), key=lambda i: cs[i][0])
        cs = cs[k:] + cs[:k]
        out[tuple(c[0] for c in cs)] = (tuple(c[1] for c in cs), M[t] if M else None)
    return out


class Correspondence(unittest.TestCase):
    def setUp(self):
        self.m = cube_sphere()
        self.src = source_glb(self.m)
        self.want = table(self.m["P"][self.m["T"]].reshape(-1, 3), self.m["UV"][self.m["T"]].reshape(-1, 2))

    def check_uv(self, g):
        P, A, _ = corners(g, "body", "TEXCOORD_0")
        self.assertEqual(table(P, A), self.want)

    def test_identical_order(self):
        g, rep = run(self.src, rigged_glb(self.m["P"], self.m["T"]))
        self.check_uv(g)
        self.assertEqual(rep["meshes"][0]["vertices_added_by_splits"], 0)
        self.assertTrue(rep["meshes"][0]["index_order_was_identical"])

    def test_shuffled_vertices_and_triangles(self):
        pv, pt = RNG.permutation(len(self.m["P"])), RNG.permutation(len(self.m["T"]))
        T = np.argsort(pv)[self.m["T"]][pt]
        T = np.stack([np.roll(t, i % 3) for i, t in enumerate(T)])  # also rotate each triangle's start corner
        g, rep = run(self.src, rigged_glb(self.m["P"][pv], T))
        self.check_uv(g)
        self.assertFalse(rep["meshes"][0]["index_order_was_identical"])

    def test_vertices_welded_across_uv_seams_are_split_again(self):
        u, inv = np.unique(self.m["P"], axis=0, return_inverse=True)
        T = inv.reshape(-1)[self.m["T"]]
        rig = rigged_glb(u, T)
        g, rep = run(self.src, rig)
        self.check_uv(g)
        added = rep["meshes"][0]["vertices_added_by_splits"]
        self.assertGreater(added, 0)
        # Each split copy keeps the skin weights belonging to its position.
        P, W, _ = corners(g, "body", "WEIGHTS_0")
        np.testing.assert_allclose(W[:, 1], np.clip(P[:, 1] * .5 + .5, 0, 1), atol=1e-6)

    def test_small_float_noise_is_tolerated(self):
        P = self.m["P"] + RNG.uniform(-1e-6, 1e-6, self.m["P"].shape).astype(np.float32)
        g, rep = run(self.src, rigged_glb(P, self.m["T"]))
        _, A, _ = corners(g, "body", "TEXCOORD_0")
        np.testing.assert_allclose(A, self.m["UV"][self.m["T"]].reshape(-1, 2), atol=1e-6)
        self.assertLess(rep["meshes"][0]["max_position_residual"], 1e-5)

    def refuse(self, code, src, rig, **o):
        with self.assertRaises(CorrespondenceError) as e:
            run(src, rig, **o)
        self.assertEqual(e.exception.code, code)
        return e.exception

    def test_refuses_displaced_vertex(self):
        P = self.m["P"].copy()
        P[3] += .01
        self.refuse("POSITION_MISMATCH", self.src, rigged_glb(P, self.m["T"]))

    def test_refuses_decimated_mesh(self):
        self.refuse("TRIANGLE_COUNT", self.src, rigged_glb(self.m["P"], self.m["T"][:-4]))

    def test_refuses_flipped_winding(self):
        self.refuse("TOPOLOGY_MISMATCH", self.src, rigged_glb(self.m["P"], self.m["T"][:, ::-1]))

    def test_refuses_retriangulated_quads(self):
        T = self.m["T"].copy()
        (a, b, c), (_, _, d) = T[0], T[1]
        T[0], T[1] = (a, b, d), (b, c, d)
        self.refuse("TOPOLOGY_MISMATCH", self.src, rigged_glb(self.m["P"], T))

    def test_scaled_rig_refused_with_hint_then_accepted_when_declared(self):
        rig = rigged_glb(self.m["P"] * np.float32(.65), self.m["T"])
        e = self.refuse("POSITION_MISMATCH", self.src, rig)
        self.assertIn("--scale 0.65", str(e))
        g, _ = run(self.src, rig, scale=.65)
        _, A, _ = corners(g, "body", "TEXCOORD_0")
        np.testing.assert_allclose(A, self.m["UV"][self.m["T"]].reshape(-1, 2), atol=1e-6)

    def coincident(self):
        """Two shells at the same place with the same winding but different UVs."""
        m, n = self.m, len(self.m["P"])
        return dict(P=np.tile(m["P"], (2, 1)), N=np.tile(m["N"], (2, 1)), UV=np.concatenate([m["UV"], m["UV"][::-1]]),
                    T=np.concatenate([m["T"], m["T"] + n]))

    def test_refuses_fully_coincident_shells_with_different_uvs(self):
        d = self.coincident()
        self.refuse("AMBIGUOUS", source_glb(d), rigged_glb(d["P"], d["T"]))

    def test_coincident_decal_resolved_only_by_certified_order(self):
        m, n = self.m, len(self.m["P"])
        d = dict(P=np.tile(m["P"], (2, 1)), N=np.tile(m["N"], (2, 1)), UV=np.concatenate([m["UV"], 1 - m["UV"]]),
                 T=np.concatenate([m["T"], m["T"][:5] + n]))
        src = source_glb(d)
        g, rep = run(src, rigged_glb(d["P"], d["T"]))
        self.assertEqual(rep["meshes"][0]["triangles_resolved_by_certified_order"], 10)
        _, A, _ = corners(g, "body", "TEXCOORD_0")
        np.testing.assert_allclose(A, d["UV"][d["T"]].reshape(-1, 2), atol=1e-6)
        self.refuse("AMBIGUOUS", src, rigged_glb(d["P"], d["T"][RNG.permutation(len(d["T"]))]))

    def test_coincident_shells_with_equal_attributes_are_harmless(self):
        d = self.coincident()
        d["UV"] = np.tile(self.m["UV"], (2, 1))
        run(source_glb(d), rigged_glb(d["P"], d["T"][RNG.permutation(len(d["T"]))]))

    def test_degenerate_triangles_do_not_block(self):
        d = dict(self.m, T=np.concatenate([self.m["T"], [[0, 0, 1], [2, 2, 2]]]).astype(np.uint32))
        g, rep = run(source_glb(d), rigged_glb(d["P"], d["T"]))
        self.assertEqual(rep["meshes"][0]["triangles"], len(d["T"]))

    def test_coincident_degenerate_triangles_with_different_uvs_do_not_block(self):
        m, n = self.m, len(self.m["P"])
        d = dict(P=np.tile(m["P"], (2, 1)), N=np.tile(m["N"], (2, 1)), UV=np.concatenate([m["UV"], 1 - m["UV"]]),
                 T=np.concatenate([m["T"], [[0, 0, 1], [n, n, n + 1]]]).astype(np.uint32))
        run(source_glb(d), rigged_glb(d["P"], d["T"][::-1]))

    def test_refuses_when_two_source_nodes_fit_and_no_name_decides(self):
        def extra(b):
            b.node("twin", [b.prim(self.m["T"], 0, POSITION=self.m["P"], NORMAL=self.m["N"], TEXCOORD_0=1 - self.m["UV"])])
        self.refuse("AMBIGUOUS", source_glb(self.m, extra=extra), rigged_glb(self.m["P"], self.m["T"], name="renamed"))

    def test_geometry_match_overrides_changed_node_name(self):
        g, rep = run(self.src, rigged_glb(self.m["P"], self.m["T"], name="renamed"))
        self.assertEqual(rep["meshes"][0]["source_node"], "body")

    def test_unmatched_generated_part_refused_unless_allowed(self):
        def more(b):
            m = cube_sphere(1, .2, (9, 0, 0))
            b.node("helmet", [b.prim(m["T"], 0, POSITION=m["P"], NORMAL=m["N"])])
        rig = rigged_glb(self.m["P"], self.m["T"], more=more)
        self.refuse("NO_SOURCE", self.src, rig)
        g, rep = run(self.src, rig, allow_unmatched=("helmet",))
        self.check_uv(g)
        self.assertEqual(rep["left_untouched"], ["helmet"])

    def test_source_node_missing_from_rig_refused(self):
        def extra(b):
            m = cube_sphere(1, .2, (9, 0, 0))
            b.node("visor", [b.prim(m["T"], 0, POSITION=m["P"], NORMAL=m["N"], TEXCOORD_0=m["UV"])])
        src = source_glb(self.m, extra=extra)
        self.refuse("SOURCE_NODE_LOST", src, rigged_glb(self.m["P"], self.m["T"]))
        run(src, rigged_glb(self.m["P"], self.m["T"]), allow_unmatched=("visor",))


class Attributes(unittest.TestCase):
    def setUp(self):
        self.m = cube_sphere()
        self.rig = rigged_glb(self.m["P"], self.m["T"])

    def test_images_samplers_and_material_copied_exactly(self):
        g, _ = run(source_glb(self.m), self.rig)
        n = next(n for n in g.json["nodes"] if n.get("name") == "body")
        mat = g.json["materials"][g.json["meshes"][n["mesh"]]["primitives"][0]["material"]]
        self.assertTrue(mat["doubleSided"])
        self.assertNotIn("baseColorFactor", mat["pbrMetallicRoughness"])
        tex = g.json["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        self.assertEqual(g.image_bytes(tex["source"]), PNG_A)
        self.assertEqual(g.json["samplers"][tex["sampler"]], {"wrapS": 33071, "wrapT": 10497})
        self.assertEqual(len(g.json["images"]), 1)  # the unused second image is not carried along
        self.assertEqual([m["name"] for m in g.json["materials"]], ["suit"])  # BoneDry's placeholder is gone

    def test_merged_primitives_get_their_own_materials_back(self):
        P, T = flat(self.m, 2)
        pt = RNG.permutation(len(T))
        g, _ = run(source_glb(self.m, materials=2), rigged_glb(P, T[pt]))
        Pc, A, M = corners(g, "body", "TEXCOORD_0")
        half = len(np.array_split(self.m["T"], 2)[0])
        want = table(self.m["P"][self.m["T"]].reshape(-1, 3), self.m["UV"][self.m["T"]].reshape(-1, 2),
                     sum([["suit" if t < half else "skin"] * 3 for t in range(len(self.m["T"]))], []))
        self.assertEqual(table(Pc, A, M), want)
        self.assertEqual({g.image_bytes(i) for i in range(len(g.json["images"]))}, {PNG_A, PNG_B})

    def test_extension_textures_and_transforms_are_remapped(self):
        def extra(b):
            b.j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 1, "extensions": {"KHR_texture_transform": {"scale": [2, 2]}}}
            b.j["materials"][0]["extensions"] = {"KHR_materials_clearcoat": {"clearcoatNormalTexture": {"index": 1}}}
            b.j["extensionsUsed"] = ["KHR_texture_transform", "KHR_materials_clearcoat", "KHR_lights_punctual"]
        g, _ = run(source_glb(self.m, extra=extra), self.rig)
        mat = g.json["materials"][0]
        t = mat["pbrMetallicRoughness"]["baseColorTexture"]
        self.assertEqual(t["extensions"]["KHR_texture_transform"]["scale"], [2, 2])
        self.assertEqual(g.image_bytes(g.json["textures"][t["index"]]["source"]), PNG_B)
        self.assertEqual(mat["extensions"]["KHR_materials_clearcoat"]["clearcoatNormalTexture"]["index"], t["index"])
        self.assertEqual(sorted(g.json["extensionsUsed"]), ["KHR_materials_clearcoat", "KHR_texture_transform"])

    def test_normals_restored_by_default_and_kept_on_request(self):
        g, _ = run(source_glb(self.m), self.rig)
        P, N, _ = corners(g, "body", "NORMAL")
        np.testing.assert_allclose(N, P / np.linalg.norm(P, axis=1, keepdims=True), atol=1e-5)
        g, _ = run(source_glb(self.m), self.rig, normals="keep")
        _, N, _ = corners(g, "body", "NORMAL")
        np.testing.assert_array_equal(N, np.tile([0, 0, 1], (len(N), 1)))

    def test_normals_follow_node_rotation_and_nonuniform_scale(self):
        s = np.array([1, 2, .5])
        q = [0, 0, .7071068, .7071068]  # 90 deg about Z
        src = source_glb(self.m, node_kw=dict(scale=s.tolist(), rotation=q, translation=[1, 2, 3]))
        # BoneDry bakes scale into vertices and keeps rotation/translation on the link node.
        rig = rigged_glb(self.m["P"] * s, self.m["T"], skinned=False, link_kw=dict(rotation=q, translation=[1, 2, 3]))
        g, _ = run(src, rig)
        P, N, _ = corners(g, "body", "NORMAL")
        want = P / s ** 2  # gradient of the ellipsoid in link-local space
        np.testing.assert_allclose(N, want / np.linalg.norm(want, axis=1, keepdims=True), atol=1e-4)

    def test_quantized_uv_second_uv_tangent_and_color(self):
        m, b = self.m, Builder()
        n = len(m["P"])
        q = np.round(m["UV"] * 65535).astype(np.uint16)
        tan = np.tile(np.array([1, 0, 0, -1], np.float32), (n, 1))
        col = RNG.integers(0, 255, (n, 4)).astype(np.uint8)
        b.j["materials"] = [{"name": "suit"}]
        b.node("body", [b.prim(m["T"], 0, POSITION=m["P"], NORMAL=m["N"], TEXCOORD_0=b.acc(q, True), TEXCOORD_1=m["UV"][::-1].copy(),
                               TANGENT=tan, COLOR_0=b.acc(col, True))])
        g, _ = run(b.bytes(), self.rig)
        i = m["T"].reshape(-1)
        np.testing.assert_allclose(corners(g, "body", "TEXCOORD_0")[1], m["UV"][i], atol=1e-5)
        np.testing.assert_allclose(corners(g, "body", "TEXCOORD_1")[1], m["UV"][::-1][i], atol=1e-6)
        np.testing.assert_allclose(corners(g, "body", "TANGENT")[1], tan[i], atol=1e-6)
        np.testing.assert_allclose(corners(g, "body", "COLOR_0")[1], col[i] / 255, atol=1e-6)

    def test_rig_data_is_bit_identical(self):
        r = Glb.from_bytes(self.rig)
        g, _ = run(source_glb(self.m), self.rig)
        self.assertEqual(g.json["nodes"], r.json["nodes"])
        a, b = r.json["meshes"][0]["primitives"][0], g.json["meshes"][0]["primitives"][0]
        for k in ("POSITION", "JOINTS_0", "WEIGHTS_0"):
            self.assertEqual(g.accessor(b["attributes"][k]).tobytes(), r.accessor(a["attributes"][k]).tobytes(), k)
        self.assertEqual(g.accessor(b["indices"]).tobytes(), r.accessor(a["indices"]).tobytes())
        self.assertEqual(g.accessor(g.json["skins"][0]["inverseBindMatrices"]).tobytes(), r.accessor(r.json["skins"][0]["inverseBindMatrices"]).tobytes())
        x, y = r.json["animations"][0], g.json["animations"][0]
        self.assertEqual((x["channels"], x["extras"]), (y["channels"], y["extras"]))
        for k in ("input", "output"):
            self.assertEqual(g.accessor(y["samplers"][0][k]).tobytes(), r.accessor(x["samplers"][0][k]).tobytes())

    def test_morph_targets_follow_split_vertices(self):
        u, inv = np.unique(self.m["P"], axis=0, return_inverse=True)
        d = (u * .1).astype(np.float32)
        g, _ = run(source_glb(self.m), rigged_glb(u, inv.reshape(-1)[self.m["T"]], targets=[d]))
        p = g.json["meshes"][0]["primitives"][0]
        np.testing.assert_allclose(g.accessor(p["targets"][0]["POSITION"]), g.accessor(p["attributes"]["POSITION"]) * .1, atol=1e-6)

    def test_inputs_are_not_mutated(self):
        s, r = Glb.from_bytes(source_glb(self.m)), Glb.from_bytes(self.rig)
        before = copy.deepcopy((s.json, r.json, bytes(s.bin), bytes(r.bin)))
        restore(s, r, Options())
        self.assertEqual(before, (s.json, r.json, bytes(s.bin), bytes(r.bin)))


class Lods(unittest.TestCase):
    def setUp(self):
        self.m, self.lo = cube_sphere(4), cube_sphere(2)

        def extra(b):
            b.node("body_LOD1", [b.prim(self.lo["T"], 0, POSITION=self.lo["P"], NORMAL=self.lo["N"], TEXCOORD_0=self.lo["UV"])])
        self.src = source_glb(self.m, extra=extra)

    def test_rigid_lod_reattached_under_owner(self):
        g, rep = run(self.src, rigged_glb(self.m["P"], self.m["T"], skinned=False))
        owner = next(n for n in g.json["nodes"] if n["name"] == "body")
        kid = g.json["nodes"][owner["children"][0]]
        self.assertEqual(kid["name"], "body_LOD1")
        P, A, _ = corners(g, "body_LOD1", "TEXCOORD_0")
        np.testing.assert_array_equal(A, self.lo["UV"][self.lo["T"]].reshape(-1, 2))
        self.assertEqual(rep["lods_reattached"], ["body_LOD1"])

    def test_rigid_lod_keeps_its_world_position_under_a_moved_owner(self):
        def extra(b):
            b.node("body_LOD1", [b.prim(self.lo["T"], 0, POSITION=self.lo["P"], NORMAL=self.lo["N"], TEXCOORD_0=self.lo["UV"])], translation=[1, 2, 3])
        tf = dict(translation=[1, 2, 3], rotation=[0, .6, 0, .8])
        g, _ = run(source_glb(self.m, node_kw=tf, extra=extra), rigged_glb(self.m["P"], self.m["T"], skinned=False, link_kw=tf))
        i = next(i for i, n in enumerate(g.json["nodes"]) if n["name"] == "body_LOD1")
        want = np.eye(4)
        want[:3, 3] = 1, 2, 3
        np.testing.assert_allclose(g.world_matrices()[i], want, atol=1e-6)

    def test_skinned_lod_without_prepare_refused_with_instructions(self):
        with self.assertRaises(CorrespondenceError) as e:
            run(self.src, rigged_glb(self.m["P"], self.m["T"]))
        self.assertEqual(e.exception.code, "SOURCE_NODE_LOST")
        self.assertIn("prepare", str(e.exception))

    def test_prepare_renames_lods_and_restore_renames_back(self):
        p = Glb.from_bytes(prepare(Glb.from_bytes(self.src)).to_bytes())
        self.assertEqual([n["name"] for n in p.json["nodes"]], ["body", "body_LOD1" + SUFFIX])

        def more(b):
            w = np.tile(np.array([1, 0, 0, 0], np.float32), (len(self.lo["P"]), 1))
            b.node("body_LOD1" + SUFFIX, [b.prim(self.lo["T"], 0, POSITION=self.lo["P"], NORMAL=self.lo["N"], WEIGHTS_0=w,
                                             JOINTS_0=np.zeros((len(w), 4), np.uint16))], skin=0)
        for src in (self.src, p.to_bytes()):
            g, rep = run(src, rigged_glb(self.m["P"], self.m["T"], more=more))
            self.assertIn("body_LOD1", [n.get("name") for n in g.json["nodes"]])
            np.testing.assert_allclose(corners(g, "body_LOD1", "TEXCOORD_0")[1], self.lo["UV"][self.lo["T"]].reshape(-1, 2), atol=1e-6)

    def test_prepare_bundles_independently_textured_lod_files(self):
        lod = source_glb(self.lo)
        p = Glb.from_bytes(prepare(Glb.from_bytes(source_glb(self.m)), {1: Glb.from_bytes(lod)}).to_bytes())
        self.assertEqual([n["name"] for n in p.json["nodes"]], ["body", "body_LOD1" + SUFFIX])
        np.testing.assert_array_equal(corners(p, "body_LOD1" + SUFFIX, "TEXCOORD_0")[1], self.lo["UV"][self.lo["T"]].reshape(-1, 2))
        self.assertEqual(p.image_bytes(p.json["textures"][p.json["materials"][-1]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]), PNG_A)

    def test_constant_uvs_in_source_are_reported(self):
        _, rep = run(source_glb(self.m, uv=np.zeros_like(self.m["UV"])), rigged_glb(self.m["P"], self.m["T"]))
        self.assertTrue(any("constant" in w for w in rep["warnings"]))


class BadInput(unittest.TestCase):
    def setUp(self):
        self.m = cube_sphere(1)
        self.rig = rigged_glb(self.m["P"], self.m["T"])

    def bad(self, mutate, msg):
        with self.assertRaises(GlbError) as e:
            run(source_glb(self.m, extra=mutate), self.rig)
        self.assertIn(msg, str(e.exception))

    def test_draco(self):
        self.bad(lambda b: b.j.update(extensionsRequired=["KHR_draco_mesh_compression"]), "KHR_draco_mesh_compression")

    def test_triangle_strip(self):
        self.bad(lambda b: b.j["meshes"][0]["primitives"][0].update(mode=5), "mode 5")

    def test_sparse(self):
        self.bad(lambda b: b.j["accessors"][0].update(sparse={"count": 1}), "sparse")

    def test_index_out_of_range(self):
        def f(b):
            b.j["meshes"][0]["primitives"][0]["indices"] = b.acc(np.array([0, 1, 9999], np.uint32))
        self.bad(f, "out of range")

    def test_truncated_and_non_glb(self):
        for raw in (b"", b"nope" * 20, source_glb(self.m)[:-40]):
            with self.assertRaises(GlbError):
                Glb.from_bytes(raw)

    def test_external_images_are_embedded_only_from_the_source_folder(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t, "assets")
            root.mkdir()
            Path(t, "secret.png").write_bytes(PNG_B)
            Path(root, "skin.png").write_bytes(PNG_A)
            for uri, ok in (("skin.png", True), ("../secret.png", False), ("absent.png", False)):
                s = Glb.from_bytes(source_glb(self.m, extra=lambda b: b.j["images"].__setitem__(0, {"uri": uri})))
                s.base_dir = root
                if ok:
                    g, _ = restore(s, Glb.from_bytes(self.rig))
                    self.assertEqual(g.image_bytes(0), PNG_A)
                else:
                    with self.assertRaises(GlbError):
                        restore(s, Glb.from_bytes(self.rig))


if __name__ == "__main__":
    unittest.main()

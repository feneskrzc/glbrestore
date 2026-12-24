"""Hostile, malformed and awkward input. Every case must fail cleanly and write nothing."""
import io
import json
import random
import struct
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from builder import PNG_A, cube_sphere, flat, rigged_glb, source_glb

from glbrestore import CorrespondenceError, Glb, GlbError, Options, prepare, restore
from glbrestore.__main__ import main
from glbrestore.verify import structure_problems, verify


def repack(raw, edit):
    """Apply edit(json) to a GLB, keeping its BIN chunk."""
    n = struct.unpack_from("<I", raw, 12)[0]
    j = json.loads(raw[20:20 + n])
    text = edit(j)
    text = text if isinstance(text, bytes) else json.dumps(j).encode()
    text += b" " * (-len(text) % 4)
    rest = raw[20 + n:]
    return b"glTF" + struct.pack("<II", 2, 20 + len(text) + len(rest)) + struct.pack("<I4s", len(text), b"JSON") + text + rest


class Base(unittest.TestCase):
    def setUp(self):
        self.m = cube_sphere(2)
        self.src, self.rig = source_glb(self.m), rigged_glb(self.m["P"], self.m["T"])

    def bad(self, src=None, rig=None, text=""):
        with self.assertRaises(GlbError) as e:
            restore(Glb.from_bytes(src or self.src), Glb.from_bytes(rig or self.rig))
        self.assertIn(text, str(e.exception))


class Ambiguity(Base):
    def test_coincident_faces_with_equal_uvs_but_different_materials_are_ambiguous(self):
        m, n = self.m, len(self.m["P"])
        d = dict(P=np.tile(m["P"], (2, 1)), N=np.tile(m["N"], (2, 1)), UV=np.tile(m["UV"], (2, 1)), T=np.concatenate([m["T"], m["T"] + n]))
        P, T = flat(d, 2)
        half = len(T) // 2
        with self.assertRaises(CorrespondenceError) as e:
            restore(Glb.from_bytes(source_glb(d, materials=2)), Glb.from_bytes(rigged_glb(P, np.concatenate([T[half:], T[:half]]))))
        self.assertEqual(e.exception.code, "AMBIGUOUS")


class Resources(Base):
    def test_huge_accessor_without_data_is_rejected_before_allocation(self):
        def f(j):
            j["accessors"][0] = {"componentType": 5126, "type": "VEC3", "count": 10 ** 13}
        self.bad(repack(self.src, f), text="count")

    def test_zero_stride_cannot_amplify_a_small_file(self):
        def f(j):
            j["bufferViews"][j["accessors"][0]["bufferView"]]["byteStride"] = 0
            j["accessors"][0]["count"] = 10 ** 13
        self.bad(repack(self.src, f))

    def test_many_distinct_vertices_inside_the_tolerance_are_refused_quickly(self):
        n = 30_000
        P = (np.random.default_rng(0).random((n, 3)) * 1e-7).astype(np.float32)
        P[0], P[1], P[2] = (0, 0, 0), (1, 0, 0), (0, 1, 0)
        T = np.concatenate([[[0, 1, 2]], np.arange(n).reshape(-1, 3)]).astype(np.uint32)
        d = dict(P=P, N=np.tile(np.float32([0, 0, 1]), (n, 1)), UV=np.random.default_rng(1).random((n, 2)).astype(np.float32), T=T)
        t = time.time()
        with self.assertRaises(CorrespondenceError) as e:
            restore(Glb.from_bytes(source_glb(d)), Glb.from_bytes(rigged_glb(P, T)))
        self.assertEqual(e.exception.code, "TOO_DENSE")
        self.assertLess(time.time() - t, 10)

    def test_flat_axis_aligned_mesh_verifies_in_near_linear_time(self):
        k = 60
        y, z = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        P = np.stack([0 * y, y, z], -1).reshape(-1, 3).astype(np.float32)
        i = np.arange(k * (k + 1)).reshape(k, k + 1)[:, :-1].reshape(-1)
        T = np.concatenate([np.stack([i, i + k + 1, i + 1], 1), np.stack([i + 1, i + k + 1, i + k + 2], 1)]).astype(np.uint32)
        d = dict(P=P, N=np.tile(np.float32([1, 0, 0]), (len(P), 1)), UV=(P[:, 1:] / k).astype(np.float32), T=T)
        s, r = Glb.from_bytes(source_glb(d)), Glb.from_bytes(rigged_glb(P, T))
        out = restore(s, r)[0]
        t = time.time()
        self.assertTrue(verify(s, r, out)["ok"])
        self.assertLess(time.time() - t, 3)

    def test_oversized_file_is_rejected_without_reading_it(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t, "big.glb")
            p.write_bytes(self.src)
            with mock.patch("glbrestore.glb.MAX_FILE_BYTES", 100), self.assertRaises(GlbError):
                Glb.load(p)


class Malformed(Base):
    def test_negative_and_out_of_range_references_are_rejected(self):
        edits = {
            "material": lambda j: j["meshes"][0]["primitives"][0].update(material=-1),
            "POSITION": lambda j: j["meshes"][0]["primitives"][0]["attributes"].update(POSITION=-1),
            "bufferView": lambda j: j["accessors"][0].update(bufferView=-1),
            "mesh": lambda j: j["nodes"][0].update(mesh=7),
            "source": lambda j: j["textures"][0].update(source=-1),
            "sampler": lambda j: j["textures"][0].update(sampler=1.5),
            "index": lambda j: j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].update(index=99),
            "node": lambda j: j["scenes"][0].update(nodes=[-1]),
        }
        for what, f in edits.items():
            with self.subTest(what):
                self.bad(repack(self.src, f), text=what)

    def test_negative_offsets_are_rejected(self):
        self.bad(repack(self.src, lambda j: j["bufferViews"][0].update(byteOffset=-4)))
        self.bad(repack(self.src, lambda j: j["accessors"][0].update(byteOffset=-4)))

    def test_non_finite_positions_and_json_constants_are_rejected(self):
        P = self.m["P"].copy()
        P[0, 0] = np.nan
        no_bounds = lambda j: [a.pop(k, None) for a in j["accessors"] for k in ("min", "max")] and None  # noqa: E731
        self.bad(repack(source_glb(dict(self.m, P=P)), no_bounds), text="finite")
        self.bad(repack(self.src, lambda j: j["nodes"][0].update(translation=[float("nan"), 0, 0])))

    def test_deeply_nested_json_is_rejected(self):
        self.bad(repack(self.src, lambda j: b'{"a":' * 100_000 + b"1" + b"}" * 100_000), text="JSON")

    def test_zero_size_and_empty_meshes_are_rejected(self):
        self.bad(source_glb(dict(self.m, P=self.m["P"] * 0)), rigged_glb(self.m["P"] * 0, self.m["T"]), "zero size")

    def test_rig_features_that_pruning_could_corrupt_are_refused(self):
        self.bad(rig=repack(self.rig, lambda j: j["nodes"][1].update(extensions={"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 0}}})),
                 text="EXT_mesh_gpu_instancing")
        self.bad(rig=repack(self.rig, lambda j: j["accessors"][-1].update(sparse={"count": 1})), text="sparse")

    def test_invalid_options_are_rejected(self):
        for o in (Options(scale=0), Options(scale=float("nan")), Options(tolerance=-1), Options(tolerance=.5)):
            with self.subTest(o), self.assertRaises(GlbError):
                restore(Glb.from_bytes(self.src), Glb.from_bytes(self.rig), o)


class Paths(Base):
    def test_network_and_absolute_image_paths_never_touch_the_filesystem(self):
        for uri in ("//server/share/x.png", "\\\\server\\share\\x.png", "%5C%5Cserver%5Cshare%5Cx.png", "/etc/x.png", "C:/x.png", "file:///x.png",
                    "a/../../x.png", "x%00.png", "http://host/x.png"):
            g = Glb.from_bytes(source_glb(self.m, extra=lambda b: b.j["images"].__setitem__(0, {"uri": uri})))
            with self.subTest(uri), mock.patch.object(Path, "resolve", side_effect=AssertionError("filesystem touched")), \
                    mock.patch.object(Path, "is_file", side_effect=AssertionError("filesystem touched")), self.assertRaises(GlbError):
                restore(g, Glb.from_bytes(self.rig))

    def test_symlink_may_not_lead_out_of_the_source_folder(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t, "assets")
            root.mkdir()
            Path(t, "secret.png").write_bytes(PNG_A)
            try:
                Path(root, "link.png").symlink_to(Path(t, "secret.png"))
            except OSError:
                self.skipTest("this system does not allow creating symlinks")
            g = Glb.from_bytes(source_glb(self.m, extra=lambda b: b.j["images"].__setitem__(0, {"uri": "link.png"})))
            g.base_dir = root
            with self.assertRaises(GlbError):
                restore(g, Glb.from_bytes(self.rig))

    def test_existing_temporary_file_is_not_clobbered(self):
        with tempfile.TemporaryDirectory() as t:
            Path(t, "o.glb.tmp").write_text("mine")
            Glb.from_bytes(self.src).save(Path(t, "o.glb"))
            self.assertEqual(Path(t, "o.glb.tmp").read_text(), "mine")
            self.assertEqual(sorted(p.name for p in Path(t).iterdir()), ["o.glb", "o.glb.tmp"])

    def test_report_may_not_overwrite_an_input_or_the_output(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "s.glb").write_bytes(self.src)
            (d / "r.glb").write_bytes(self.rig)
            for rep in ("s.glb", "r.glb", "o.glb"):
                with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                    code = main(["restore", str(d / "s.glb"), str(d / "r.glb"), str(d / "o.glb"), "--report", str(d / rep)])
                self.assertEqual(code, 1, rep)
            self.assertEqual((d / "s.glb").read_bytes(), self.src)
            self.assertEqual((d / "r.glb").read_bytes(), self.rig)


class Names(Base):
    def test_bone_names_are_never_rewritten(self):
        p = Glb.from_bytes(prepare(Glb.from_bytes(source_glb(self.m, name="body_LOD1"))).to_bytes())
        hidden = p.json["nodes"][0]["name"]
        suffix = hidden[len("body_LOD1"):]
        rig = repack(self.rig, lambda j: j["nodes"][1].update(name="arm" + suffix))
        g, _ = restore(Glb.from_bytes(self.src), Glb.from_bytes(rig))
        self.assertEqual(g.json["nodes"][1]["name"], "arm" + suffix)

    def test_unicode_and_lone_surrogate_names_survive(self):
        for name in ("Gövde 身体", "\ud800"):
            raw = repack(self.src, lambda j: j["nodes"][0].update(name=name))
            self.assertEqual(Glb.from_bytes(Glb.from_bytes(raw).to_bytes()).json["nodes"][0]["name"], name)


class Compliance(Base):
    def test_empty_bin_chunk_is_omitted(self):
        raw = Glb({"asset": {"version": "2.0"}}).to_bytes()
        self.assertEqual(len(raw), 20 + struct.unpack_from("<I", raw, 12)[0])

    def test_tangent_handedness_is_exactly_plus_or_minus_one(self):
        def extra(b):
            t = np.tile(np.array([1, 0, 0, -.98], np.float32), (len(self.m["P"]), 1))
            b.j["meshes"][0]["primitives"][0]["attributes"]["TANGENT"] = b.acc(t)
        # source_glb re-indexes vertices, but every vertex carries the same tangent
        g, _ = restore(Glb.from_bytes(source_glb(self.m, extra=extra)), Glb.from_bytes(self.rig))
        w = g.accessor(g.json["meshes"][0]["primitives"][0]["attributes"]["TANGENT"])[:, 3]
        self.assertEqual(set(w.tolist()), {-1.0})

    def test_output_is_aligned_and_structurally_valid(self):
        g = Glb.from_bytes(restore(Glb.from_bytes(self.src), Glb.from_bytes(self.rig))[0].to_bytes())
        self.assertEqual(structure_problems(g), [])
        self.assertTrue(all(v["byteOffset"] % 4 == 0 for v in g.json["bufferViews"]))
        self.assertIn(PNG_A, bytes(g.bin))


class Fuzz(Base):
    def test_random_corruption_never_crashes_or_writes_an_unverified_file(self):
        rnd = random.Random(20261225)

        def scramble(x):
            """Replace one random value somewhere in the JSON tree."""
            spots = []

            def walk(v):
                for k in (v if isinstance(v, dict) else range(len(v)) if isinstance(v, list) else ()):
                    spots.append((v, k))
                    walk(v[k])
            walk(x)
            c, k = rnd.choice(spots)
            c[k] = rnd.choice([-1, 0, 1, 2 ** 40, 1.5, None, True, "x", [], {}, [0], {"index": 0}, float("inf")])
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for i in range(250):
                files = {"s.glb": self.src, "r.glb": self.rig}
                target = rnd.choice(list(files))
                if i % 3:
                    files[target] = repack(files[target], scramble)
                else:
                    b = bytearray(files[target])
                    for _ in range(rnd.randint(1, 6)):
                        b[rnd.randrange(len(b))] = rnd.randrange(256)
                    files[target] = bytes(b[:rnd.randrange(len(b))]) if i % 2 else bytes(b)
                for n, raw in files.items():
                    (d / n).write_bytes(raw)
                out = d / "o.glb"
                out.unlink(missing_ok=True)
                with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                    code = main(["restore", str(d / "s.glb"), str(d / "r.glb"), str(out)])
                self.assertIn(code, (0, 1, 3, 4), i)
                self.assertEqual(out.exists(), code == 0, i)


if __name__ == "__main__":
    unittest.main()

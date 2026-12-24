import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from builder import cube_sphere, rigged_glb, source_glb

from glbrestore import Glb, restore
from glbrestore.__main__ import main
from glbrestore.restore import SUFFIX
from glbrestore.verify import verify


class Verify(unittest.TestCase):
    """The verifier must catch corruption, otherwise its green result means nothing."""

    def setUp(self):
        m = cube_sphere()
        self.s, self.r = Glb.from_bytes(source_glb(m)), Glb.from_bytes(rigged_glb(m["P"], m["T"]))
        self.g = restore(self.s, self.r)[0]
        self.prim = self.g.json["meshes"][0]["primitives"][0]

    def failed(self):
        return {c["check"] for c in verify(self.s, self.r, self.g)["checks"] if not c["ok"]}

    def poke(self, accessor, fn):
        a = self.g.json["accessors"][accessor]
        x = fn(self.g.accessor(accessor))
        off = self.g.json["bufferViews"][a["bufferView"]]["byteOffset"]
        self.g.bin[off:off + x.nbytes] = x.tobytes()

    def test_good_file_passes(self):
        rep = verify(self.s, self.r, self.g)
        self.assertTrue(rep["ok"], [c for c in rep["checks"] if not c["ok"]])

    def test_unrepaired_file_fails(self):
        self.g = self.r
        self.assertIn("body: UVs match source", self.failed())
        self.assertIn("body: textures match source", self.failed())

    def test_detects_swapped_uvs(self):
        self.poke(self.prim["attributes"]["TEXCOORD_0"], lambda x: x[::-1].copy())
        self.assertIn("body: UVs match source", self.failed())

    def test_detects_single_wrong_uv(self):
        def f(x):
            x[17] += .01
            return x
        self.poke(self.prim["attributes"]["TEXCOORD_0"], f)
        self.assertIn("body: UVs match source", self.failed())

    def test_detects_moved_vertex_weights_ibm_and_animation(self):
        def bump(x):
            x[0, 0] += 1
            return x
        for acc, check in ((self.prim["attributes"]["POSITION"], "body: geometry and skin weights unchanged"),
                           (self.prim["attributes"]["WEIGHTS_0"], "body: geometry and skin weights unchanged"),
                           (self.g.json["skins"][0]["inverseBindMatrices"], "skins and inverse bind matrices unchanged"),
                           (self.g.json["animations"][0]["samplers"][0]["output"], "animations unchanged")):
            keep = bytes(self.g.bin)
            self.poke(acc, bump)
            self.assertIn(check, self.failed())
            self.g.bin = bytearray(keep)

    def test_detects_changed_hierarchy_and_dropped_channel(self):
        self.g.json["nodes"][1]["translation"] = [0, -2, 0]
        self.assertIn("node hierarchy unchanged", self.failed())
        self.g.json["animations"][0]["channels"] = []
        self.assertIn("animations unchanged", self.failed())

    def test_detects_wrong_texture_bytes(self):
        v = self.g.json["bufferViews"][self.g.json["images"][0]["bufferView"]]
        self.g.bin[v["byteOffset"] + 9] ^= 1
        self.assertIn("body: textures match source", self.failed())


class Cli(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d, self.m = Path(t.name), cube_sphere()
        (self.d / "s.glb").write_bytes(source_glb(self.m))
        (self.d / "r.glb").write_bytes(rigged_glb(self.m["P"], self.m["T"]))

    def run_cli(self, *a):
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            code = main([str(x) for x in a])
        return code, o.getvalue(), e.getvalue()

    def test_restore_writes_verified_output_and_report(self):
        code, out, err = self.run_cli("restore", self.d / "s.glb", self.d / "r.glb", self.d / "o.glb", "--report", self.d / "o.json")
        self.assertEqual(code, 0, err)
        rep = json.loads((self.d / "o.json").read_text("utf-8"))
        self.assertTrue(rep["verification"]["ok"])
        self.assertIn("TEXCOORD_0", rep["before"]["meshes"]["body"]["missing_vs_source"])
        self.assertEqual(rep["after"]["meshes"]["body"]["missing_vs_source"], [])
        self.assertEqual(self.run_cli("verify", self.d / "s.glb", self.d / "r.glb", self.d / "o.glb")[0], 0)

    def test_refusal_exits_3_writes_report_but_no_glb(self):
        P = self.m["P"].copy()
        P[0] += .1
        (self.d / "r.glb").write_bytes(rigged_glb(P, self.m["T"]))
        code, _, err = self.run_cli("restore", self.d / "s.glb", self.d / "r.glb", self.d / "o.glb", "--report", self.d / "o.json")
        self.assertEqual(code, 3)
        self.assertIn("POSITION_MISMATCH", err)
        self.assertFalse((self.d / "o.glb").exists())
        self.assertEqual(json.loads((self.d / "o.json").read_text("utf-8"))["refused"]["code"], "POSITION_MISMATCH")

    def test_never_overwrites_an_input(self):
        before = (self.d / "r.glb").read_bytes()
        self.assertEqual(self.run_cli("restore", self.d / "s.glb", self.d / "r.glb", self.d / "r.glb")[0], 1)
        self.assertEqual((self.d / "r.glb").read_bytes(), before)

    def test_failed_verify_exits_4(self):
        self.assertEqual(self.run_cli("verify", self.d / "s.glb", self.d / "r.glb", self.d / "r.glb")[0], 4)

    def test_corrupt_and_missing_files_exit_1_without_traceback(self):
        (self.d / "bad.glb").write_bytes(b"glTF" + b"\2\0\0\0" + b"\xff" * 40)
        for p in ("bad.glb", "nope.glb"):
            code, _, err = self.run_cli("restore", self.d / p, self.d / "r.glb", self.d / "o.glb")
            self.assertEqual(code, 1)
            self.assertTrue(err.startswith("error:"), err)

    def test_prepare(self):
        self.assertEqual(self.run_cli("prepare", self.d / "s.glb", self.d / "p.glb", "--lod", f"1={self.d / 's.glb'}")[0], 0)
        self.assertEqual([n["name"] for n in Glb.load(self.d / "p.glb").json["nodes"]], ["body", "body_LOD1" + SUFFIX])


if __name__ == "__main__":
    unittest.main()

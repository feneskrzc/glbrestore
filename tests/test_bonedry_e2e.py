"""Runs the installed BoneDry CLI on the example mannequin. Skipped when bonedry is not on PATH."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from glbrestore import CorrespondenceError, Glb, Options, restore
from glbrestore.verify import verify

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "mannequin"
SCRIPT = SAMPLE / "walk.bd"
PREPARED = SAMPLE / "source.glb"


def bonedry(cwd, script, *outs):
    Path(cwd, "t.bd").write_text(script, encoding="utf-8")
    r = subprocess.run(["bonedry", "eval", *sum([["--out", o] for o in outs], []), "t.bd"], cwd=cwd, capture_output=True, text=True, timeout=90)
    if r.returncode:
        raise AssertionError(r.stdout + r.stderr)


@unittest.skipUnless(shutil.which("bonedry"), "needs bonedry on PATH")
class RealBoneDry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.d = Path(cls.tmp.name)
        shutil.copy(PREPARED, cls.d / "source.glb")
        cls.src, cls.script = Glb.load(PREPARED), SCRIPT.read_text("utf-8")
        cls.targets = ["a.glb", "a.unity.glb", "a.godot.glb", "a.ue.glb"]
        bonedry(cls.d, cls.script, *cls.targets)

    def test_every_glb_target_loses_data_and_is_repaired(self):
        for t in self.targets:
            with self.subTest(t):
                rig = Glb.load(self.d / t)
                self.assertNotIn("images", rig.json)
                self.assertFalse(any("TEXCOORD_0" in p["attributes"] for m in rig.json["meshes"] for p in m["primitives"]))
                out, rep = restore(self.src, rig)
                v = verify(self.src, rig, out)
                self.assertTrue(v["ok"], [c for c in v["checks"] if not c["ok"]])
                self.assertEqual(sorted(m["mesh"] for m in rep["meshes"]), ["body", "body_LOD1", "body_LOD2"])

    def test_scale_rig(self):
        bonedry(self.d, self.script.replace("clip = rig", "rig2 = rig | scale_rig(0.65)\nclip = rig2"), "scaled.glb")
        rig = Glb.load(self.d / "scaled.glb")
        with self.assertRaises(CorrespondenceError) as e:
            restore(self.src, rig)
        self.assertIn("--scale 0.65", str(e.exception))
        out, _ = restore(self.src, rig, Options(scale=.65))
        self.assertTrue(verify(self.src, rig, out, scale=.65)["ok"])

    def test_rigid_parts_with_native_lods(self):
        from builder import cube_sphere, source_glb

        def extra(b):
            for name, n, y in (("arm", 3, 3.0), ("arm_LOD1", 1, 3.0), ("base_LOD1", 1, 0.0)):
                m = cube_sphere(n)
                b.node(name, [b.prim(m["T"], 0, POSITION=m["P"], NORMAL=m["N"], TEXCOORD_0=m["UV"])], translation=[0, y, 0], rotation=[0, .6, 0, .8])
        raw = source_glb(cube_sphere(), name="base", node_kw=dict(scale=[.5, .5, .5], rotation=[.6, 0, 0, .8]), extra=extra)
        (self.d / "parts.glb").write_bytes(raw)
        bonedry(self.d, 'a = load("parts.glb")\nrig = a | rig_from_parts(root="base", name="r")\n'
                '  | joint("j", parent="base", child="arm", type="hinge", anchor=(0,0,1), axis=(0,0,1))\n'
                'clip = rig | animate(name="spin", duration=1.0, fps=10) | actuate("j", from=0, to=90)', "parts_out.glb")
        src, rig = Glb.from_bytes(raw), Glb.load(self.d / "parts_out.glb")
        out, rep = restore(src, rig)
        self.assertEqual(sorted(rep["lods_reattached"]), ["arm_LOD1", "base_LOD1"])
        v = verify(src, rig, out)
        self.assertTrue(v["ok"], [c for c in v["checks"] if not c["ok"]])
        w = out.world_matrices()  # each LOD still sits exactly where the source put it
        sw = src.world_matrices()
        for name in ("arm_LOD1", "base_LOD1"):
            i = next(i for i, n in enumerate(out.json["nodes"]) if n["name"] == name)
            k = next(i for i, n in enumerate(src.json["nodes"]) if n["name"] == name)
            np.testing.assert_allclose(w[i], sw[k], atol=1e-6)

    def test_sample_lods_are_skinned_to_the_same_skeleton(self):
        rig = Glb.load(self.d / "a.unity.glb")
        out, _ = restore(self.src, rig)
        joints = [s["joints"] for s in out.json["skins"]]
        self.assertEqual(len(joints), 3)
        self.assertTrue(all(j == joints[0] for j in joints))


if __name__ == "__main__":
    unittest.main()

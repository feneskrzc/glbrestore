"""Repairs the committed BoneDry v0.2.0 export of the example mannequin. Needs no external tools."""
import unittest
from pathlib import Path

from glbrestore import Glb, restore
from glbrestore.verify import summary, verify

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "mannequin"


class Example(unittest.TestCase):
    def test_committed_example_is_repaired(self):
        source, rigged = Glb.load(EXAMPLE / "source.glb"), Glb.load(EXAMPLE / "rigged.glb")
        self.assertEqual(rigged.json["asset"]["generator"], "BoneDry 0.2.0")
        before = summary(rigged, source)
        self.assertEqual(before["images"], 0)
        self.assertIn("TEXCOORD_0", before["meshes"]["body"]["missing_vs_source"])
        out, report = restore(source, rigged)
        after = summary(out, source)
        self.assertEqual(after["images"], len(source.json["images"]))
        self.assertEqual({k: m["missing_vs_source"] for k, m in after["meshes"].items()}, {"body": [], "body_LOD1": [], "body_LOD2": []})
        self.assertEqual(report["warnings"], [])
        result = verify(source, rigged, out)
        self.assertTrue(all(c["ok"] for c in result["checks"]), result["checks"])


if __name__ == "__main__":
    unittest.main()

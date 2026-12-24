"""Rebuild the example: model -> 3 baked LODs -> prepare -> rig -> restore -> preview.

Usage: python build.py OUTPUT_DIR. Needs sculta, hullyeah and bonedry on PATH, and glbrestore[preview] installed.
Results are equivalent but not byte-identical to the committed files, because Hullyeah 0.4.0's UV packing varies between runs.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE, OUT = Path(__file__).resolve().parent, Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)


def run(*cmd):
    print("+", " ".join(cmd[:4]), "...", flush=True)
    subprocess.run(cmd, cwd=OUT, check=True, stdout=subprocess.DEVNULL)


def tool(*args):
    run(sys.executable, "-m", "glbrestore", *args)


for f in ("mannequin.sculta", "walk.bd"):
    shutil.copy(HERE / f, OUT / f)
run("sculta", "eval", "--out", "model.glb", "mannequin.sculta")
for level, (step, res) in enumerate([("", 512), ("| decimate(tris=1800) ", 256), ("| decimate(tris=800) ", 128)]):
    run("hullyeah", "eval", "-q", "--no-strict", "-e", f'body = load("model.glb") | weld(eps=1e-5) {step}| uv_pack(angle=60, margin=0.015) '
        f'| bake_maps(res={res}, samples=16, ao="sdf")', "--glb", f"lod{level}.glb")
tool("prepare", "lod0.glb", "source.glb", "--lod", "1=lod1.glb", "--lod", "2=lod2.glb")
run("bonedry", "eval", "--out", "rigged.glb", "walk.bd")
tool("restore", "source.glb", "rigged.glb", "restored.glb", "--report", "report.json")
tool("preview", "before_after.png", "source.glb:body", "rigged.glb:body:0.25", "restored.glb:body:0.25", "restored.glb:body:0.75")
tool("preview", "lods.png", "restored.glb:body:0.25", "restored.glb:body_LOD1:0.25", "restored.glb:body_LOD2:0.25")

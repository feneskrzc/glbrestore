# glbrestore

[![CI](https://github.com/feneskrzc/glbrestore/actions/workflows/ci.yml/badge.svg)](https://github.com/feneskrzc/glbrestore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Restore UVs, textures, materials, normals and tangents to rigged GLB assets without compromising skeletal animation or skinning.

[BoneDry](https://github.com/wrong-nebula/bonedry) v0.2.0 rigs and animates GLB models, but its GLB output has no UVs or
textures, and its recomputed normals break along UV seams. glbrestore copies the lost data back from the original file and
leaves the rig as BoneDry made it.

![Source, BoneDry output, and the restored file in two walk poses](docs/before_after.png)

*Left to right: textured source, BoneDry v0.2.0 output, restored file at 0.25 s and 0.75 s of the walk clip.*

> [!IMPORTANT]
> **Unity import has not been validated yet.** Restored files pass this project's checks and the Khronos glTF Validator with
> no errors, but nobody has confirmed the result in Unity.

This is an independent project. It is not affiliated with or endorsed by BoneDry or Hullyeah.

## Install

Needs Python 3.10 or newer. NumPy is the only dependency; Pillow is optional and used only by `preview`.

```sh
python -m pip install "glbrestore[preview] @ git+https://github.com/feneskrzc/glbrestore@v0.1.0"
```

## Use

```sh
glbrestore restore source.glb rigged.glb restored.glb --report report.json
```

- `source.glb` is the exact file BoneDry loaded.
- `rigged.glb` is what BoneDry exported: `.glb`, `.unity.glb`, `.godot.glb` or `.ue.glb`.

To try it on the included example:

```sh
git clone https://github.com/feneskrzc/glbrestore
cd glbrestore/examples/mannequin
glbrestore restore source.glb rigged.glb restored.glb
glbrestore preview compare.png source.glb:body rigged.glb:body:0.25 restored.glb:body:0.25
```

| Command | Purpose |
|---|---|
| `prepare SOURCE OUTPUT [--lod N=FILE]` | Make LODs survive skinning; bundle separately textured LOD files |
| `restore SOURCE RIGGED OUTPUT` | Repair, verify, then write |
| `verify SOURCE RIGGED REPAIRED` | Check an existing file |
| `inspect FILE` | Summarise a GLB as JSON |
| `preview OUTPUT.png FILE[:NODE[:TIME]]...` | Render posed, textured panels |

| `restore` option | Meaning |
|---|---|
| `--scale F` | Needed if the BoneDry script used `scale_rig(F)` |
| `--allow-unmatched NODE` | Accept that this mesh stays unrepaired or missing |
| `--normals keep` | Keep BoneDry's normals instead of restoring the originals |
| `--tolerance T` | Position tolerance relative to mesh size (default `1e-5`) |
| `--report FILE` | Write a JSON report, also when refusing |

## With BoneDry and Hullyeah

For a single mesh without LODs, rig the file in BoneDry and run `restore`. For LODs:

1. **Unwrap and bake each level on its own** in [Hullyeah](https://github.com/wrong-nebula/hullyeah). Meshes made by the `lod()` step in
   Hullyeah v0.4.0 have all-zero UVs, so they cannot show a texture.

   ```sh
   hullyeah eval --no-strict -e 'b = load("model.glb") | uv_pack() | bake_maps(res=512)' --glb lod0.glb
   hullyeah eval --no-strict -e 'b = load("model.glb") | decimate(tris=1800) | uv_pack() | bake_maps(res=256)' --glb lod1.glb
   ```

2. **Bundle them.** This also hides the `_LOD1` names from BoneDry, which would otherwise skip those meshes in `bind_skin`.

   ```sh
   glbrestore prepare lod0.glb source.glb --lod 1=lod1.glb
   ```

3. **Rig `source.glb`** in BoneDry, then **restore**. The original names come back.

   ```sh
   bonedry eval --out rigged.glb walk.bd
   glbrestore restore source.glb rigged.glb restored.glb
   ```

Do not bake again between steps 2 and 3. Hullyeah v0.4.0's UV layout can change from run to run.

![Three restored LODs in the same pose](docs/lods.png)

## What is restored

| Data | |
|---|---|
| `TEXCOORD_n`, `COLOR_n` | yes |
| Normals and tangents | yes, by default |
| Materials, textures, samplers, texture transforms, material extensions | yes; image bytes are copied unchanged |
| Several materials on one mesh | yes; split back into primitives |
| LODs | yes; see above for skinned meshes |
| Skeleton, weights, inverse bind matrices, animations | left exactly as BoneDry wrote them |

Normals matter because BoneDry recomputes them per vertex, and vertices are duplicated along UV seams. Left: only UVs and
textures restored. Right: normals restored too.

![Seam artefacts with BoneDry's normals, and the restored normals](docs/normals.png)

## Safe refusal

glbrestore never assumes that vertex order survived. It places both meshes in the bind pose and matches triangles by
position and winding. Every rigged triangle must pair with exactly one source triangle, and the other way round.
If that cannot be proven, it stops and writes no output file.

| Exit code | Meaning |
|---|---|
| 0 | Restored and verified |
| 1 | Bad input or I/O error |
| 3 | Refused: no safe correspondence |
| 4 | The result failed verification |

| Refusal | Usual cause | What to do |
|---|---|---|
| `POSITION_MISMATCH` | Wrong source file or a scaled rig | Use the exact file BoneDry loaded, or `--scale` |
| `TRIANGLE_COUNT`, `TOPOLOGY_MISMATCH` | Mesh edited after the source was saved | Finish mesh edits before rigging |
| `AMBIGUOUS` | Coincident faces with different UVs or materials | Offset the duplicate surface slightly |
| `TOO_DENSE`, `TOO_LARGE` | Far more detail than the tolerance can separate, or over 2 million positions | Clean up or split the mesh |
| `SOURCE_NODE_LOST` | LODs not prepared, or a part was not bound | Run `prepare`, or `--allow-unmatched` |
| `NO_SOURCE` | BoneDry generated the part | `--allow-unmatched` |

An older output file is left alone on failure, so check the exit code. In one case order is used: a few coincident
triangles are resolved by it if at least half the mesh is unambiguous and all of that part proves order was preserved.

Before writing, a separate verifier checks every triangle's UVs, textures and normals against the source, and compares rig data
bit for bit with BoneDry's output.

## Limitations

- Unity import is not validated. No artist-made character has been tested, only synthetic meshes and generated figures.
- LODs are separate meshes (`body`, `body_LOD1`, ...). If your importer does not build an LOD group, all of them are drawn.
- Not restored: source morph targets, source skins and animations, primitive extensions, and collision hulls of skinned
  meshes. The tool warns about morph targets, primitive extensions and hulls.
- Props from `equip()` and BoneDry's generated cloth are left as they are.
- Characters combined with `pair_scene` must be restored before combining.
- Refused inputs: Draco or meshopt compression, sparse accessors, non-triangle-list primitives, external buffers, files over 1 GiB.
- Tested against BoneDry v0.2.0. Other tools that keep the triangles intact may work but are not covered by tests.

## Benchmarks

`python benchmarks/run.py` on Windows 11 with Python 3.11.9 and NumPy 2.4.6. Meshes are synthetic, with vertices and triangles
shuffled. Times are the median of three runs after a warm-up.

| Triangles | Vertices | restore | verify | Peak memory in restore |
|---:|---:|---:|---:|---:|
| 1,200 | 726 | 0.01 s | 0.06 s | 1 MB |
| 10,800 | 5,766 | 0.06 s | 0.96 s | 8 MB |
| 50,700 | 26,136 | 0.36 s | 3.68 s | 38 MB |

`restore` on the command line also runs `verify`, so add both columns. Results depend on your machine.

## Development

```sh
python -m pip install -e ".[preview]"
python -m unittest discover -s tests
```

Tests that run BoneDry itself are skipped unless `bonedry` is on `PATH`; CI always runs them. CI also runs the Khronos glTF Validator.
See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE). The example files are [CC0](examples/README.md). No BoneDry or Hullyeah code is included.

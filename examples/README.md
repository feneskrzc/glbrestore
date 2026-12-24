# Example

`mannequin/` is an original test figure made for this repository with Sculta 0.5.0, Hullyeah 0.4.0 and BoneDry 0.2.0.
The files in this folder are released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

| File | What it is |
|---|---|
| `mannequin.sculta` | Model script |
| `source.glb` | Textured source with two bundled LODs, as passed to BoneDry |
| `walk.bd` | BoneDry rig and walk clip |
| `rigged.glb` | BoneDry v0.2.0's export, with the data loss |
| `build.py` | Rebuilds everything into a folder of your choice |

`source.glb` is kept exactly as produced. The Khronos validator reports errors in it, because Hullyeah 0.4.0 rounds the
declared position bounds. The restored file has no errors.

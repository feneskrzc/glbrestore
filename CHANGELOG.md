# Changelog

This project follows [Semantic Versioning](https://semver.org/). Before 1.0, minor versions may change the CLI or API.

## 0.1.0 - 2026-12-25

First public release.

- `restore`: puts UVs, vertex colours, normals, tangents, materials, textures and rigid LODs back onto GLB files exported by BoneDry.
- `prepare`: makes LODs survive BoneDry's skinning, and bundles separately textured LOD files.
- `verify`: checks a restored file with a separate algorithm. `restore` always runs it before writing.
- `inspect` and `preview` helpers.
- Refuses, without writing anything, when a safe vertex correspondence cannot be proven.
- Unity import has not been validated yet.

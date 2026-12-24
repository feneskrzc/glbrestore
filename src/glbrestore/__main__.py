"""Command line: prepare | restore | verify | inspect | preview.

Exit codes: 0 ok, 1 bad input or I/O error, 3 correspondence refused, 4 verification failed.
Nothing is written to the output .glb unless the result has passed verification.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

from . import __version__
from .glb import Glb, GlbError
from .match import CorrespondenceError
from .restore import Options, prepare, restore
from .verify import summary, verify


def _lod(text):
    level, _, path = text.partition("=")
    if not level.isdigit() or int(level) < 1 or not path:
        raise argparse.ArgumentTypeError("expected LEVEL=FILE, e.g. 1=hero_lod1.glb")
    return int(level), path


def parser():
    p = argparse.ArgumentParser(prog="glbrestore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("prepare", help="make a source GLB whose LODs survive BoneDry skinning")
    c.add_argument("source")
    c.add_argument("output")
    c.add_argument("--lod", action="append", type=_lod, default=[], metavar="LEVEL=FILE", help="bundle a separately textured LOD (repeatable)")
    for name, text in (("restore", "graft lost data back onto BoneDry's output"), ("verify", "check a repaired file independently")):
        c = sub.add_parser(name, help=text)
        c.add_argument("source", help="the GLB that BoneDry loaded")
        c.add_argument("rigged", help="the GLB that BoneDry exported")
        c.add_argument("output" if name == "restore" else "repaired")
        c.add_argument("--scale", type=float, default=1.0, help="uniform factor applied in BoneDry, e.g. by scale_rig()")
        c.add_argument("--tolerance", type=float, default=1e-5, help="position tolerance relative to mesh size (default 1e-5)")
        c.add_argument("--report", help="write a JSON report")
        if name == "restore":
            c.add_argument("--normals", choices=("source", "keep"), default="source")
            c.add_argument("--allow-unmatched", action="append", default=[], metavar="NODE", help="accept that this mesh stays unrepaired or missing")
    c = sub.add_parser("inspect", help="summarise a GLB as JSON")
    c.add_argument("file")
    c = sub.add_parser("preview", help="render textured, posed panels to one PNG (needs Pillow)")
    c.add_argument("output")
    c.add_argument("panels", nargs="+", metavar="FILE[:NODE[:TIME]]")
    c.add_argument("--size", type=int, default=420)
    c.add_argument("--yaw", type=float, default=55)
    return p


def run(a):
    if a.cmd == "inspect":
        print(json.dumps(summary(Glb.load(a.file)), indent=1))
        return 0
    if a.cmd == "preview":
        from .preview import render_panels
        render_panels(a.output, a.panels, a.size, a.yaw)
        return 0
    if a.cmd == "prepare":
        inputs = [a.source] + [p for _, p in a.lod]
        _guard(a.output, inputs)
        prepare(Glb.load(a.source), {n: Glb.load(p) for n, p in a.lod}).save(a.output)
        print(f"wrote {a.output}")
        return 0

    if a.report:
        _guard(a.report, [a.source, a.rigged, a.output if a.cmd == "restore" else a.repaired])
    source, rigged = Glb.load(a.source), Glb.load(a.rigged)
    report = {"tool": f"glbrestore {__version__}", "source": Path(a.source).name, "rigged": Path(a.rigged).name}
    try:
        if a.cmd == "restore":
            _guard(a.output, [a.source, a.rigged])
            report["before"] = summary(rigged, source)
            try:
                out, report["repair"] = restore(source, rigged, Options(a.scale, a.tolerance, a.normals, tuple(a.allow_unmatched)))
            except CorrespondenceError as e:
                report["refused"] = {"code": e.code, "message": str(e), **e.details}
                print(f"refused [{e.code}]: {e}", file=sys.stderr)
                return 3
            out = Glb.from_bytes(out.to_bytes())  # verify what will actually be on disk
            report["after"] = summary(out, source)
        else:
            out = Glb.load(a.repaired)
        report["verification"] = verify(source, rigged, out, a.scale, a.tolerance)
        for c in report["verification"]["checks"]:
            if not c["ok"]:
                print(f"{'note' if c.get('advisory') else 'FAILED'}: {json.dumps(c)}", file=sys.stderr)
        if not report["verification"]["ok"]:
            return 4
        if a.cmd == "restore":
            out.save(a.output)
            for w in report["repair"]["warnings"]:
                print(f"warning: {w}", file=sys.stderr)
            print(f"wrote {a.output} ({len(report['repair']['meshes'])} meshes repaired, {len(report['verification']['checks'])} checks passed)")
        else:
            print(f"ok ({len(report['verification']['checks'])} checks)")
        return 0
    finally:
        if a.report:
            Path(a.report).parent.mkdir(parents=True, exist_ok=True)
            Path(a.report).write_text(json.dumps(report, indent=1), encoding="utf-8")


def _guard(output, inputs):
    if Path(output).resolve() in {Path(p).resolve() for p in inputs}:
        raise GlbError(f"writing {Path(output).name} would overwrite another file of this command")


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return run(a)
    except (GlbError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, ArithmeticError, RecursionError, MemoryError, struct.error) as e:
        print(f"error: malformed glTF ({type(e).__name__}: {e})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

"""The benchmark's command line: list methods and laws, run a benchmark, summarize, report and plot rows.

The command line uses only the standard library (plotting needs the ``plot``
extra), so the package keeps its NumPy-and-SciPy-only dependency contract.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from . import get_law, list_laws, list_methods, load_rows, run, summarize, write_rows

_PROG = f"python -m {__package__ or 'bench'}"


def _cmd_list(args: argparse.Namespace) -> int:
    ms = list_methods(kind=args.kind, assumes=args.assumes)
    if args.json:
        print(json.dumps([m.describe() for m in ms], indent=1))
        return 0
    for m in ms:
        flag = "" if m.available else f"  [unavailable: needs {', '.join(m.missing_packages())}]"
        print(f"{m.name:34s} {m.kind:8s} {m.guarantee:24s} tier={m.knowledge:9s} "
              f"assumes={','.join(m.assumes):28s}{flag}")
        print(f"{'':34s} {m.reference}")
    return 0


def _cmd_laws(args: argparse.Namespace) -> int:
    for law in list_laws(satisfies=args.satisfies):
        print(f"{law.name:28s} mean={law.mean:<10.6g} {','.join(law.satisfies)}")
    return 0


def _references(args: argparse.Namespace) -> list[str] | None:
    refs = list(args.references or [])
    if args.reference and args.reference not in refs:
        refs.append(args.reference)
    return refs or None


def _cmd_run(args: argparse.Namespace) -> int:
    for module in args.plugin or ():
        importlib.import_module(module)  # a plugin can register the laws named below
    laws = args.laws or [law.name for law in list_laws(satisfies=args.satisfies)]
    for name in laws:
        get_law(name)  # fail fast on a typo
    if args.methods is None:
        skipped = [m.name for m in list_methods(kind=args.kind) if not m.available]
        if skipped:
            print(f"not run (optional packages missing): {', '.join(skipped)}", file=sys.stderr)
    rows = run(
        args.methods,
        laws,
        kind=args.kind,
        n=args.n,
        alpha=args.alpha,
        reps=args.reps,
        seed=args.seed,
        horizon=args.horizon,
        t_min=args.t_min,
        references=_references(args),
        sampling=args.sampling,
        path_length=args.path_length,
        jobs=args.jobs,
        plugins=args.plugin or (),
        progress=(lambda r: print(r["cell_id"], r["exit_status"], file=sys.stderr)) if args.verbose else None,
    )
    if args.out:
        write_rows(rows, args.out)
        print(f"wrote {len(rows)} rows to {args.out}")
    else:
        for r in summarize(rows, reference=args.reference, cross_class=args.cross_class):
            print(json.dumps(r))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    for r in summarize(load_rows(args.rows), reference=args.reference, cross_class=args.cross_class):
        print(json.dumps(r))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .report import format_table, markdown_report, tidy

    rows = load_rows(args.rows)
    ref = args.reference or None
    if args.format == "markdown":
        text = markdown_report(rows, reference=ref, cross_class=args.cross_class)
    else:
        text = format_table(tidy(rows, reference=ref, cross_class=args.cross_class), fmt=args.format)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .plots import draw

    kwargs: dict = {}
    if args.alpha is not None:
        kwargs["alpha"] = args.alpha
    if args.figure in ("information-plane", "width-vs-n"):
        if args.reference:
            kwargs["reference"] = args.reference
    if args.figure in ("information-plane", "width-vs-n", "sequence-widths") and args.law:
        kwargs["law"] = args.law
    if args.figure == "information-plane" and args.kind:
        kwargs["kind"] = args.kind
    if args.figure == "binary-coverage" and args.n:
        kwargs["n"] = args.n
    draw(load_rows(args.rows), args.figure, out=args.out, **kwargs)
    print(f"wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from .plots import FIGURES

    p = argparse.ArgumentParser(prog=_PROG, description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="registered methods")
    pl.add_argument("--kind", choices=["interval", "sequence"])
    pl.add_argument("--assumes")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(fn=_cmd_list)

    pw = sub.add_parser("laws", help="registered laws")
    pw.add_argument("--satisfies")
    pw.set_defaults(fn=_cmd_laws)

    pr = sub.add_parser("run", help="run a benchmark")
    pr.add_argument("--methods", nargs="*", help="default: every available method of --kind; a named method "
                                                 "that is unavailable stops the run")
    pr.add_argument("--laws", nargs="*", help="default: every law (or those of --satisfies)")
    pr.add_argument("--satisfies", help="with no --laws, the laws satisfying this assumption")
    pr.add_argument("--kind", choices=["interval", "sequence"], default="interval")
    pr.add_argument("--n", nargs="*", type=int, default=[100])
    pr.add_argument("--alpha", nargs="*", type=float, default=[0.05])
    pr.add_argument("--reps", type=int, default=1000)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--horizon", type=int)
    pr.add_argument("--t-min", type=int, default=1)
    pr.add_argument("--references", nargs="*", help="methods every row gets a paired width ratio against")
    pr.add_argument("--reference", help="method whose width is the ratio denominator in the printed summary")
    pr.add_argument("--cross-class", action="store_true",
                    help="report ratios across guarantee classes or knowledge tiers, labeled")
    pr.add_argument("--sampling", choices=["independent", "prefix"], default="independent")
    pr.add_argument("--path-length", type=int, help="path length for --sampling prefix (default: max n)")
    pr.add_argument("--jobs", type=int, default=1, help="worker processes, one thread each")
    pr.add_argument("--plugin", nargs="*", help="modules to import first (they register methods or laws)")
    pr.add_argument("--out", help="write JSON-lines rows here")
    pr.add_argument("--verbose", action="store_true")
    pr.set_defaults(fn=_cmd_run)

    ps = sub.add_parser("summarize", help="summarize a JSON-lines rows file")
    ps.add_argument("rows")
    ps.add_argument("--reference")
    ps.add_argument("--cross-class", action="store_true")
    ps.set_defaults(fn=_cmd_summarize)

    pt = sub.add_parser("report", help="tables ranked within each guarantee class and knowledge tier")
    pt.add_argument("rows")
    pt.add_argument("--reference", nargs="*", help="references in order of preference")
    pt.add_argument("--cross-class", action="store_true")
    pt.add_argument("--format", choices=["markdown", "csv", "json"], default="markdown")
    pt.add_argument("--out")
    pt.set_defaults(fn=_cmd_report)

    pp = sub.add_parser("plot", help="draw a figure from a JSON-lines rows file (needs matplotlib)")
    pp.add_argument("rows")
    pp.add_argument("--figure", required=True, choices=list(FIGURES))
    pp.add_argument("--out", required=True, help="output file; the suffix sets the format (.pdf, .png, .svg)")
    pp.add_argument("--reference", nargs="*", help="references in order of preference (default: the run's)")
    pp.add_argument("--law", nargs="*", help="laws to show (default: all)")
    pp.add_argument("--alpha", type=float, help="level to show (default: 0.05 if present)")
    pp.add_argument("--kind", choices=["interval", "sequence"], help="for the information plane")
    pp.add_argument("--n", nargs="*", type=int, help="sample sizes, for binary coverage")
    pp.set_defaults(fn=_cmd_plot)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())

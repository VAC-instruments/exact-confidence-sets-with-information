"""Tables from benchmark rows, split so that no ranking crosses a guarantee or a tier.

:func:`tidy` turns rows into one flat record per cell: what the method is
(guarantee class, knowledge tier, source of its code), what it achieved
(coverage, the nats it was granted, demanded and left unspent, its width), and
its width relative to a reference on the same data. :func:`tables` groups the
records by kind, guarantee class and knowledge tier and ranks widths only inside
one group and one cell. :func:`markdown_report` prints the groups, and
:func:`budget_table` the nat-scale columns alone.

Two rules hold throughout.

* A width ratio is reported only between methods of one guarantee class and one
  knowledge tier, unless the caller asks for ``cross_class=True``; then it is
  reported with a label naming the classes or tiers it crosses.
* A control (guarantee ``"none"``) is shown and never ranked, and a valid-class
  row whose coverage interval lies below the nominal level carries a flag. The
  flag is uncorrected across cells: a lead, not a verdict.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Iterable, Sequence
from typing import Any

from .metrics import NATS_KEYS, nats_measurements
from .registry import GUARANTEE_CLASSES, KINDS, KNOWLEDGE_TIERS, guarantee_class

__all__ = [
    "BUDGET_COLUMNS",
    "TABLE_COLUMNS",
    "budget_table",
    "cell_key",
    "format_table",
    "markdown_report",
    "rank",
    "relation",
    "tables",
    "tidy",
]

#: Classes that promise coverage of at least 1 - alpha: at each fixed size, or at every size at once
#: (time-uniform).
VALID_CLASSES = ("fixed-n", "fixed-n|pilot", "time-uniform")

#: Columns of :func:`budget_table`.
BUDGET_COLUMNS = (
    "kind", "method", "law", "size", "alpha", "guarantee_class", "knowledge", "coverage",
    "granted_nats", "demanded_nats", "demanded_nats_lo95", "demanded_nats_hi95",
    "unspent_nats", "unspent_nats_lo95", "unspent_nats_hi95",
    "over_coverage_factor", "over_coverage_factor_lo95", "over_coverage_factor_hi95", "nats_bound",
)

#: Default columns of :func:`markdown_report`.
TABLE_COLUMNS = (
    "law", "size", "alpha", "rank", "method", "coverage", "unspent_nats", "unspent_nats_lo95",
    "unspent_nats_hi95", "width", "width_ratio", "width_ratio_se", "reference", "flags",
)


def _size(config: dict[str, Any]) -> int | None:
    return config.get("n", config.get("horizon"))


def cell_key(row: dict[str, Any]) -> tuple:
    """The cell a row belongs to: (kind, law, size, alpha, sampling, path length).

    Rows of one cell were computed on the same data, so their widths pair.
    """
    c = row["config"]
    kind = c["kind"]
    sampling = c.get("sampling") or ("path" if kind == "sequence" else "independent")
    return (kind, c["law"], _size(c), float(c["alpha"]), sampling, c.get("path_length"))


def _facts(row: dict[str, Any]) -> tuple[str, str]:
    desc = row.get("method") or {}
    gclass = desc.get("guarantee_class") or guarantee_class(
        desc.get("guarantee", "none"), bool(desc.get("conditional_on_pilot", False))
    )
    return gclass, desc.get("knowledge") or "nothing"


def relation(gclass: str, tier: str, ref_class: str, ref_tier: str) -> str:
    """How a row's (class, tier) relates to a reference's: ``""`` when they match.

    Examples
    --------
    >>> relation("asymptotic", "nothing", "fixed-n", "range")
    'cross-class (asymptotic vs fixed-n); cross-tier (nothing vs range)'
    """
    parts = []
    if gclass != ref_class:
        parts.append(f"cross-class ({gclass} vs {ref_class})")
    if tier != ref_tier:
        parts.append(f"cross-tier ({tier} vs {ref_tier})")
    return "; ".join(parts)


def _headline_width(row: dict[str, Any]) -> float | None:
    meas = row.get("measurements") or {}
    c = row["config"]
    if c["kind"] == "interval":
        return meas.get("mean_width")
    widths = meas.get("widths") or {}
    return (widths.get(str(c.get("horizon"))) or {}).get("mean_width")


def _pick_reference(
    gclass: str, tier: str, cell: dict[str, dict[str, Any]], refs: list[str], cross_class: bool
) -> tuple[str | None, str]:
    present = [name for name in refs if name in cell]
    if not present:
        return None, "no reference ran in this cell" if refs else ""
    for name in present:
        if _facts(cell[name]) == (gclass, tier):
            return name, ""
    first = present[0]
    rel = relation(gclass, tier, *_facts(cell[first]))
    if cross_class:
        return first, rel
    return None, f"refused: {rel}; pass cross_class=True to report it, labeled"


def _flags(rec: dict[str, Any], gclass: str, desc: dict[str, Any]) -> str:
    flags = []
    nominal = 1.0 - rec["alpha"]
    hi = rec.get("coverage_hi95")
    if gclass == "none":
        flags.append("control: no coverage guarantee; shown, never ranked")
    elif hi is not None and hi < nominal:
        if gclass in VALID_CLASSES:
            flags.append(
                f"coverage below nominal (95% upper bound {hi:.4f} < {nominal:g}; uncorrected across cells: "
                "a lead, not a verdict)"
            )
        else:
            flags.append(f"below nominal at this size (95% upper bound {hi:.4f}; the guarantee is {gclass})")
    if rec.get("frac_infinite"):
        flags.append(f"infinite sets in {rec['frac_infinite']:.1%} of replicates")
    if rec.get("ratio_frac_excluded"):
        flags.append(f"ratio leaves out {rec['ratio_frac_excluded']:.1%} of replicates")
    if desc.get("oracle"):
        flags.append("oracle: reads the true sigma or law")
    if desc.get("randomized"):
        flags.append("randomized set")
    status = desc.get("guarantee_status") or "proved-in-source"
    if status != "proved-in-source":
        flags.append(f"guarantee {status}")
    return "; ".join(flags)


def _record(
    row: dict[str, Any], cell: dict[str, dict[str, Any]], refs: list[str], cross_class: bool
) -> dict[str, Any]:
    c = row["config"]
    desc = row.get("method") or {}
    law = row.get("law") or {}
    meas = row.get("measurements") or {}
    raw = row.get("exit_status")
    status = raw if raw in ("ok", "skipped") else "failed"
    gclass, tier = _facts(row)
    rec: dict[str, Any] = {
        "status": status,
        "exit_reason": row.get("exit_reason") or ("" if status == "ok" else str(raw)),
        "kind": c["kind"],
        "method": c["method"],
        "label": desc.get("label") or c["method"],
        "law": c["law"],
        "law_mean": law.get("mean"),
        "law_satisfies": law.get("satisfies") or [],
        "size": _size(c),
        "alpha": float(c["alpha"]),
        "sampling": cell_key(row)[4],
        "path_length": c.get("path_length"),
        "reps": meas.get("reps", c.get("reps")),
        "guarantee": desc.get("guarantee"),
        "guarantee_class": gclass,
        "knowledge": tier,
        "guarantee_status": desc.get("guarantee_status"),
        "randomized": desc.get("randomized"),
        "oracle": desc.get("oracle"),
        "variant": desc.get("variant"),
        "variant_of": desc.get("variant_of"),
        "source": (desc.get("implementation") or "").split(":", 1)[0],
    }
    for key in ("coverage", "coverage_lo95", "coverage_hi95", "miscoverage", "width", "frac_infinite",
                *NATS_KEYS, "nats_note", "reference", "width_ratio", "width_ratio_se", "mean_of_ratios",
                "mean_of_ratios_se", "ratio_basis", "ratio_note", "ratio_frac_excluded", "flags", "rank"):
        rec[key] = None
    if status != "ok":
        rec["flags"] = ""
        return rec
    a = rec["alpha"]
    if c["kind"] == "interval":
        cov = meas.get("coverage")
        rec.update(coverage=cov, coverage_lo95=meas.get("coverage_lo95"), coverage_hi95=meas.get("coverage_hi95"),
                   miscoverage=None if cov is None else 1.0 - cov, frac_infinite=meas.get("frac_infinite"))
        covered = meas.get("covered")
    else:
        mis = meas.get("miscoverage")
        mlo, mhi = meas.get("miscoverage_lo95"), meas.get("miscoverage_hi95")
        rec.update(miscoverage=mis, coverage=None if mis is None else 1.0 - mis,
                   coverage_lo95=None if mhi is None else 1.0 - mhi,
                   coverage_hi95=None if mlo is None else 1.0 - mlo)
        last = (meas.get("widths") or {}).get(str(c.get("horizon"))) or {}
        rec["frac_infinite"] = last.get("frac_infinite")
        covered = None if meas.get("paths_missed") is None else meas["reps"] - meas["paths_missed"]
    rec["width"] = _headline_width(row)
    if "unspent_nats_lo95" in meas:
        rec.update({k: meas.get(k) for k in NATS_KEYS})
        rec["nats_note"] = meas.get("nats_note")
    elif covered is not None and meas.get("reps"):
        # rows written before the nat-scale columns: price them from the counts
        nm = nats_measurements(int(covered), int(meas["reps"]), a)
        rec.update({k: nm.get(k) for k in NATS_KEYS})
        rec["nats_note"] = nm.get("nats_note")
    ref, note = _pick_reference(gclass, tier, cell, refs, cross_class)
    rec["reference"] = ref
    rec["ratio_note"] = note
    if ref is not None:
        paired = (meas.get("width_ratio") or {}).get(f"vs:{ref}")
        if paired and paired.get("ratio_of_means") is not None:
            rec.update(width_ratio=paired["ratio_of_means"], width_ratio_se=paired.get("ratio_of_means_se"),
                       mean_of_ratios=paired.get("mean_of_ratios"),
                       mean_of_ratios_se=paired.get("mean_of_ratios_se"), ratio_basis="paired",
                       ratio_frac_excluded=paired.get("frac_excluded"))
        else:
            rw = _headline_width(cell[ref])
            w = rec["width"]
            if w is not None and rw:
                rec.update(width_ratio=w / rw, ratio_basis="unpaired: ratio of the two rows' mean widths")
    rec["flags"] = _flags(rec, gclass, desc)
    return rec


def tidy(
    rows: Iterable[dict[str, Any]],
    *,
    reference: str | Sequence[str] | None = None,
    cross_class: bool = False,
) -> list[dict[str, Any]]:
    """One flat record per row, in the order given.

    Parameters
    ----------
    rows : iterable of dict
        Rows from :func:`conf_fiber.bench.run` or :func:`conf_fiber.bench.load_rows`.
    reference : str or sequence of str, optional
        The method (or methods, in order of preference) widths are divided by.
        Each record uses the first listed reference that ran in its cell with
        the same guarantee class and knowledge tier.
    cross_class : bool
        When no listed reference shares the record's class and tier, use the
        first one in the cell anyway and name what it crosses in
        ``ratio_note``. By default the ratio is refused (``None``) and
        ``ratio_note`` says why.

    Returns
    -------
    list of dict
        Columns: ``status``, ``exit_reason``, ``kind``, ``method``, ``label``,
        ``law``, ``law_mean``, ``law_satisfies``, ``size``, ``alpha``,
        ``sampling``, ``reps``, ``guarantee``, ``guarantee_class``,
        ``knowledge``, ``guarantee_status``, ``randomized``, ``oracle``,
        ``variant``, ``variant_of``, ``source``, ``coverage`` (for a sequence:
        time-uniform coverage) with its 95% bounds, ``miscoverage``,
        ``width`` (for a sequence: at the horizon), ``frac_infinite``, the
        nat-scale columns (granted, demanded, unspent, over-coverage factor,
        each with 95% bounds, and ``nats_bound``), ``reference``,
        ``width_ratio`` (ratio of mean widths), ``width_ratio_se``,
        ``mean_of_ratios``, ``ratio_basis``, ``ratio_note``, ``flags`` and
        ``rank`` (filled by :func:`rank`).
    """
    rows = list(rows)
    refs = [reference] if isinstance(reference, str) else list(reference or ())
    cells: dict[tuple, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r.get("exit_status") == "ok":
            cells.setdefault(cell_key(r), {})[r["config"]["method"]] = r
    return [_record(r, cells.get(cell_key(r), {}), refs, cross_class) for r in rows]


def _rank_key(rec: dict[str, Any]) -> tuple:
    return (rec["kind"], rec["guarantee_class"], rec["knowledge"], rec["law"], rec["size"], rec["alpha"],
            rec["sampling"], rec["path_length"])


def rank(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank widths (1 = narrowest) within one kind, guarantee class, knowledge tier and cell.

    Controls, failed rows and rows without a finite width get ``rank = None``.
    Ties share the smaller rank. Returns the same records, updated in place.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for rec in records:
        rec["rank"] = None
        w = rec.get("width")
        if rec["status"] == "ok" and rec["guarantee_class"] != "none" and w is not None and math.isfinite(w):
            groups.setdefault(_rank_key(rec), []).append(rec)
    for members in groups.values():
        members.sort(key=lambda r: r["width"])
        prev, prev_rank = None, 0
        for i, rec in enumerate(members, start=1):
            rec["rank"] = prev_rank if rec["width"] == prev else i
            prev, prev_rank = rec["width"], rec["rank"]
    return records


def _group_order(key: tuple) -> tuple:
    kind, gclass, tier = key
    return (KINDS.index(kind) if kind in KINDS else 99,
            GUARANTEE_CLASSES.index(gclass) if gclass in GUARANTEE_CLASSES else 99,
            KNOWLEDGE_TIERS.index(tier) if tier in KNOWLEDGE_TIERS else 99, key)


def tables(
    rows: Iterable[dict[str, Any]],
    *,
    reference: str | Sequence[str] | None = None,
    cross_class: bool = False,
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Ranked records grouped by (kind, guarantee class, knowledge tier).

    Groups come in a fixed order (intervals before sequences, classes and tiers
    in their vocabulary order). Inside a group, records are sorted by law, size,
    level and rank. Failed and skipped rows are left out; see :func:`markdown_report`.
    """
    recs = rank([r for r in tidy(rows, reference=reference, cross_class=cross_class) if r["status"] == "ok"])
    out: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in recs:
        out.setdefault((rec["kind"], rec["guarantee_class"], rec["knowledge"]), []).append(rec)
    for members in out.values():
        members.sort(key=lambda r: (r["law"], r["size"] or 0, r["alpha"],
                                    r["rank"] if r["rank"] is not None else math.inf, r["method"]))
    return {k: out[k] for k in sorted(out, key=_group_order)}


def budget_table(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The nat-scale columns of every scored row: granted, demanded and unspent nats, with 95% bounds."""
    return [{k: rec[k] for k in BUDGET_COLUMNS} for rec in tidy(rows) if rec["status"] == "ok"]


def _fmt(v: Any, fmt: str) -> str:
    if v is None:
        return "" if fmt == "csv" else "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    return str(v)


def format_table(
    records: Sequence[dict[str, Any]], columns: Sequence[str] | None = None, fmt: str = "markdown"
) -> str:
    """Render records as a Markdown table, CSV or JSON lines."""
    if fmt not in ("markdown", "csv", "json"):
        msg = f"fmt must be 'markdown', 'csv' or 'json'; got {fmt!r}."
        raise ValueError(msg)
    cols = list(columns) if columns is not None else (list(records[0]) if records else [])
    if fmt == "json":
        return "\n".join(json.dumps({c: r.get(c) for c in cols}) for r in records)
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(cols)
        for r in records:
            writer.writerow([_fmt(r.get(c), "csv") for c in cols])
        return buf.getvalue()
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in records:
        cells = [_fmt(r.get(c), "markdown").replace("|", "/") for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


_KIND_TITLE = {"interval": "Fixed-n intervals", "sequence": "Confidence sequences"}


def markdown_report(
    rows: Iterable[dict[str, Any]],
    *,
    reference: str | Sequence[str] | None = None,
    cross_class: bool = False,
    columns: Sequence[str] = TABLE_COLUMNS,
) -> str:
    """The benchmark as Markdown: one ranked table per kind, guarantee class and knowledge tier."""
    rows = list(rows)
    groups = tables(rows, reference=reference, cross_class=cross_class)
    out = [
        "# Benchmark tables",
        "",
        "Widths are ranked only within one guarantee class, one knowledge tier and one cell (law, size, "
        "level). `unspent_nats` is log(alpha / miscoverage): positive when a set over-covers, negative "
        "when it under-covers; its bounds carry the 95% Wilson interval on coverage. For sequences, "
        "coverage and miscoverage are time-uniform and widths are read at the horizon.",
    ]
    for (kind, gclass, tier), recs in groups.items():
        out += ["", f"## {_KIND_TITLE.get(kind, kind)}: guarantee class {gclass}, knowledge tier {tier}", ""]
        out.append(format_table(recs, columns))
    bad = [r for r in tidy(rows) if r["status"] != "ok"]
    if bad:
        out += ["", "## Cells not scored", ""]
        out.append(format_table(bad, ("status", "method", "law", "size", "alpha", "exit_reason")))
    return "\n".join(out) + "\n"

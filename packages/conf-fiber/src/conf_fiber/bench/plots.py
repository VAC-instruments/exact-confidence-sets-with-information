"""Figures that place many confidence sets on one information scale.

Each function takes benchmark rows (from :func:`conf_fiber.bench.run` or
:func:`conf_fiber.bench.load_rows`) and returns a matplotlib ``Figure``; pass
``out=`` to save it as well. matplotlib is imported only when a figure is drawn
(the ``plot`` extra). The figures are built on ``Figure`` objects rather than
on pyplot's global state, so they draw the same in a script, a notebook or a
server.

* :func:`information_plane`: the unspent budget in nats against the width
  relative to one reference on the same data. One point per method, color =
  knowledge tier, marker = guarantee class, one panel per sample size (and law).
* :func:`width_vs_n`: the width ratio against the sample size, one panel per
  knowledge tier and guarantee class, each against its own reference.
* :func:`binary_coverage`: coverage against the Bernoulli mean, with the
  nominal line, on an axis spaced by the nats a coverage level demands.
* :func:`sequence_widths`: widths of confidence sequences at their
  checkpoints, each line annotated with its time-uniform miscoverage in nats.

A method registered with :func:`conf_fiber.bench.register` and run with
:func:`conf_fiber.bench.run` appears on every figure with no further step.

Colors are the Okabe-Ito palette, which stays distinguishable under the common
color-vision deficiencies; markers repeat the guarantee class, so a figure
also reads in grayscale. Text is at least 8 pt at the saved size, and a row of
three panels is about 6.5 inches wide.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .registry import GUARANTEE_CLASSES, KNOWLEDGE_TIERS
from .report import tidy

__all__ = [
    "CLASS_MARKERS",
    "FIGURES",
    "TIER_COLORS",
    "binary_coverage",
    "draw",
    "information_plane",
    "sequence_widths",
    "width_vs_n",
]

#: Figure names accepted by :func:`draw` and the ``plot`` command.
FIGURES = ("information-plane", "width-vs-n", "binary-coverage", "sequence-widths")

#: Okabe-Ito colors, one per knowledge tier.
TIER_COLORS = {
    "nothing": "#0072B2",
    "range": "#E69F00",
    "proxy": "#009E73",
    "moment": "#CC79A7",
    "variance": "#D55E00",
    "law": "#000000",
}

#: One marker per guarantee class.
CLASS_MARKERS = {
    "fixed-n": "o",
    "fixed-n|pilot": "s",
    "asymptotic": "^",
    "time-uniform": "D",
    "time-uniform-asymptotic": "v",
    "none": "X",
}

_CYCLE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000")
_LINESTYLES = ("-", "--", "-.", ":")
_PANEL_W, _PANEL_H = 1.95, 2.2
_FONT = 8.0
_RC = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "0.9",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "savefig.dpi": 200,
}
_PKG = __name__.split(".")[0]


# ── shared pieces ──────────────────────────────────────────────────────────
def _mpl() -> Any:
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        msg = f"the benchmark figures need matplotlib: pip install '{_PKG}[plot]'"
        raise ImportError(msg) from exc
    return matplotlib


def _new_figure(n_panels: int, *, ncols_max: int = 3, sharey: bool = True, extra_h: float = 1.0) -> tuple:
    from matplotlib.figure import Figure

    ncols = min(ncols_max, max(1, n_panels))
    nrows = math.ceil(n_panels / ncols)
    fig = Figure(figsize=(_PANEL_W * ncols + 0.75, _PANEL_H * nrows + extra_h), layout="constrained")
    grid = fig.subplots(nrows, ncols, squeeze=False, sharey=sharey)
    axes = grid.ravel().tolist()
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    return fig, axes[:n_panels], ncols, nrows


def _label_axes(axes: list[Any], ncols: int, xlabel: str, ylabel: str) -> None:
    for k, ax in enumerate(axes):
        if k + ncols >= len(axes):
            ax.set_xlabel(xlabel)
        if k % ncols == 0:
            ax.set_ylabel(ylabel)


def _save(fig: Any, out: str | Path | None) -> None:
    if out is not None:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")


def _choose_alpha(recs: list[dict[str, Any]], alpha: float | None) -> float:
    alphas = sorted({r["alpha"] for r in recs})
    if alpha is None:
        return 0.05 if any(abs(a - 0.05) < 1e-12 for a in alphas) else alphas[0]
    if not any(abs(a - alpha) < 1e-12 for a in alphas):
        msg = f"no rows at alpha={alpha:g}; the rows have {alphas}."
        raise ValueError(msg)
    return float(alpha)


def _records(
    rows: list[dict[str, Any]], *, kind: str, alpha: float | None, law: str | Sequence[str] | None,
    reference: str | Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    recs = [r for r in tidy(rows, reference=reference, cross_class=True) if r["status"] == "ok" and r["kind"] == kind]
    if not recs:
        msg = f"no scored {kind} rows to plot."
        raise ValueError(msg)
    a = _choose_alpha(recs, alpha)
    recs = [r for r in recs if abs(r["alpha"] - a) < 1e-12]
    if law is not None:
        wanted = {law} if isinstance(law, str) else set(law)
        recs = [r for r in recs if r["law"] in wanted]
        if not recs:
            msg = f"no {kind} rows on {sorted(wanted)} at alpha={a:g}."
            raise ValueError(msg)
    return recs, a


def _declared_references(rows: list[dict[str, Any]], kind: str) -> list[str]:
    counts: Counter[str] = Counter()
    for r in rows:
        if r.get("exit_status") == "ok" and r["config"]["kind"] == kind:
            counts.update(k[3:] for k in ((r.get("measurements") or {}).get("width_ratio") or {}))
    return [name for name, _ in counts.most_common()]


def _references(rows: list[dict[str, Any]], kind: str, reference: str | Sequence[str] | None) -> list[str]:
    if reference is None:
        refs = _declared_references(rows, kind)
        if not refs:
            msg = ("these rows declare no reference: run the benchmark with references=[...], "
                   "or pass reference= the name of a method in the rows.")
            raise ValueError(msg)
        return refs
    return [reference] if isinstance(reference, str) else list(reference)


def _label_of(rows: list[dict[str, Any]], method: str) -> str:
    for r in rows:
        if r["config"]["method"] == method:
            return (r.get("method") or {}).get("label") or method
    return method


def _order(recs: list[dict[str, Any]]) -> list[str]:
    first: dict[str, dict[str, Any]] = {}
    for r in recs:
        first.setdefault(r["method"], r)

    def key(name: str) -> tuple:
        r = first[name]
        return (GUARANTEE_CLASSES.index(r["guarantee_class"]) if r["guarantee_class"] in GUARANTEE_CLASSES else 99,
                KNOWLEDGE_TIERS.index(r["knowledge"]) if r["knowledge"] in KNOWLEDGE_TIERS else 99, r["label"])

    return sorted(first, key=key)


def _style_of(i: int) -> tuple[str, str]:
    return _CYCLE[i % len(_CYCLE)], _LINESTYLES[(i // len(_CYCLE)) % len(_LINESTYLES)]


_RATIO_TICKS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0,
                3.0, 5.0, 7.0, 10.0, 20.0, 50.0, 100.0)


def _ratio_axis(ax: Any, values: list[float]) -> None:
    """A log axis for width ratios, ticked at round values inside the data's range."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    pos = [v for v in values if v and v > 0]
    if not pos:
        return
    lo, hi = min(pos + [1.0]), max(pos + [1.0])
    pad = max(1.04, (hi / lo) ** 0.06)
    # extend to the round values just outside the data, so ticks bracket every point
    below = max((t for t in _RATIO_TICKS if t <= lo), default=lo)
    above = min((t for t in _RATIO_TICKS if t >= hi), default=hi)
    y0 = min(lo / pad, below / 1.02) if lo / below < 1.5 else lo / pad
    y1 = max(hi * pad, above * 1.02) if above / hi < 1.5 else hi * pad
    ax.set_yscale("log")
    ax.set_ylim(y0, y1)
    inside = [t for t in _RATIO_TICKS if y0 <= t <= y1]
    gap = math.log(y1 / y0) / 6.0
    kept = [1.0] if 1.0 in inside else inside[:1]
    for t in (below, above, *sorted(inside, key=lambda t: abs(math.log(t)))):
        if t in inside and all(abs(math.log(t / k)) >= gap for k in kept):
            kept.append(t)
    ax.yaxis.set_major_locator(FixedLocator(sorted(kept)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _size_ticks(ax: Any, sizes: list[float]) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.set_xscale("log")
    if len(sizes) <= 8:
        ax.xaxis.set_major_locator(FixedLocator(sorted(sizes)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _method_handles(
    recs: list[dict[str, Any]], names: list[str], *, numbered: bool = False, facts: bool = True
) -> list[Any]:
    from matplotlib.lines import Line2D

    first = {}
    for r in recs:
        first.setdefault(r["method"], r)
    handles = []
    for i, name in enumerate(names):
        r = first[name]
        marker = CLASS_MARKERS.get(r["guarantee_class"], "o")
        if numbered:
            handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=5,
                                  color=TIER_COLORS.get(r["knowledge"], "#777777"), label=f"{i + 1}  {r['label']}"))
        else:
            colour, ls = _style_of(i)
            tier = "" if r["knowledge"] == "nothing" else f", tier {r['knowledge']}"
            text = f"{r['label']} ({r['guarantee_class']}{tier})" if facts else r["label"]
            handles.append(Line2D([], [], color=colour, linestyle=ls, marker=marker, markersize=5, label=text))
    return handles


def _bottom_legend(fig: Any, handles: list[Any], n_rows_of_panels: int, top: float = 0.0) -> None:
    """Put ``handles`` below the panels and make the figure tall enough to hold them and ``top`` inches above."""
    ncol = _ncol([h.get_label() for h in handles], fig.get_figwidth()) if handles else 1
    rows = math.ceil(len(handles) / ncol)
    fig.set_figheight(_PANEL_H * n_rows_of_panels + 0.85 + 0.19 * rows + top)
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False)


def _ncol(labels: list[str], width_in: float) -> int:
    longest = max((len(s) for s in labels), default=10)
    per = 0.058 * longest + 0.45  # inches per legend column at 8 pt
    return max(1, min(len(labels), 8, int(width_in // per)))


def _place_numbers(fig: Any, ax: Any, points: list[tuple[float, float, str]]) -> None:
    """Write short labels beside points, moving each to the first offset that does not overlap one already placed.

    The figure must have been laid out (``fig.draw_without_rendering()``) after its last size change.
    """
    scale = fig.dpi / 72.0
    w_char, h = 0.62 * _FONT * scale, 1.15 * _FONT * scale
    placed: list[tuple[float, float, float, float]] = []
    offsets = ((4, 3), (4, -11), (-6, 3), (-6, -11), (6, -4), (-8, -4), (0, 8), (0, -15))
    for x, y, text in sorted(points, key=lambda p: (-p[1], p[0])):
        px, py = ax.transData.transform((x, y))
        w = w_char * len(text)
        choice = offsets[0]
        for dx, dy in offsets:
            x0 = px + dx * scale - (w if dx < 0 else 0)
            y0 = py + dy * scale
            box = (x0, y0, x0 + w, y0 + h)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                choice = (dx, dy)
                placed.append(box)
                break
        else:
            x0 = px + choice[0] * scale
            placed.append((x0, py + choice[1] * scale, x0 + w, py + choice[1] * scale + h))
        ax.annotate(text, (x, y), xytext=choice, textcoords="offset points", fontsize=_FONT, color="0.15",
                    ha="right" if choice[0] < 0 else "left", va="bottom", annotation_clip=False, in_layout=False)


# ── (a) the information plane ──────────────────────────────────────────────
def _plane_x(r: dict[str, Any]) -> float | None:
    return r["unspent_nats"] if r["unspent_nats"] is not None else r["unspent_nats_lo95"]


def information_plane(
    rows: Iterable[dict[str, Any]],
    *,
    reference: str | Sequence[str] | None = None,
    kind: str | None = None,
    alpha: float | None = None,
    law: str | Sequence[str] | None = None,
    number_points: bool = True,
    out: str | Path | None = None,
) -> Any:
    """Unspent nats against relative width: where each method sits on the information scale.

    Parameters
    ----------
    rows : iterable of dict
        Benchmark rows.
    reference : str or sequence of str, optional
        The method every width is divided by, on the same data. With a list,
        the first one that ran in the rows. Default: the reference most rows
        declared at run time (``run(references=...)``).
    kind : {"interval", "sequence"}, optional
        Default: intervals if the rows have any. For sequences the width is
        read at the horizon and the nats come from time-uniform miscoverage.
    alpha : float, optional
        The level to show; default 0.05 if present, else the smallest.
    law : str or sequence of str, optional
        Laws to show; default all, each with its own panels.
    number_points : bool
        Number each point; the key below the panels names the methods.
    out : path, optional
        Save the figure here.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per (law, sample size). x is the unspent budget
        ``log(alpha / m)`` at realized miscoverage ``m``, with its 95% interval:
        right of the dashed line the set over-covers, left of it it
        under-covers. An open marker with an arrow is a method that never
        missed, placed at its 95% lower bound. y is the mean width over the
        reference's mean width on the same replicates, with a 95% paired
        interval. Color is the knowledge tier and marker the guarantee class,
        so a point compared across classes or tiers is labeled by both.
    """
    rows = list(rows)
    if kind is None:
        kind = "interval" if any(r["config"]["kind"] == "interval" for r in rows) else "sequence"
    ran = {r["config"]["method"] for r in rows if r.get("exit_status") == "ok"}
    ref = next((x for x in _references(rows, kind, reference) if x in ran), None)
    if ref is None:
        msg = f"none of the references {_references(rows, kind, reference)} ran in these rows."
        raise ValueError(msg)
    recs, a = _records(rows, kind=kind, alpha=alpha, law=law, reference=ref)
    recs = [r for r in recs if r["width_ratio"] is not None and _plane_x(r) is not None]
    if not recs:
        msg = "no row has both a width ratio and a nat-scale position; check the reference."
        raise ValueError(msg)
    panels = sorted({(r["law"], r["size"]) for r in recs})
    one_law = len({p[0] for p in panels}) == 1
    names = _order(recs)
    number = {name: i + 1 for i, name in enumerate(names)}
    size_name = "T" if kind == "sequence" else "n"
    mpl = _mpl()
    with mpl.rc_context(_RC):
        from matplotlib.lines import Line2D

        fig, axes, ncols, nrows = _new_figure(len(panels))
        xs = [_plane_x(r) for r in recs]
        span = max(1.0, max(xs + [0.0]) - min(xs + [0.0]))
        arrow = 0.1 * span
        for ax, (lw, size) in zip(axes, panels, strict=True):
            sub = [r for r in recs if r["law"] == lw and r["size"] == size]
            ax.axvline(0.0, color="0.4", linestyle="--", linewidth=0.8, zorder=1)
            ax.axhline(1.0, color="0.4", linestyle=":", linewidth=0.9, zorder=1)
            ends = []
            for r in sub:
                colour = TIER_COLORS.get(r["knowledge"], "#777777")
                marker = CLASS_MARKERS.get(r["guarantee_class"], "o")
                bounded = r["unspent_nats"] is not None
                x, y = _plane_x(r), r["width_ratio"]
                lo, hi = r["unspent_nats_lo95"], r["unspent_nats_hi95"]
                xerr = [[x - lo if (bounded and lo is not None) else 0.0],
                        [hi - x if (bounded and hi is not None) else 0.0]]
                yerr = 1.96 * r["width_ratio_se"] if r["width_ratio_se"] else 0.0
                ax.errorbar([x], [y], xerr=xerr, yerr=yerr, fmt="none", ecolor=colour, elinewidth=0.8,
                            alpha=0.6, zorder=2)
                ax.plot([x], [y], marker=marker, linestyle="none", color=colour, markersize=6,
                        markerfacecolor=colour if bounded else "white", markeredgecolor=colour,
                        markeredgewidth=1.2, zorder=3)
                ends.append((lo if (bounded and lo is not None) else x,
                             (hi if hi is not None else x) if bounded else x + arrow))
                if not bounded:
                    ax.annotate("", xy=(x + arrow, y), xytext=(x, y), zorder=3, annotation_clip=False,
                                arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 0.9, "shrinkA": 4,
                                            "shrinkB": 0, "mutation_scale": 8})
            lo_x = min([0.0] + [e[0] for e in ends])
            hi_x = max([0.0] + [e[1] for e in ends])
            pad = 0.12 * max(1.0, hi_x - lo_x)
            ax.set_xlim(lo_x - pad, hi_x + pad)
            ax.set_title(f"{size_name} = {size}" if one_law else f"{lw}\n{size_name} = {size}")
        _ratio_axis(axes[0], [r["width_ratio"] for r in recs])
        where = f" at t = {size_name}" if kind == "sequence" else ""
        _label_axes(axes, ncols, f"unspent nats at α = {a:g}\n(left of 0: under-covers)",
                    f"width ÷ width of\n{_label_of(rows, ref)}{where}")
        enc = [Line2D([], [], marker="o", linestyle="none", color=TIER_COLORS.get(t, "#777777"), markersize=6,
                      label=f"{t}") for t in KNOWLEDGE_TIERS if any(r["knowledge"] == t for r in recs)]
        enc += [Line2D([], [], marker=CLASS_MARKERS.get(g, "o"), linestyle="none", color="0.35", markersize=6,
                       label=g) for g in GUARANTEE_CLASSES if any(r["guarantee_class"] == g for r in recs)]
        enc_ncol = _ncol([h.get_label() for h in enc], fig.get_figwidth())
        fig.legend(handles=enc, loc="outside upper center", ncol=enc_ncol, frameon=False,
                   title="color: knowledge tier · marker: guarantee class", title_fontsize=8)
        key = _method_handles(recs, names, numbered=True) if number_points else []
        if any(r["unspent_nats"] is None for r in recs):
            key.append(Line2D([], [], marker="o", linestyle="none", color="0.35", markerfacecolor="white",
                              markersize=6, label="open, arrow: no miss (95% lower bound)"))
        _bottom_legend(fig, key, nrows, top=0.2 + 0.19 * math.ceil(len(enc) / enc_ncol))
        if number_points:
            fig.draw_without_rendering()
            for ax, (lw, size) in zip(axes, panels, strict=True):
                sub = [r for r in recs if r["law"] == lw and r["size"] == size]
                _place_numbers(fig, ax, [(_plane_x(r), r["width_ratio"], str(number[r["method"]])) for r in sub])
        _save(fig, out)
    return fig


# ── (b) width ratio against n ──────────────────────────────────────────────
def width_vs_n(
    rows: Iterable[dict[str, Any]],
    *,
    reference: str | Sequence[str] | None = None,
    alpha: float | None = None,
    law: str | Sequence[str] | None = None,
    out: str | Path | None = None,
) -> Any:
    """Width relative to a reference on the same data, against the sample size, by tier and class.

    Parameters
    ----------
    rows, alpha, law, out
        As for :func:`information_plane`.
    reference : str or sequence of str, optional
        References in order of preference. Each panel (one knowledge tier and
        one guarantee class) uses the first that shares its tier and class,
        else the first that ran, and its title names it, with the class or
        tier it crosses. Default: the references declared at run time.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per (law, knowledge tier, guarantee class); one line per
        method, with a 95% paired interval at each n.
    """
    rows = list(rows)
    refs = _references(rows, "interval", reference)
    recs, a = _records(rows, kind="interval", alpha=alpha, law=law, reference=refs)
    recs = [r for r in recs if r["width_ratio"] is not None]
    if not recs:
        msg = "no row has a width ratio against the references."
        raise ValueError(msg)
    laws = sorted({r["law"] for r in recs})
    panels = [(lw, t, g) for lw in laws for t in KNOWLEDGE_TIERS for g in GUARANTEE_CLASSES
              if any(r["law"] == lw and r["knowledge"] == t and r["guarantee_class"] == g for r in recs)]
    names = _order(recs)
    sizes = sorted({r["size"] for r in recs})
    mpl = _mpl()
    with mpl.rc_context(_RC):
        fig, axes, ncols, nrows = _new_figure(len(panels))
        for ax, (lw, tier, gclass) in zip(axes, panels, strict=True):
            sub = [r for r in recs if r["law"] == lw and r["knowledge"] == tier and r["guarantee_class"] == gclass]
            ax.axhline(1.0, color="0.4", linestyle=":", linewidth=0.9)
            for i, name in enumerate(names):
                pts = sorted((r for r in sub if r["method"] == name), key=lambda r: r["size"])
                if not pts:
                    continue
                colour, ls = _style_of(i)
                ax.errorbar([r["size"] for r in pts], [r["width_ratio"] for r in pts],
                            yerr=[1.96 * (r["width_ratio_se"] or 0.0) for r in pts], color=colour, linestyle=ls,
                            marker=CLASS_MARKERS.get(gclass, "o"), markersize=4.5, capsize=0)
            _size_ticks(ax, sizes)
            used = sorted({r["reference"] for r in sub})
            cross = sorted({part.split(" (")[0] for r in sub for part in (r["ratio_note"] or "").split("; ") if part})
            title = f"{gclass}, tier {tier}\n÷ {', '.join(_label_of(rows, x) for x in used)}"
            ax.set_title(title + (f" ({', '.join(cross)})" if cross else "") + ("" if len(laws) == 1 else f"\n{lw}"))
        _ratio_axis(axes[0], [r["width_ratio"] for r in recs])
        _label_axes(axes, ncols, "sample size n", f"width ÷ reference\n(α = {a:g})")
        _bottom_legend(fig, _method_handles(recs, names, facts=False), nrows)
        _save(fig, out)
    return fig


# ── (c) binary coverage against p ──────────────────────────────────────────
def _nats_scale(ax: Any, values: list[float]) -> None:
    """Space a coverage axis by ``log(1/(1 - c))``, the nats a coverage ``c`` demands, labeled in coverage."""
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    def forward(c):
        return -np.log1p(-np.clip(np.asarray(c, dtype=float), 0.0, 1.0 - 1e-12))

    def inverse(y):
        return -np.expm1(-np.asarray(y, dtype=float))

    ax.set_yscale("function", functions=(forward, inverse))
    vals = [v for v in values if v is not None]
    y_lo, y_hi = float(forward(min(vals))), float(forward(max(vals)))
    pad = 0.06 * max(y_hi - y_lo, 0.5)
    ax.set_ylim(float(inverse(max(0.0, y_lo - pad))), float(inverse(y_hi + pad)))
    lo_c, hi_c = ax.get_ylim()
    ticks = [t for t in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999)
             if lo_c <= t <= hi_c]
    gap = (y_hi - y_lo + 2 * pad) / 7.0
    kept: list[float] = []
    for t in sorted(ticks, key=lambda t: abs(float(forward(t)) - float(forward(0.95)))):
        if all(abs(float(forward(t)) - float(forward(k))) >= gap for k in kept):
            kept.append(t)
    ax.yaxis.set_major_locator(FixedLocator(sorted(kept)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def binary_coverage(
    rows: Iterable[dict[str, Any]],
    *,
    alpha: float | None = None,
    n: int | Sequence[int] | None = None,
    methods: Sequence[str] | None = None,
    out: str | Path | None = None,
) -> Any:
    """Coverage of fixed-n intervals on binary laws, against the true mean ``p``.

    Parameters
    ----------
    rows : iterable of dict
        Benchmark rows; the laws that satisfy ``"binary"`` are used.
    alpha : float, optional
        Default 0.05 if present, else the smallest.
    n : int or sequence of int, optional
        Sample sizes to show, one panel each; default all.
    methods : sequence of str, optional
        Methods to show; default all.
    out : path, optional

    Returns
    -------
    matplotlib.figure.Figure
        Coverage with its 95% Wilson interval at each p, one line per method,
        and the nominal level 1 - alpha as a dashed line. The coverage axis is
        spaced by ``log(1/(1 - coverage))``, the nats a coverage level demands,
        so the region near 1 is legible; its labels are coverage values. A
        method that never missed is an open marker at its 95% lower bound.
    """
    rows = list(rows)
    recs, a = _records(rows, kind="interval", alpha=alpha, law=None)
    recs = [r for r in recs if "binary" in r["law_satisfies"] and r["law_mean"] is not None
            and r["coverage"] is not None]
    if methods is not None:
        recs = [r for r in recs if r["method"] in set(methods)]
    if n is not None:
        sizes_wanted = {int(n)} if isinstance(n, int) else {int(v) for v in n}
        recs = [r for r in recs if r["size"] in sizes_wanted]
    if not recs:
        msg = "no interval rows on binary laws to plot."
        raise ValueError(msg)
    sizes = sorted({r["size"] for r in recs})
    names = _order(recs)
    ps = sorted({r["law_mean"] for r in recs})
    mpl = _mpl()
    with mpl.rc_context(_RC):
        from matplotlib.lines import Line2D

        fig, axes, ncols, nrows = _new_figure(len(sizes))
        shown = []
        for ax, size in zip(axes, sizes, strict=True):
            ax.axhline(1.0 - a, color="0.25", linestyle="--", linewidth=1.0)
            for i, name in enumerate(names):
                pts = sorted((r for r in recs if r["method"] == name and r["size"] == size),
                             key=lambda r: r["law_mean"])
                if not pts:
                    continue
                colour, ls = _style_of(i)
                marker = CLASS_MARKERS.get(pts[0]["guarantee_class"], "o")
                ys, lows, highs, open_ = [], [], [], []
                for r in pts:
                    full = r["coverage"] >= 1.0
                    y = r["coverage_lo95"] if full else r["coverage"]
                    ys.append(y)
                    lows.append(0.0 if full else y - (r["coverage_lo95"] if r["coverage_lo95"] is not None else y))
                    highs.append(0.0 if full else (r["coverage_hi95"] if r["coverage_hi95"] is not None else y) - y)
                    open_.append(full)
                xs = [r["law_mean"] for r in pts]
                shown.extend(ys)
                shown.extend(y + h for y, h in zip(ys, highs, strict=True))
                ax.errorbar(xs, ys, yerr=[lows, highs], color=colour, linestyle=ls, linewidth=1.0, fmt="none",
                            elinewidth=0.9)
                ax.plot(xs, ys, color=colour, linestyle=ls, linewidth=1.0)
                for x, y, o in zip(xs, ys, open_, strict=True):
                    ax.plot([x], [y], marker=marker, color=colour, markersize=4.5, linestyle="none",
                            markerfacecolor="white" if o else colour)
            if ps[0] > 0 and ps[-1] / ps[0] > 10:
                _size_ticks(ax, ps)
            ax.set_title(f"n = {size}")
        _nats_scale(axes[0], shown + [1.0 - a])
        _label_axes(axes, ncols, "Bernoulli p (true mean)", "coverage, spaced\nby nats demanded")
        handles = _method_handles(recs, names)
        handles.append(Line2D([], [], color="0.25", linestyle="--", label=f"nominal level 1 − α = {1 - a:g}"))
        if any(r["coverage"] >= 1.0 for r in recs):
            handles.append(Line2D([], [], marker="o", linestyle="none", color="0.35", markerfacecolor="white",
                                  markersize=5, label="open: no miss observed (95% lower bound)"))
        _bottom_legend(fig, handles, nrows)
        _save(fig, out)
    return fig


# ── (d) confidence-sequence widths at checkpoints ──────────────────────────
def _spread(values: list[float], gap: float) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    prev = -math.inf
    for i in order:
        placed[i] = max(values[i], prev + gap)
        prev = placed[i]
    return placed


def sequence_widths(
    rows: Iterable[dict[str, Any]],
    *,
    alpha: float | None = None,
    law: str | Sequence[str] | None = None,
    out: str | Path | None = None,
) -> Any:
    """Mean width of each confidence sequence at its checkpoints, with its miscoverage in nats.

    Parameters
    ----------
    rows : iterable of dict
        Benchmark rows; sequence rows are used.
    alpha : float, optional
        Default 0.05 if present, else the smallest.
    law : str or sequence of str, optional
        Laws to show, one panel each; default all.
    out : path, optional

    Returns
    -------
    matplotlib.figure.Figure
        One line per method on log-log axes. The text at the end of each line
        is the unspent budget ``log(alpha / m)`` of its time-uniform miscoverage
        ``m``; ``>=`` marks a method that never missed (a 95% lower bound).
    """
    rows = list(rows)
    recs, a = _records(rows, kind="sequence", alpha=alpha, law=law)
    raw = {(r["config"]["method"], r["config"]["law"]): r for r in rows
           if r.get("exit_status") == "ok" and r["config"]["kind"] == "sequence"
           and abs(float(r["config"]["alpha"]) - a) < 1e-12}
    laws = sorted({r["law"] for r in recs})
    names = _order(recs)
    mpl = _mpl()
    with mpl.rc_context(_RC):
        from matplotlib.lines import Line2D

        fig, axes, ncols, nrows = _new_figure(len(laws), ncols_max=2, sharey=False)
        for ax, lw in zip(axes, laws, strict=True):
            ends = []
            t_max = 1
            for i, name in enumerate(names):
                rec = next((r for r in recs if r["method"] == name and r["law"] == lw), None)
                row = raw.get((name, lw))
                if rec is None or row is None:
                    continue
                widths = row["measurements"].get("widths") or {}
                pts = sorted((int(t), v.get("mean_width")) for t, v in widths.items()
                             if v.get("mean_width") is not None and math.isfinite(v["mean_width"])
                             and v["mean_width"] > 0)
                if not pts:
                    continue
                colour, ls = _style_of(i)
                ts, ws = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(ts, ws, color=colour, linestyle=ls, marker=CLASS_MARKERS.get(rec["guarantee_class"], "o"),
                        markersize=4)
                t_max = max(t_max, ts[-1])
                if rec["unspent_nats"] is not None:
                    text = f"{rec['unspent_nats']:+.2f}"
                elif rec["unspent_nats_lo95"] is not None:
                    text = f"≥{rec['unspent_nats_lo95']:.2f}"
                else:
                    text = "—"
                ends.append((ts[-1], ws[-1], text, colour))
            ax.set_xscale("log")
            ax.set_yscale("log")
            if ends:
                logs = [math.log10(e[1]) for e in ends]
                lo, hi = ax.get_ylim()
                gap = 0.085 * (math.log10(hi) - math.log10(lo) or 1.0)
                for (t_end, _, text, colour), ly in zip(ends, _spread(logs, gap), strict=True):
                    ax.annotate(text, (t_end, 10**ly), xytext=(5, 0), textcoords="offset points", fontsize=_FONT,
                                color=colour, va="center", annotation_clip=False)
                ax.set_xlim(right=t_max * 8)
            ax.set_title(lw)
        _label_axes(axes, ncols, "time t (observations)", "mean width at t (data units)")
        handles = _method_handles(recs, names)
        handles.append(Line2D([], [], linestyle="none", label=f"numbers: unspent nats at α = {a:g}, from "
                                                              "time-uniform miscoverage (≥: no miss observed)"))
        _bottom_legend(fig, handles, nrows)
        _save(fig, out)
    return fig


def draw(rows: Iterable[dict[str, Any]], figure: str, *, out: str | Path | None = None, **kwargs: Any) -> Any:
    """Draw one of :data:`FIGURES` by name (the ``plot`` command's entry point)."""
    fns = {
        "information-plane": information_plane,
        "width-vs-n": width_vs_n,
        "binary-coverage": binary_coverage,
        "sequence-widths": sequence_widths,
    }
    if figure not in fns:
        msg = f"figure must be one of {FIGURES}; got {figure!r}."
        raise ValueError(msg)
    return fns[figure](rows, out=out, **kwargs)

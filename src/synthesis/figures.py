from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.analyses.plots import plot_scene_hbars
from src.analyses.situations.families import ALL_FAMILIES, FAMILY_LABELS, PROBE_SCENES, group_of
from src.evaluation.visual import ERROR_KW, MODE_COLORS, MODE_LABELS, STYLE, save
from src.synthesis import data
from src.synthesis.metrics import Score, metric_label, normalised_curves, parse_metric, score, tau_grid
from src.synthesis.spec import Spec, SpecError

PALETTE = ["#DD8452", "#4C72B0", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]
SHORT = {"small_maps": "small", "big_maps": "big"}
LEGEND_TOP = {"bars": 0.9, "ablation": 0.84, "curves": 0.88, "specialization": 0.88}


def per_maps(value, maps: str):
    return value.get(maps) if isinstance(value, dict) else value


def figure_maps(spec: Spec, figure: dict) -> list[str]:
    maps = figure.get("maps", spec.maps)
    return [maps] if isinstance(maps, str) else list(maps)


def color(figure: dict, key: str) -> str:
    return figure.get("colors", {}).get(key, MODE_COLORS.get(key, "0.5"))


def label(spec: Spec, figure: dict, name: str) -> str:
    return figure.get("labels", {}).get(name, spec.labels[name])


def bar(ax: plt.Axes, x: float, value: Score, width: float, **kw) -> None:
    if np.isnan(value.mean):
        return
    if not np.isnan(value.std):
        yerr = value.std
    elif not np.isnan(value.ci_low):
        yerr = [[value.mean - value.ci_low], [value.ci_high - value.mean]]
    else:
        yerr = None
    ax.bar(x, value.mean, width, yerr=yerr, error_kw=ERROR_KW, **kw)


def finish(fig: plt.Figure, ax: plt.Axes, figure: dict, maps: str, handles: list, path: Path) -> None:
    for axis in ("x", "y"):
        lim = per_maps(figure.get(f"{axis}lim"), maps)
        if lim is not None:
            getattr(ax, f"set_{axis}lim")(*lim)
    legend = figure.get("legend", {})
    top = 1.0
    if legend.get("show", True) and handles:
        fig.legend(handles=handles, loc="upper center", ncol=legend.get("ncol", len(handles)),
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
        top = legend.get("top", LEGEND_TOP.get(figure["kind"], 0.88))
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, path)


def output_path(out: Path, figure: dict, maps: str, several: bool) -> Path:
    return out / (f"{figure['name']}_{SHORT[maps]}" if several else figure["name"])


def reference_line(ax: plt.Axes, spec: Spec, figure: dict, maps: str, metric: tuple) -> list:
    name = figure.get("reference")
    if not name:
        return []
    value = score(name, maps, "baseline", *metric)
    ax.axhline(value.mean, color="0.35", lw=1, ls="--")
    return [Line2D([], [], color="0.35", lw=1, ls="--", label=label(spec, figure, name))]


def bars(spec: Spec, figure: dict, out: Path) -> list[Path]:
    metric = parse_metric(figure["metric"])
    order = figure.get("order", [e.name for e in spec.experiments])
    rl = [spec.experiment(name) for name in order]
    chosen = figure.get("baselines", True)
    baselines = spec.baselines if chosen is True else [spec.experiment(n) for n in chosen] if chosen else []
    width = figure.get("width", 0.38)
    maps_list = figure_maps(spec, figure)
    paths = []
    for maps in maps_list:
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=figure.get("size", (3.6, 2.8)))
            for i, e in enumerate(rl):
                for k, mode in enumerate(spec.modes):
                    bar(ax, i + (k - (len(spec.modes) - 1) / 2) * width, score(e.name, maps, mode, *metric), width,
                        color=color(figure, mode))
            for i, b in enumerate(baselines, start=len(rl)):
                bar(ax, i, score(b.name, maps, "baseline", *metric), len(spec.modes) * width,
                    color=color(figure, "baseline"))
            if rl and baselines:
                ax.axvline(len(rl) - 0.5, color="0.6", lw=0.8, ls=":")
            names = [*(e.name for e in rl), *(b.name for b in baselines)]
            ax.set_xticks(np.arange(len(names)), [label(spec, figure, n) for n in names], rotation=45, ha="right")
            ax.set_xlim(-0.6, len(names) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(figure.get("ylabel", metric_label(*metric)))
            modes = [*spec.modes, *(["baseline"] if baselines else [])]
            handles = [Patch(color=color(figure, m), label=MODE_LABELS[m]) for m in modes]
            handles += reference_line(ax, spec, figure, maps, metric)
            path = output_path(out, figure, maps, len(maps_list) > 1)
            finish(fig, ax, figure, maps, handles, path)
            paths.append(path)
    return paths


def factor_values(spec: Spec, factor: str, given: dict | None) -> list[str]:
    values = list(dict.fromkeys(str(e.params.get(factor)) for e in spec.experiments))
    if given:
        missing = set(values) - {str(k) for k in given}
        if missing:
            raise SpecError(f"labels de {factor} : il manque {', '.join(sorted(missing))}")
        values = [str(k) for k in given]
    return values


def ablation(spec: Spec, figure: dict, out: Path) -> list[Path]:
    metric = parse_metric(figure["metric"])
    group_labels = {str(k): v for k, v in (figure.get("group_labels") or {}).items()}
    shade_labels = {str(k): v for k, v in (figure.get("shade_labels") or {}).items()}
    groups = factor_values(spec, figure["groups"], group_labels)
    shades = factor_values(spec, figure["shade"], shade_labels)
    cells = {}
    for e in spec.experiments:
        key = str(e.params.get(figure["groups"])), str(e.params.get(figure["shade"]))
        if key in cells:
            raise SpecError(f"ablation : {cells[key]} et {e.name} ont les mêmes {figure['groups']} et {figure['shade']}")
        cells[key] = e.name
    width = figure.get("width", 0.2)
    alphas = np.linspace(0.45, 1.0, len(shades))
    n_bars = len(spec.modes) * len(shades)
    maps_list = figure_maps(spec, figure)
    paths = []
    for maps in maps_list:
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=figure.get("size", (3.4, 2.6)))
            for i, g in enumerate(groups):
                for k, mode in enumerate(spec.modes):
                    for j, s in enumerate(shades):
                        if (g, s) not in cells:
                            continue
                        pos = i + (k * len(shades) + j - (n_bars - 1) / 2) * width
                        bar(ax, pos, score(cells[g, s], maps, mode, *metric), width * 0.92, color=color(figure, mode),
                            alpha=alphas[j], lw=0)
            ax.set_xticks(range(len(groups)), [group_labels.get(g, f"{figure['groups']} = {g}") for g in groups])
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(figure.get("ylabel", metric_label(*metric)))
            handles = [Patch(color=color(figure, m), alpha=a, lw=0,
                             label=f"{MODE_LABELS[m]}{shade_labels.get(s, f', {figure['shade']} = {s}')}")
                       for m in spec.modes for a, s in zip(alphas, shades)]
            handles += reference_line(ax, spec, figure, maps, metric)
            path = output_path(out, figure, maps, len(maps_list) > 1)
            finish(fig, ax, {**figure, "legend": {"ncol": 3, **figure.get("legend", {})}}, maps, handles, path)
            paths.append(path)
    return paths


def default_series(spec: Spec) -> list[dict]:
    series = [{"experiment": e.name, "mode": m} for e in spec.experiments for m in spec.modes]
    return series + [{"experiment": b.name, "mode": "baseline"} for b in spec.baselines]


def curves(spec: Spec, figure: dict, out: Path) -> list[Path]:
    tau_max = figure.get("tau_max", 8)
    tau = tau_grid(tau_max)
    series = figure.get("series") or default_series(spec)
    maps_list = figure_maps(spec, figure)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(maps_list), figsize=figure.get("size", (6.9, 2.6)), sharey=True, squeeze=False)
        for ax, maps, letter in zip(axes[0], maps_list, "abcdef"):
            for i, s in enumerate(series):
                spec.experiment(s["experiment"])
                c = normalised_curves(s["experiment"], tau_max)[maps, s["mode"]]
                mean = c.mean(0)
                line_color = s.get("color", PALETTE[i % len(PALETTE)])
                if len(c) > 1:
                    std = c.std(0, ddof=1)
                    ax.fill_between(tau, mean - std, mean + std, color=line_color, alpha=0.2, lw=0)
                default = label(spec, figure, s["experiment"])
                if s["mode"] != "baseline":
                    default += f" ({MODE_LABELS[s['mode']].lower()})"
                ax.plot(tau, mean, color=line_color, ls=s.get("linestyle", "-"), lw=1.6,
                        label=s.get("label", default) if letter == "a" else None)
            if figure.get("marker_at") is not None:
                ax.axvline(figure["marker_at"], color="0.6", lw=0.8, ls=":")
            ax.set_xlim(*per_maps(figure.get("xlim"), maps) or (0, tau_max))
            ax.set_ylim(*per_maps(figure.get("ylim"), maps) or (0, 100))
            ax.set_xlabel(figure.get("xlabel", r"Steps / $T^*$"))
            if maps in figure.get("panel_titles", {}):
                ax.set_title(figure["panel_titles"][maps])
            elif len(maps_list) > 1:
                ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
        axes[0][0].set_ylabel(figure.get("ylabel", "Coverage (%)"))
        legend = figure.get("legend", {})
        top = 1.0
        if legend.get("show", True):
            fig.legend(loc="upper center", ncol=legend.get("ncol", len(series)), bbox_to_anchor=(0.5, 1.0),
                       handlelength=1.8)
            top = legend.get("top", LEGEND_TOP["curves"])
        fig.tight_layout(rect=(0, 0, 1, top))
        path = out / figure["name"]
        save(fig, path)
    return [path]


def specialization_families(spec: Spec, figure: dict, out: Path) -> list[Path]:
    """Sp par famille de scènes, une barre par expérience : solo/<name> et drones/<name>."""
    names = figure.get("order", [e.name for e in spec.experiments])
    tables = {n: data.specialization_families(n) for n in names}
    width = figure.get("width", 0.8) / len(names)
    paths = []
    for group in ("solo", "drones"):
        families = list(dict.fromkeys(f for t in tables.values() for f, row in t.items() if row["group"] == group))
        if not families:
            continue
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=figure.get("size", (max(3.4, 1.2 + 1.1 * len(families)), 2.6)))
            for i, name in enumerate(names):
                rows = [tables[name].get(f, {"between_drones": np.nan, "between_drones_std": np.nan}) for f in families]
                x = np.arange(len(families)) + (i - (len(names) - 1) / 2) * width
                ax.bar(x, [r["between_drones"] for r in rows], width * 0.92, lw=0, error_kw=ERROR_KW,
                       color=figure.get("colors", {}).get(name, PALETTE[i % len(PALETTE)]),
                       yerr=[0 if np.isnan(r["between_drones_std"]) else r["between_drones_std"] for r in rows],
                       label=label(spec, figure, name))
            n_scenes = {f: int(next(t[f]["n_scenes"] for t in tables.values() if f in t)) for f in families}
            ax.set_xticks(range(len(families)), [f"{FAMILY_LABELS.get(f, f)}\n({n_scenes[f]} scenes)" for f in families])
            ax.set_xlim(-0.6, len(families) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(figure.get("ylabel", "Total variation\nbetween drones"))
            (out / group).mkdir(exist_ok=True)
            path = out / group / figure["name"]
            handles, _ = ax.get_legend_handles_labels()
            finish(fig, ax, {**figure, "ylim": figure.get("ylim") or (0, 1)}, None, handles, path)
            paths.append(path)
    return paths


def specialization(spec: Spec, figure: dict, out: Path) -> list[Path]:
    """Une image <solo|drones>/<name>_<famille> par famille de scènes, une barre horizontale par expérience et par scène."""
    if figure.get("by", "scene") == "family":
        return specialization_families(spec, figure, out)
    names = figure.get("order", [e.name for e in spec.experiments])
    values = {n: data.specialization(n) for n in names}
    paths = []
    for family, scenes in ALL_FAMILIES.items():
        scenes = [s for s in scenes if all(s in v for v in values.values())]
        if not scenes:
            continue
        series = [{"label": label(spec, figure, n), "color": figure.get("colors", {}).get(n, PALETTE[i % len(PALETTE)]),
                   "mean": np.array([values[n][s]["between_drones"] for s in scenes]),
                   "std": np.array([values[n][s]["between_drones_std"] for s in scenes])} for i, n in enumerate(names)]
        (out / group_of(family)).mkdir(exist_ok=True)
        path = out / group_of(family) / f"{figure['name']}_{family}"
        plot_scene_hbars(path, {s: PROBE_SCENES[s] for s in scenes}, series,
                         figure.get("xlabel", "Total variation between drones"),
                         FAMILY_LABELS.get(family, family).replace("\n", " "))
        paths.append(path)
    return paths


def custom(spec: Spec, figure: dict, out: Path) -> list[Path]:
    script = spec.folder / "custom.py"
    if not script.exists():
        raise SpecError(f"figure {figure['name']} : {script} manque")
    module_spec = importlib.util.spec_from_file_location("synthesis_custom", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    function = getattr(module, figure["function"], None)
    if function is None:
        raise SpecError(f"figure {figure['name']} : {figure['function']} n'existe pas dans custom.py")
    return list(function(spec, figure, out))


KINDS = {"bars": bars, "ablation": ablation, "curves": curves, "specialization": specialization, "custom": custom}


def draw(spec: Spec, figure: dict, out: Path) -> list[Path]:
    return KINDS[figure["kind"]](spec, figure, out)

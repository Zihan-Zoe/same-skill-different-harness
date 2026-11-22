#!/usr/bin/env python3
"""Render the 64-cell Harness-extension Shapley mechanism map.

The visual grammar follows mechanism_map_full_v3: root-cause sectors occupy
the upper arc, intervention sectors occupy the lower arc, inner links encode
root-to-intervention relationships, and concentric heat tracks retain the
dimension-level values. Unlike the older action-level map, this figure uses
the standardized Shapley allocation from the complete
4 models x 4 skills x H0-H3 x Default factorial. It therefore has three
intervention nodes (Skill, Harness, Model) and no Budget node.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, PathPatch, Wedge
from matplotlib.path import Path as MplPath


REPO = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO / "iclr_paper/eval/20260920/root_cause_harness_extension_64/results.json"
DEFAULT_OUT = REPO / "iclr_paper/eval/20260920/root_cause_harness_extension_64/figures"

ROOT_ORDER = (
    "procedural",
    "reasoning_planning",
    "execution_tool",
    "state_grounding",
    "horizon_termination",
    "factual_knowledge_recall",
    "unjustified_abstention_calibration",
    "evaluation_answer_contract",
)
ROOT_LABELS = {
    "procedural": "Procedural",
    "reasoning_planning": "Reasoning",
    "execution_tool": "Execution / tool",
    "state_grounding": "State / grounding",
    "horizon_termination": "Horizon",
    "factual_knowledge_recall": "Factual / recall",
    "unjustified_abstention_calibration": "Abstention",
    "evaluation_answer_contract": "Answer contract",
}
PLAYERS = ("skill", "harness", "model")
PLAYER_LABELS = {"skill": "Skill", "harness": "Harness", "model": "Model"}
PLAYER_COLORS = {"skill": "#278778", "harness": "#D17A39", "model": "#2C6EAA"}

ROOT_COLOR = "#635078"
ROOT_FADED = "#B9B3C7"
POSITIVE = "#075A91"
NEGATIVE = "#B52132"
LOW_SUPPORT = "#C9CDD0"
TRACK_EMPTY = "#E7E9EB"
PLOT_BG = "#FAFBFC"
TRACK_CMAP = plt.get_cmap("RdBu")


def point(angle: float, radius: float) -> tuple[float, float]:
    radians = math.radians(angle)
    return radius * math.cos(radians), radius * math.sin(radians)


def geometry() -> dict[str, tuple[float, float]]:
    """Use the V3 three-sector composition with nine root subdivisions."""
    groups = (
        (ROOT_ORDER, 24.0, 164.0),
        (("skill",), 174.0, 228.0),
        (("harness",), 238.0, 292.0),
        (("model",), 302.0, 356.0),
    )
    result: dict[str, tuple[float, float]] = {}
    for names, start, end in groups:
        step = (end - start) / len(names)
        gap = 0.60 if len(names) > 1 else 0.75
        for index, name in enumerate(names):
            result[name] = (start + index * step + gap, start + (index + 1) * step - gap)
    return result


def midpoint(geom: dict[str, tuple[float, float]], node: str) -> float:
    first, last = geom[node]
    return (first + last) / 2.0


def add_segment(
    ax: plt.Axes,
    theta1: float,
    theta2: float,
    inner: float,
    outer: float,
    **kwargs: Any,
) -> None:
    ax.add_patch(Wedge((0, 0), outer, theta1, theta2, width=outer - inner, **kwargs))


def load_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["appendix_standardized_shapley"]
    by_root = {row["root"]: row for row in rows}
    if not set(ROOT_ORDER).issubset(by_root):
        raise ValueError(f"Missing required explicit roots: {sorted(set(ROOT_ORDER) - set(by_root))}")
    ordered = [by_root[root] for root in ROOT_ORDER]
    for row in ordered:
        if set(row["values"]) != set(PLAYERS):
            raise ValueError(f"Unexpected players for {row['root']}: {sorted(row['values'])}")
    audit = payload["audit"]
    if audit["missing_factorial_source_rows"] != 0 or audit["required_factorial_cells_per_source"] != 64:
        raise ValueError("The input is not the audited complete 64-cell Harness extension")
    return ordered, payload


def is_supported(row: dict[str, Any]) -> bool:
    return bool(row["values"]["skill"]["ci_interpretable"])


def draw_links(
    ax: plt.Axes,
    geom: dict[str, tuple[float, float]],
    rows: list[dict[str, Any]],
) -> int:
    supported_values = [
        abs(float(row["values"][player]["value_pp"]))
        for row in rows if is_supported(row) for player in PLAYERS
    ]
    scale = max(supported_values) if supported_values else 1.0
    drawn = 0
    for row in rows:
        root = row["root"]
        supported = is_supported(row)
        for player_index, player in enumerate(PLAYERS):
            cell = row["values"][player]
            value = float(cell["value_pp"])
            if abs(value) < 1e-12:
                continue
            offset = (player_index - 1) * 1.7
            source_angle = midpoint(geom, root) + offset
            target_angle = midpoint(geom, player) + offset
            source = point(source_angle, 0.748)
            target = point(target_angle, 0.748)
            controls = (point(source_angle, 0.29), point(target_angle, 0.29))
            path = MplPath(
                [source, *controls, target],
                [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
            )
            relative = min(abs(value) / scale, 1.0)
            width = 0.85 + 11.5 * math.sqrt(relative)
            if supported:
                color = POSITIVE if value > 0 else NEGATIVE
                alpha = 0.72
                linestyle = "-"
            else:
                color = LOW_SUPPORT
                alpha = 0.62
                linestyle = "--"
            ax.add_patch(
                PathPatch(
                    path,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=width,
                    alpha=alpha,
                    linestyle=linestyle,
                    capstyle="round",
                    zorder=3,
                )
            )
            drawn += 1
    return drawn


def draw_nodes_and_tracks(
    ax: plt.Axes,
    geom: dict[str, tuple[float, float]],
    rows: list[dict[str, Any]],
) -> float:
    by_root = {row["root"]: row for row in rows}
    max_failures = max(row["source_failures"] for row in rows)
    supported_values = [
        abs(float(row["values"][player]["value_pp"]))
        for row in rows if is_supported(row) for player in PLAYERS
    ]
    scale = max(supported_values) if supported_values else 1.0
    norm = mcolors.TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale)

    supported_rows = [row for row in rows if is_supported(row)]
    player_means = {
        player: sum(float(row["values"][player]["value_pp"]) for row in supported_rows) / len(supported_rows)
        for player in PLAYERS
    }
    mean_scale = max(abs(value) for value in player_means.values()) or 1.0

    for root in ROOT_ORDER:
        row = by_root[root]
        a, b = geom[root]
        supported = is_supported(row)
        add_segment(
            ax, a, b, 0.766, 0.810,
            facecolor=ROOT_COLOR if supported else ROOT_FADED,
            edgecolor="white", linewidth=0.65, zorder=8,
        )
        add_segment(ax, a, b, 0.828, 0.931, facecolor="#EFF2F4", edgecolor="white", linewidth=0.6, zorder=6)
        fraction = math.sqrt(row["source_failures"] / max_failures)
        add_segment(
            ax, a + 0.35, b - 0.35, 0.830, 0.830 + 0.099 * fraction,
            facecolor=ROOT_COLOR if supported else ROOT_FADED,
            edgecolor="none", alpha=0.92, zorder=7,
        )

    for player in PLAYERS:
        a, b = geom[player]
        add_segment(
            ax, a, b, 0.766, 0.810,
            facecolor=PLAYER_COLORS[player], edgecolor="white", linewidth=0.65, zorder=8,
        )
        add_segment(ax, a, b, 0.828, 0.931, facecolor="#EFF2F4", edgecolor="white", linewidth=0.6, zorder=6)
        baseline = 0.877
        effect = player_means[player]
        spread = 0.052 * min(abs(effect) / mean_scale, 1.0)
        low, high = ((baseline, baseline + spread) if effect >= 0 else (baseline - spread, baseline))
        if spread > 0:
            add_segment(
                ax, a + 0.75, b - 0.75, low, high,
                facecolor=POSITIVE if effect >= 0 else NEGATIVE,
                edgecolor="none", alpha=0.9, zorder=7,
            )
        ax.add_patch(Arc((0, 0), baseline * 2, baseline * 2, theta1=a + 0.45, theta2=b - 0.45,
                         color="#7D888F", linewidth=0.8, zorder=8))

    track_start = 0.969
    track_step = 0.038
    track_width = 0.030
    for track_index, player in enumerate(PLAYERS):
        inner = track_start + track_index * track_step
        outer = inner + track_width
        for root in ROOT_ORDER:
            row = by_root[root]
            a, b = geom[root]
            value = float(row["values"][player]["value_pp"])
            add_segment(
                ax, a, b, inner, outer,
                facecolor=TRACK_CMAP(norm(value)), edgecolor="white", linewidth=0.45,
                hatch="///" if not is_supported(row) else None, zorder=7,
            )
        for node in PLAYERS:
            a, b = geom[node]
            add_segment(ax, a, b, inner, outer, facecolor=TRACK_EMPTY,
                        edgecolor="white", linewidth=0.45, zorder=7)
    return scale


def draw_labels(ax: plt.Axes, geom: dict[str, tuple[float, float]]) -> None:
    for root_index, root in enumerate(ROOT_ORDER):
        angle = midpoint(geom, root)
        # Nine root sectors share the upper arc. Alternating radii preserves
        # the V3 tangential labels without overlapping adjacent long names.
        x, y = point(angle, 1.205 + 0.060 * (root_index % 2))
        ax.text(x, y, ROOT_LABELS[root], rotation=(angle % 180) - 90,
                rotation_mode="anchor", ha="center", va="center", fontsize=7.4,
                color="#1B2C35",
                fontweight="medium", zorder=12)
    for player in PLAYERS:
        angle = midpoint(geom, player)
        x, y = point(angle, 1.235)
        ax.text(x, y, PLAYER_LABELS[player], rotation=(angle % 180) - 90,
                rotation_mode="anchor", ha="center", va="center", fontsize=10.0,
                color=PLAYER_COLORS[player], fontweight="bold", zorder=12)
    x, y = point(94.0, 1.405)
    ax.text(x, y, "ROOT CAUSES", color=ROOT_COLOR, ha="center", va="center",
            fontsize=11.5, fontweight="bold", zorder=15)
    ax.text(0.02, -1.40, "INTERVENTIONS", color="#284A58", ha="center", va="center",
            fontsize=11.5, fontweight="bold", zorder=15)


def draw_legend(fig: plt.Figure, ax: plt.Axes, scale: float, drawn: int, rows: list[dict[str, Any]]) -> None:
    ax.text(1.47, 1.15, "HOW TO READ", fontsize=11.5, fontweight="bold",
            color="#19303A", ha="left", va="top")
    entries = [
        ("Inner links", "Root cause → intervention dimension"),
        ("Width", "√|standardized Shapley allocation|"),
        ("Root bars", "Source failures; square-root-scaled to largest root"),
        ("Effect bars", "Equal-root mean Shapley over supported roots"),
        ("Heat rings · inner→outer", "Skill · Harness · Model Shapley (pp)"),
        ("Source design", "4 Models × 4 Skills × H0–H3 × Default"),
    ]
    yy = 1.05
    for title, body in entries:
        ax.text(1.47, yy, title.upper(), fontsize=7.2, fontweight="bold", color="#596A73")
        ax.text(1.47, yy - 0.062, body, fontsize=8.3, color="#253841")
        yy -= 0.17

    handles = [
        Line2D([0], [0], color=POSITIVE, lw=5, alpha=0.78, label="Positive Shapley allocation"),
        Line2D([0], [0], color=NEGATIVE, lw=5, alpha=0.78, label="Negative Shapley allocation"),
        Line2D([0], [0], color=LOW_SUPPORT, lw=4, ls="--", label="Low support: failures or tasks < 20"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.45, 0.04),
              bbox_transform=ax.transData, frameon=False, fontsize=8.3,
              title="LINK VALUE", title_fontsize=7.5,
              labelspacing=1.0)

    sm = ScalarMappable(norm=mcolors.TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale), cmap=TRACK_CMAP)
    sm.set_array([])
    cax = fig.add_axes([0.79, 0.185, 0.17, 0.014])
    colorbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    colorbar.ax.tick_params(labelsize=7)
    colorbar.set_label("Standardized Shapley allocation (performance points)", fontsize=7.5)

    supported = sum(is_supported(row) for row in rows)
    ax.text(
        1.47, -0.91,
        f"Rendered links: {drawn}. Supported roots: {supported}/{len(rows)}.\n"
        "Hatched root tracks and gray dashed links are descriptive only.\n"
        "Unassigned-root records, Amazon, BigCode, H4, and Budget are excluded.",
        fontsize=8.0, color="#53636A", va="top", linespacing=1.45,
    )


def render(rows: list[dict[str, Any]], payload: dict[str, Any], output: Path) -> None:
    matplotlib.rcParams["svg.hashsalt"] = "paper1-harness64-shapley-v3"
    geom = geometry()
    fig, ax = plt.subplots(figsize=(16.3, 10.4), dpi=175)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")
    ax.set_xlim(-1.55, 2.58)
    ax.set_ylim(-1.49, 1.48)
    ax.axis("off")
    ax.add_patch(plt.Circle((0, 0), 0.745, color=PLOT_BG, zorder=0))
    drawn = draw_links(ax, geom, rows)
    scale = draw_nodes_and_tracks(ax, geom, rows)
    draw_labels(ax, geom)
    draw_legend(fig, ax, scale, drawn, rows)

    mapped_failures = sum(int(row["source_failures"]) for row in rows)
    fig.text(0.06, 0.965, "Explicit Root Cause–Intervention Shapley Map · 64-cell",
             fontsize=20, fontweight="bold", color="#17313B", ha="left")
    fig.text(0.06, 0.929,
             "H0-source Harness extension · standardized Skill / Harness / Model allocation",
             fontsize=11, color="#607078", ha="left")
    fig.text(0.06, 0.060,
             f"Explicit roots shown: {mapped_failures:,} of {payload['audit']['source_failures']:,} failed "
             "NoSkill + H0 + Default + repeat 1 executions; all 64 factorial cells observed.",
             fontsize=8.6, color="#58676E", ha="left")
    fig.text(0.06, 0.038,
             "Shapley allocates the full Skill × Harness × Model ensemble gain; it is not an isolated intervention effect "
             "or causal root-cause attribution.",
             fontsize=8.6, color="#58676E", ha="left")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if output.suffix == ".svg":
        output.write_text(
            "\n".join(line.rstrip() for line in output.read_text(encoding="utf-8").splitlines()) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows, payload = load_rows(args.input)
    for suffix in ("svg", "png"):
        render(rows, payload, args.out_dir / f"mechanism_map_shapley_64_v3.{suffix}")
    print(json.dumps({
        "input": str(args.input),
        "output_dir": str(args.out_dir),
        "source_failures": payload["audit"]["source_failures"],
        "links": sum(abs(float(row["values"][player]["value_pp"])) > 1e-12 for row in rows for player in PLAYERS),
    }, indent=2))


if __name__ == "__main__":
    main()

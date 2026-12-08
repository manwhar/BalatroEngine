"""Auto-detect the best-performing run, trace its full parent lineage, and plot the Gold Stake training trajectory.

Edit the configuration block at the top of this file to customize behavior, styling, or output path.
Run directly:
    python tools/plot_lineage_trajectory.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

# ==============================================================================
# USER CONFIGURATION (Edit parameters here)
# ==============================================================================

# Root directories
METRICS_ROOT = Path("training/metrics")
WEIGHTS_ROOT = Path("training/weights")

# Which run to plot:
#   None -> automatically pick the highest-scoring run across training/metrics & training/weights
#   str  -> force a specific run folder name (e.g. "rl_d512_pwin_v2")
TARGET_RUN: str | None = None

# How to rank runs when TARGET_RUN is None:
#   "auto"            -> rank by peak eval_greedy_win in metrics.csv (consistent across all runs), tie-break by gold_1500*.json
#   "eval_greedy_win" -> rank strictly by peak eval_greedy_win in metrics.csv
#   "gold_1500"       -> rank strictly by gold_1500*.json greedy_win (only considers runs with 1500g evals)
AUTO_SELECT_METRIC: str = "auto"

# Lineage & step-stitching behavior
TRUNCATE_PARENT_AT_BRANCH_CKPT: bool = True   # Slice parent runs at the exact `steps` of the checkpoint the child loaded
TRUNCATE_FINAL_AT_BEST: bool = False          # If True, stop the final run at best.pt instead of last logged step
MIN_RUN_STEPS: int = 10_000_000               # Ignore tiny/warmup/passthrough runs (e.g. 5M critic warmup, 0-step ExIt)

# Series & smoothing
EMA_ALPHA: float = 0.02                       # Smoothing factor for the fresh Gold Stake win% line
SHOW_RAW_FRESH: bool = True                   # Faint unsmoothed fresh win% trace behind the EMA
RAW_FRESH_ALPHA: float = 0.16                 # Opacity of raw fresh win% trace
SHOW_EVAL_LINE: bool = True                   # Red greedy eval curve with markers

# Plot layout & styling
TITLE: str | None = None                      # None -> auto-generated from lineage architectures
OUTPUT_PATH: Path = Path("training/metrics/lineage_trajectory.png")
FIGSIZE: tuple[float, float] = (16.5, 6.4)
DPI: int = 180
X_UNIT: str = "B"                             # "B" (Billions) or "M" (Millions)
Y_MAX: float | None = None                    # None -> auto-scale with headroom for stage labels

FRESH_COLOR: str = "#1d5fd6"
EVAL_COLOR: str = "#d62728"
BAND_COLOR: str = "#eef3fc"
DIVIDER_COLOR: str = "#94a3b8"
LABEL_COLOR: str = "#475569"

# Optional friendly labels for known runs (unlisted runs get an automatic clean label)
STAGE_LABELS: dict[str, str] = {
    "rl_rl_run1": "RL1\n(Baseline)",
    "rl_rl_run2": "RL2\n(Speedup)",
    "rl_rl_run3_p1": "RL3\n(Phase 1)",
    "rl_rl_run4_p2": "RL4\n(Phase 2)",
    "rl_phase3_pwin": "P3\n(P(win))",
    "rl_phase3_pwin_v2": "P3 v2\n(P(win))",
    "rl_phase3_pwin_rustmask": "RustMask\nv1",
    "rl_phase3_pwin_rustmask_v2": "RustMask\nv2",
    "rl_phase3_pwin_shop_v1": "Shop v1\n(d384)",
    "rl_phase3_pwin_shop_v2": "Shop v2\n(Cleanup)",
    "distill_d512_dagger_v1": "DAgger\n(d512)",
    "rl_d512_pwin_v1": "d512\nP(win) v1",
    "rl_d512_pwin_v2": "d512\nP(win) v2",
}

# ==============================================================================
# IMPLEMENTATION
# ==============================================================================


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _run_score(run_dir: Path, metric: str = "auto") -> tuple[float, str]:
    """Returns `(score, source_desc)` for ranking candidate runs."""
    name = run_dir.name
    w_dir = WEIGHTS_ROOT / name
    best_1500: tuple[float, str] | None = None
    if w_dir.exists():
        for jp in sorted(w_dir.glob("gold_1500*.json")):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                gw = _safe_float(data.get("greedy_win"))
                if gw is not None and (best_1500 is None or gw > best_1500[0]):
                    best_1500 = (gw, f"{jp.name}={gw:.2%}")
            except Exception:
                pass

    best_csv: tuple[float, str] | None = None
    csv_p = run_dir / "metrics.csv"
    if csv_p.exists():
        try:
            with csv_p.open(encoding="utf-8") as f:
                vals = [
                    v for r in csv.DictReader(f)
                    if (v := _safe_float(r.get("eval_greedy_win"))) is not None
                ]
            if vals:
                mx = max(vals)
                best_csv = (mx, f"eval_greedy_win={mx:.2%}")
        except Exception:
            pass

    if metric == "gold_1500":
        return best_1500 if best_1500 is not None else (-1.0, "none")
    if best_csv is not None:
        if best_1500 is not None and metric == "auto":
            return best_csv[0], f"{best_csv[1]}, {best_1500[1]}"
        return best_csv
    if metric == "auto" and best_1500 is not None:
        return best_1500
    return (-1.0, "none")


def find_best_run(metrics_root: Path, metric: str = "auto") -> tuple[str, str]:
    """Finds the best-performing run folder under `metrics_root`."""
    best_name = ""
    best_score = -1.0
    best_desc = ""
    for d in sorted(metrics_root.iterdir()):
        if not d.is_dir() or d.name.startswith(("__", ".")):
            continue
        if not (d / "metrics.csv").exists():
            continue
        score, desc = _run_score(d, metric=metric)
        if score > best_score:
            best_score = score
            best_name = d.name
            best_desc = desc
    if not best_name:
        raise RuntimeError(f"No valid runs with evaluation metrics found in {metrics_root}")
    return best_name, best_desc


def _resolve_weights_ref(weights_str: str) -> tuple[str, Path] | None:
    """Extracts `(parent_run_name, ckpt_path)` from a `config.json` weights path."""
    if not weights_str:
        return None
    p = Path(weights_str.replace("\\", "/"))
    parts = p.parts
    if "weights" in parts:
        idx = parts.index("weights")
        if idx + 1 < len(parts):
            run_name = parts[idx + 1]
            local_ckpt = WEIGHTS_ROOT / run_name / p.name
            return run_name, (local_ckpt if local_ckpt.exists() else p)
    if p.parent.name and (METRICS_ROOT / p.parent.name).exists():
        return p.parent.name, p
    return None


def _ckpt_steps(ckpt_path: Path) -> int | None:
    """Reads `state['steps']` from a `.pt` checkpoint without loading full GPU state."""
    if not ckpt_path.exists():
        return None
    try:
        import torch
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        st = payload.get("state", {})
        steps = st.get("steps")
        if steps is not None:
            return int(steps)
        # ExIt cycle-0 passthrough has cycle == 0 and no steps
        if st.get("cycle") == 0:
            return 0
    except Exception:
        return None
    return None


def _read_run_config(run_name: str) -> dict[str, Any]:
    cfg_p = METRICS_ROOT / run_name / "config.json"
    if not cfg_p.exists():
        return {}
    try:
        return json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def trace_lineage(target_run: str) -> list[dict[str, Any]]:
    """Traces `target_run` back through all parent runs via `config.json` weights pointers."""
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur_name: str | None = target_run
    branch_ckpt: Path | None = (WEIGHTS_ROOT / target_run / "best.pt") if TRUNCATE_FINAL_AT_BEST else None

    while cur_name and cur_name not in seen:
        seen.add(cur_name)
        cfg = _read_run_config(cur_name)
        max_steps = _ckpt_steps(branch_ckpt) if branch_ckpt is not None else None
        chain.append({
            "name": cur_name,
            "cfg": cfg,
            "max_steps": max_steps,
            "branch_ckpt": str(branch_ckpt) if branch_ckpt is not None else None,
        })
        parent_ref_str = (
            cfg.get("weights")
            or cfg.get("teacher_weights")
            or cfg.get("student_weights")
            or ""
        )
        ref = _resolve_weights_ref(parent_ref_str)
        if ref is None:
            break
        cur_name, branch_ckpt = ref

    chain.reverse()
    return chain


def _friendly_label(run_name: str, cfg: dict[str, Any]) -> str:
    if run_name in STAGE_LABELS:
        return STAGE_LABELS[run_name]
    short = run_name
    for prefix in ("rl_", "distill_", "exit_"):
        if short.startswith(prefix):
            short = short[len(prefix):]
            break
    short = short.replace("phase3_", "P3 ").replace("_", " ")
    preset = cfg.get("student_preset") or cfg.get("preset") or ""
    if preset and preset not in short and preset != "run95":
        return f"{short}\n({preset})"
    return short


def _arch_tag(cfg: dict[str, Any]) -> str:
    p = (cfg.get("student_preset") or cfg.get("preset") or "run95").lower()
    if p == "d512":
        return "d512x12"
    if p in ("run95", "d384"):
        return "d384x8"
    return p


def _load_run_series(run_info: dict[str, Any]) -> dict[str, Any] | None:
    """Loads `(steps, fresh_win, eval_steps, eval_win)` from a run's `metrics.csv`."""
    name = run_info["name"]
    csv_p = METRICS_ROOT / name / "metrics.csv"
    if not csv_p.exists():
        return None
    with csv_p.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        if "steps" not in cols:
            return None
        rows = list(reader)
    if not rows:
        return None

    max_steps = run_info.get("max_steps")
    if max_steps is not None and max_steps <= 0:
        return None

    # Choose best fresh Gold Stake column
    fresh_col = (
        "win_fresh_gold" if "win_fresh_gold" in cols
        else ("rollout_win" if "rollout_win" in cols else ("win_fresh" if "win_fresh" in cols else None))
    )

    steps_f: list[float] = []
    fresh_vals: list[float] = []
    eval_steps: list[float] = []
    eval_vals: list[float] = []
    last_step = 0.0

    for r in rows:
        st = _safe_float(r.get("steps"))
        if st is None:
            continue
        if max_steps is not None and st > float(max_steps):
            break
        last_step = st
        if fresh_col is not None:
            fv = _safe_float(r.get(fresh_col))
            if fv is not None:
                steps_f.append(st)
                fresh_vals.append(fv * 100.0)
        ev = _safe_float(r.get("eval_greedy_win"))
        if ev is not None:
            eval_steps.append(st)
            eval_vals.append(ev * 100.0)

    if last_step < MIN_RUN_STEPS:
        return None

    return {
        "name": name,
        "label": _friendly_label(name, run_info["cfg"]),
        "arch": _arch_tag(run_info["cfg"]),
        "span_steps": last_step,
        "fresh_steps": steps_f,
        "fresh_vals": fresh_vals,
        "eval_steps": eval_steps,
        "eval_vals": eval_vals,
        "eval_episodes": run_info["cfg"].get("eval_episodes"),
    }


def _ema(vals: list[float], alpha: float) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    cur = vals[0]
    for v in vals[1:]:
        cur = alpha * v + (1.0 - alpha) * cur
        out.append(cur)
    return out


def plot_lineage_trajectory() -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if TARGET_RUN is None:
        target_name, score_desc = find_best_run(METRICS_ROOT, metric=AUTO_SELECT_METRIC)
        print(f"[Lineage] Auto-selected best run: {target_name} ({score_desc})")
    else:
        target_name = TARGET_RUN
        _, score_desc = _run_score(METRICS_ROOT / target_name, metric=AUTO_SELECT_METRIC)
        print(f"[Lineage] Target run: {target_name} ({score_desc})")

    raw_chain = trace_lineage(target_name)
    stages: list[dict[str, Any]] = []
    for item in raw_chain:
        # Respect TRUNCATE_PARENT_AT_BRANCH_CKPT for non-final runs
        if not TRUNCATE_PARENT_AT_BRANCH_CKPT and item["name"] != target_name:
            item = {**item, "max_steps": None}
        loaded = _load_run_series(item)
        if loaded is not None:
            stages.append(loaded)

    if not stages:
        raise RuntimeError(f"No plottable stages found in lineage of {target_name}")

    print("[Lineage] Active chain:")
    unit_div = 1e9 if X_UNIT.upper() == "B" else 1e6
    unit_label = "Billions" if X_UNIT.upper() == "B" else "Millions"

    all_fresh_x: list[float] = []
    all_fresh_y: list[float] = []
    all_eval_x: list[float] = []
    all_eval_y: list[float] = []
    spans: list[tuple[float, float, str]] = []
    eval_eps_set: set[int] = set()

    offset = 0.0
    for s in stages:
        x0 = offset / unit_div
        x1 = (offset + s["span_steps"]) / unit_div
        spans.append((x0, x1, s["label"]))
        if s["eval_episodes"]:
            eval_eps_set.add(int(s["eval_episodes"]))
        print(
            f"  - {s['name']:28s}  {s['span_steps']/1e6:7.1f}M steps  "
            f"[{x0:.3f}{X_UNIT} -> {x1:.3f}{X_UNIT}]  "
            f"evals={len(s['eval_vals'])} (peak={max(s['eval_vals']):.2f}%)" if s["eval_vals"] else
            f"  - {s['name']:28s}  {s['span_steps']/1e6:7.1f}M steps  [{x0:.3f}{X_UNIT} -> {x1:.3f}{X_UNIT}]"
        )
        for sx, sy in zip(s["fresh_steps"], s["fresh_vals"]):
            all_fresh_x.append((offset + sx) / unit_div)
            all_fresh_y.append(sy)
        for ex, ey in zip(s["eval_steps"], s["eval_vals"]):
            all_eval_x.append((offset + ex) / unit_div)
            all_eval_y.append(ey)
        offset += s["span_steps"]

    fresh_ema = _ema(all_fresh_y, EMA_ALPHA)
    arches: list[str] = []
    for s in stages:
        if not arches or arches[-1] != s["arch"]:
            arches.append(s["arch"])
    arch_str = " -> ".join(arches)
    title_str = TITLE or f"Balatro Engine — Full Gold Stake Training Trajectory ({arch_str})"

    y_peak = max(all_eval_y + fresh_ema + [50.0])
    y_top = Y_MAX if Y_MAX is not None else max(71.0, y_peak + 9.0)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    # Alternating stage background bands, dividers, and non-overlapping top labels
    total_x = max(1e-9, offset / unit_div)
    last_label_mid = -1e9
    stagger_row = 0
    for idx, (x0, x1, label) in enumerate(spans):
        if idx % 2 == 1:
            ax.axvspan(x0, x1, color=BAND_COLOR, alpha=0.85, zorder=0)
        if idx > 0:
            ax.axvline(x0, color=DIVIDER_COLOR, linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
        mid = 0.5 * (x0 + x1)
        if (mid - last_label_mid) < 0.065 * total_x:
            stagger_row = (stagger_row + 1) % 2
        else:
            stagger_row = 0
        y_lbl = y_top * (0.972 if stagger_row == 0 else 0.905)
        last_label_mid = mid
        ax.text(
            mid,
            y_lbl,
            label,
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=LABEL_COLOR,
            zorder=5,
        )

    if SHOW_RAW_FRESH and all_fresh_x:
        ax.plot(all_fresh_x, all_fresh_y, color=FRESH_COLOR, linewidth=0.45, alpha=RAW_FRESH_ALPHA, zorder=2)
    if fresh_ema:
        ax.plot(
            all_fresh_x,
            fresh_ema,
            color=FRESH_COLOR,
            linewidth=1.9,
            label="Fresh Gold Stake Win% (EMA)",
            zorder=3,
        )
    if SHOW_EVAL_LINE and all_eval_x:
        eps_str = "/".join(f"{e}g" for e in sorted(eval_eps_set, reverse=True)) if eval_eps_set else "eval"
        ax.plot(
            all_eval_x,
            all_eval_y,
            color=EVAL_COLOR,
            linewidth=1.8,
            marker="o",
            markersize=3.2,
            label=f"Greedy Eval Win% ({eps_str})",
            zorder=4,
        )

    ax.set_xlim(0.0, offset / unit_div * 1.005)
    ax.set_ylim(0.0, y_top)
    ax.set_title(title_str, fontsize=12.5, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlabel(f"Cumulative Training Steps ({unit_label}, along active lineage)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.set_ylabel("Gold Stake Win Rate (%)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5, color="#cbd5e1", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.5)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=DPI)
    plt.close(fig)
    print(f"[Lineage] Saved trajectory graphic -> {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    plot_lineage_trajectory()

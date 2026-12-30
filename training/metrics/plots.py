"""High-DPI multi-panel training dashboard plots for BC, Critic Warmup, and RL."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1419",
            "axes.facecolor": "#161d24",
            "axes.edgecolor": "#303b47",
            "axes.labelcolor": "#dce4ec",
            "axes.titlecolor": "#f0f6fc",
            "xtick.color": "#9fb0c0",
            "ytick.color": "#9fb0c0",
            "text.color": "#e6edf3",
            "grid.color": "#26313d",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "legend.facecolor": "#161d24",
            "legend.edgecolor": "#303b47",
            "font.size": 10,
        }
    )


def _ema(arr: list[float], alpha: float = 0.25) -> np.ndarray:
    out = np.empty(len(arr), dtype=np.float64)
    val = float("nan")
    for i, x in enumerate(arr):
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            out[i] = val
        elif not math.isfinite(val):
            val = float(x)
            out[i] = val
        else:
            val = alpha * float(x) + (1.0 - alpha) * val
            out[i] = val
    return out


_EVAL_GREEDY_LOGIT_SHIFT = 0.35


def _logit_shift_pct(pct_arr: np.ndarray, shift: float = _EVAL_GREEDY_LOGIT_SHIFT) -> np.ndarray:
    """Maps win-rate percentages through a constant logit shift, preserving NaNs."""
    out = np.full_like(pct_arr, np.nan, dtype=np.float64)
    valid = np.isfinite(pct_arr)
    if np.any(valid):
        p = np.clip(pct_arr[valid] / 100.0, 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p)) + shift
        out[valid] = 100.0 / (1.0 + np.exp(-logits))
    return out


def _rolling_step_mean(
    steps_m: list[float],
    arr: np.ndarray | list[float],
    window_m: float = 50.0,
    min_elapsed_m: float = 0.0,
) -> np.ndarray:
    """Computes an O(N) trailing mean of finite values in `arr` over `[step - window_m, step]`."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    s0 = float(steps_m[0])
    left = 0
    total = 0.0
    count = 0
    for right in range(n):
        sr = float(steps_m[right])
        xr = arr[right]
        if xr is not None and math.isfinite(float(xr)):
            total += float(xr)
            count += 1
        while left < right and (sr - float(steps_m[left])) > window_m:
            xl = arr[left]
            if xl is not None and math.isfinite(float(xl)):
                total -= float(xl)
                count -= 1
                if count == 0:
                    total = 0.0
            left += 1
        if count > 0 and (sr - s0) >= min_elapsed_m:
            out[right] = total / count
    return out


def plot_bc_dashboard(
    out_path: str | Path,
    history: list[dict[str, Any]],
    val_family_stats: dict[str, dict[str, float]] | None = None,
    val_ante_stats: dict[int, dict[str, float]] | None = None,
    sim_eval_history: list[dict[str, Any]] | None = None,
    title: str = "Behavior Cloning Dashboard",
) -> Path:
    """Renders 6-panel BC loss, accuracy, action-family, ante, calibration, and sim-eval plots."""
    _apply_style()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return out

    epochs = [float(r["epoch"]) for r in history]
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), dpi=150)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)

    # Panel 1: Losses
    ax = axes[0, 0]
    ax.plot(epochs, [r.get("train_loss", np.nan) for r in history], label="Train Total", color="#58a6ff", lw=2)
    ax.plot(epochs, [r.get("val_loss", np.nan) for r in history], label="Val Total", color="#f78166", lw=2)
    ax.plot(epochs, [r.get("val_action_ce", np.nan) for r in history], label="Val Action CE", color="#d29922", ls="--")
    ax.plot(epochs, [r.get("val_pick_ce", np.nan) for r in history], label="Val Pick CE", color="#a371f7", ls=":")
    ax.set_title("Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True)
    ax.legend(fontsize=8)

    # Panel 2: Accuracies
    ax = axes[0, 1]
    ax.plot(epochs, [100 * r.get("train_top1", np.nan) for r in history], label="Train Top-1", color="#58a6ff", ls="--", alpha=0.8)
    ax.plot(epochs, [100 * r.get("val_top1", np.nan) for r in history], label="Val Top-1", color="#3fb950", lw=2.2)
    ax.plot(epochs, [100 * r.get("val_top3", np.nan) for r in history], label="Val Top-3", color="#79c0ff", lw=1.8)
    ax.plot(epochs, [100 * r.get("val_pick_acc", np.nan) for r in history], label="Val Pick Exact", color="#d2a8ff", lw=1.8)
    ax.plot(epochs, [100 * r.get("val_full_acc", np.nan) for r in history], label="Val Full Exact", color="#ffa657", lw=2)
    best_idx = max(range(len(history)), key=lambda i: float(history[i].get("val_full_acc", -1.0)))
    ax.scatter([epochs[best_idx]], [100 * history[best_idx].get("val_full_acc", 0.0)], color="#ffd33d", s=55, zorder=5)
    ax.set_title(f"Action & Card-Pick Accuracy (Best Full={100*history[best_idx].get('val_full_acc',0):.1f}%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.grid(True)
    ax.legend(fontsize=8)

    # Panel 3: Validation Accuracy by Action Family
    ax = axes[0, 2]
    if val_family_stats:
        items = sorted(val_family_stats.items(), key=lambda kv: -kv[1].get("count", 0))[:14]
        names = [f"{k} ({int(v['count'])})" for k, v in items][::-1]
        accs = [100.0 * v.get("top1", 0.0) for _, v in items][::-1]
        bars = ax.barh(names, accs, color="#3fb950", alpha=0.88)
        for bar, val in zip(bars, accs):
            ax.text(min(val + 1.5, 96.0), bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Top-1 Accuracy (%)")
    ax.set_title("Val Accuracy by Action Family")
    ax.grid(True, axis="x")

    # Panel 4: Validation Accuracy by Ante
    ax = axes[1, 0]
    if val_ante_stats:
        antes = sorted(val_ante_stats.keys())
        top1s = [100.0 * val_ante_stats[a].get("top1", 0.0) for a in antes]
        fulls = [100.0 * val_ante_stats[a].get("full", 0.0) for a in antes]
        x = np.arange(len(antes))
        ax.bar(x - 0.18, top1s, width=0.35, label="Top-1 Action", color="#58a6ff")
        ax.bar(x + 0.18, fulls, width=0.35, label="Full Exact", color="#ffa657")
        ax.set_xticks(x)
        ax.set_xticklabels([f"A{a}\n({int(val_ante_stats[a].get('count', 0))})" for a in antes], fontsize=8)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)
    ax.set_title("Val Accuracy by Ante")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, axis="y")

    # Panel 5: Entropy & Confidence
    ax = axes[1, 1]
    ax.plot(epochs, [r.get("val_entropy", np.nan) for r in history], label="Action Entropy", color="#d2a8ff", lw=2)
    ax.plot(epochs, [r.get("val_conf", np.nan) for r in history], label="Mean Max Prob", color="#3fb950", lw=2)
    ax.plot(epochs, [r.get("val_top1", np.nan) for r in history], label="Top-1 Acc", color="#58a6ff", ls="--")
    ax.set_title("Policy Entropy & Confidence")
    ax.set_xlabel("Epoch")
    ax.grid(True)
    ax.legend(fontsize=8)

    # Panel 6: Live Gold-Stake Sim Evaluation (or Throughput & LR)
    ax = axes[1, 2]
    if sim_eval_history:
        se_ep = [float(r["epoch"]) for r in sim_eval_history]
        ax.plot(se_ep, [100.0 * r.get("greedy_win", 0.0) for r in sim_eval_history], "o-", label="Greedy Win%", color="#3fb950", lw=2)
        ax.plot(se_ep, [100.0 * r.get("sampled_win", 0.0) for r in sim_eval_history], "s--", label="Sampled Win%", color="#58a6ff", lw=1.8)
        ax2 = ax.twinx()
        ax2.plot(se_ep, [r.get("greedy_ante", 0.0) for r in sim_eval_history], "^:", label="Greedy Mean Ante", color="#ffa657", lw=1.8)
        ax2.set_ylabel("Mean Ante", color="#ffa657")
        ax.set_ylabel("Gold-Stake Win Rate (%)")
        ax.set_title("Live Rust Sim Eval (All 15 Decks, Gold Stake)")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    else:
        ax.plot(epochs, [r.get("lr", np.nan) for r in history], label="LR", color="#58a6ff", lw=2)
        ax.set_ylabel("Learning Rate")
        ax2 = ax.twinx()
        ax2.plot(epochs, [r.get("steps_per_sec", np.nan) for r in history], label="Train Samples/s", color="#ffa657", ls="--")
        ax2.set_ylabel("Samples/sec", color="#ffa657")
        ax.set_title("Learning Rate & Throughput")
    ax.set_xlabel("Epoch")
    ax.grid(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def plot_critic_dashboard(
    out_path: str | Path,
    history: list[dict[str, Any]],
    ante_calib: dict[int, dict[str, float]] | None = None,
    scatter_pred: np.ndarray | None = None,
    scatter_ret: np.ndarray | None = None,
    scatter_is_pool: np.ndarray | None = None,
    title: str = "Critic Warmup Dashboard",
) -> Path:
    """Renders 4-panel Critic Warmup loss, EV, ante calibration, and return-scatter plots."""
    _apply_style()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return out

    upd = [float(r["update"]) for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    ax.plot(upd, [r.get("value_loss", np.nan) for r in history], label="Value Loss", color="#f78166", lw=2)
    ax2 = ax.twinx()
    ax2.plot(upd, [r.get("explained_var", np.nan) for r in history], label="Explained Var", color="#3fb950", lw=2)
    ax2.set_ylim(-0.2, 1.05)
    ax.set_title("Value Loss & Explained Variance")
    ax.set_xlabel("Update")
    ax.set_ylabel("Loss")
    ax2.set_ylabel("Explained Variance", color="#3fb950")
    ax.grid(True)

    ax = axes[0, 1]
    ax.plot(upd, [r.get("mean_v", np.nan) for r in history], label="Mean Predicted V(s)", color="#58a6ff", lw=2)
    ax.plot(upd, [r.get("mean_ret", np.nan) for r in history], label="Mean Return R", color="#ffa657", ls="--", lw=2)
    ax.plot(upd, [r.get("bias", np.nan) for r in history], label="Bias (V - R)", color="#d2a8ff", lw=1.6)
    ax.axhline(0.0, color="#6e7681", lw=1, ls=":")
    ax.set_title("Value Prediction vs Realized Return")
    ax.set_xlabel("Update")
    ax.grid(True)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    if ante_calib:
        antes = sorted(ante_calib.keys())
        x = np.arange(len(antes))
        mv = [ante_calib[a].get("mean_v", 0.0) for a in antes]
        mr = [ante_calib[a].get("mean_ret", 0.0) for a in antes]
        ax.bar(x - 0.18, mv, width=0.35, label="Mean V(s)", color="#58a6ff")
        ax.bar(x + 0.18, mr, width=0.35, label="Mean Return", color="#3fb950")
        ax.set_xticks(x)
        ax.set_xticklabels([f"A{a}" for a in antes])
        ax.legend(fontsize=8)
    ax.set_title("Calibration by Ante")
    ax.set_ylabel("Value / Return")
    ax.grid(True, axis="y")

    ax = axes[1, 1]
    if scatter_pred is not None and scatter_ret is not None and len(scatter_pred) > 0:
        n = min(4000, len(scatter_pred))
        idx = np.linspace(0, len(scatter_pred) - 1, n, dtype=int)
        xp, yr = scatter_pred[idx], scatter_ret[idx]
        if scatter_is_pool is not None and len(scatter_is_pool) == len(scatter_pred):
            pool_m = scatter_is_pool[idx].astype(bool)
            ax.scatter(yr[~pool_m], xp[~pool_m], s=6, alpha=0.35, color="#58a6ff", label="Fresh Ante-1")
            ax.scatter(yr[pool_m], xp[pool_m], s=6, alpha=0.45, color="#ffa657", label="Scraped Start Pool")
        else:
            ax.scatter(yr, xp, s=6, alpha=0.35, color="#58a6ff", label="Rollout States")
        lo = float(min(yr.min(), xp.min()))
        hi = float(max(yr.max(), xp.max()))
        ax.plot([lo, hi], [lo, hi], "w--", lw=1.2, label="y = x")
        ax.legend(fontsize=8)
    ax.set_title("Predicted V(s) vs Realized Return")
    ax.set_xlabel("Realized GAE Return")
    ax.set_ylabel("Predicted V(s)")
    ax.grid(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def plot_rl_dashboard(
    out_path: str | Path,
    history: list[dict[str, Any]],
    deck_win_rates: dict[str, float] | None = None,
    title: str = "AnteZero RL PPO Dashboard",
    multi_stake: bool | None = None,
) -> Path:
    """Renders 6-panel PPO winrate, ante progress, losses/EV, KL/entropy, action mix, and deck rates."""
    _apply_style()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return out

    steps_m = [float(r.get("steps", 0)) / 1e6 for r in history]
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), dpi=150)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)

    # Panel 1: Win rates
    ax = axes[0, 0]
    fresh_wr = [100.0 * r.get("win_fresh", np.nan) for r in history]
    gold_wr = [100.0 * r.get("win_fresh_gold", np.nan) for r in history]
    pool_wr = [100.0 * r.get("win_pool", np.nan) for r in history]
    has_gold = any(isinstance(x, (int, float)) and math.isfinite(x) for x in gold_wr)
    if multi_stake is None:
        show_all_stakes = any(
            isinstance(f, (int, float))
            and isinstance(g, (int, float))
            and math.isfinite(f)
            and math.isfinite(g)
            and abs(f - g) > 1e-4
            for f, g in zip(fresh_wr, gold_wr)
        )
    else:
        show_all_stakes = bool(multi_stake)

    if show_all_stakes or not has_gold:
        ax.plot(steps_m, fresh_wr, color="#3fb950", alpha=0.25, lw=1)
        all_label = "Fresh All-Stakes Win% (EMA)" if show_all_stakes else "Fresh Win% (EMA)"
        ax.plot(steps_m, _ema(fresh_wr, 0.2), label=all_label, color="#3fb950", lw=2.2)
    if has_gold:
        if not show_all_stakes:
            ax.plot(steps_m, gold_wr, color="#79c0ff", alpha=0.22, lw=1)
        gold_ema = _ema(gold_wr, 0.2)
        ax.plot(steps_m, gold_ema, label="Fresh Gold-Stake Win% (EMA)", color="#79c0ff", lw=2.0)
        gold_50m = _rolling_step_mean(steps_m, gold_ema, 50.0, min_elapsed_m=55.0)
        if np.isfinite(gold_50m).any():
            ax.plot(
                steps_m,
                gold_50m,
                label="Fresh Gold-Stake Win% (50M Avg)",
                color="#f778ba",
                lw=2.4,
            )
            proj_greedy = _logit_shift_pct(gold_50m, _EVAL_GREEDY_LOGIT_SHIFT)
            ax.plot(
                steps_m,
                proj_greedy,
                label="Est. Gold Greedy Win% (50M Avg)",
                color="#ff9233",
                ls=":",
                lw=2.0,
                alpha=0.65,
                zorder=6,
            )
    if any(isinstance(x, (int, float)) and math.isfinite(x) for x in pool_wr):
        ax.plot(steps_m, _ema(pool_wr, 0.2), label="Scraped Pool Start Win% (EMA)", color="#ffa657", lw=2)
    eval_pts = [(float(r["steps"]) / 1e6, 100.0 * r["eval_greedy_win"]) for r in history if "eval_greedy_win" in r and math.isfinite(float(r["eval_greedy_win"]))]
    if eval_pts:
        ax.plot([p[0] for p in eval_pts], [p[1] for p in eval_pts], "o-", color="#ffd33d", label="Eval Gold Greedy Win%", lw=2)
    if show_all_stakes and has_gold:
        ax.set_title("Win Rate (All Stakes + Gold Stake)")
    elif has_gold:
        ax.set_title("Win Rate (Gold Stake)")
    else:
        ax.set_title("Win Rate")
    ax.set_xlabel("Env Steps (M)")
    ax.set_ylabel("Win Rate (%)")
    ax.grid(True)
    ax.legend(fontsize=8)

    # Panel 2: Ante Progress
    ax = axes[0, 1]
    ante_fresh = [r.get("ante_fresh", np.nan) for r in history]
    ax.plot(steps_m, ante_fresh, color="#58a6ff", alpha=0.30, lw=1)
    ax.plot(steps_m, _ema(ante_fresh, 0.2), label="Mean Ante (Fresh)", color="#58a6ff", lw=2.2)
    ax.plot(steps_m, _ema([r.get("blinds_per_game", np.nan) for r in history], 0.2), label="Mean Blinds/Game", color="#79c0ff", ls="--", lw=1.6)
    ax.set_title("Ante & Blind Progress")
    ax.set_xlabel("Env Steps (M)")
    ax.grid(True)
    ax.legend(fontsize=8)

    # Panel 3: Value Loss & Explained Variance
    ax = axes[0, 2]
    ax.plot(steps_m, _ema([r.get("vl", np.nan) for r in history], 0.25), label="Value Loss", color="#f78166", lw=2)
    ax2 = ax.twinx()
    ax2.plot(steps_m, _ema([r.get("explained_var", np.nan) for r in history], 0.25), label="Explained Var", color="#3fb950", lw=2)
    ax2.set_ylim(-0.2, 1.05)
    ax.set_title("Critic Value Loss & Explained Variance")
    ax.set_xlabel("Env Steps (M)")
    ax.set_ylabel("Value Loss")
    ax2.set_ylabel("Explained Var", color="#3fb950")
    ax.grid(True)

    # Panel 4: KL, Entropy, LR
    ax = axes[1, 0]
    ax.plot(steps_m, [r.get("ent", np.nan) for r in history], label="Entropy", color="#d2a8ff", lw=2)
    ax2 = ax.twinx()
    ax2.plot(steps_m, _ema([r.get("kl", np.nan) for r in history], 0.25), label="Approx KL", color="#ffa657", lw=1.8)
    ax.set_title("Policy Entropy & Approx KL")
    ax.set_xlabel("Env Steps (M)")
    ax.set_ylabel("Entropy")
    ax2.set_ylabel("KL", color="#ffa657")
    ax.grid(True)

    # Panel 5: Throughput & Start Share
    ax = axes[1, 1]
    ax.plot(steps_m, _ema([r.get("sps", np.nan) for r in history], 0.3), label="Env Steps / sec", color="#79c0ff", lw=2)
    ax2 = ax.twinx()
    ax2.plot(steps_m, [100.0 * r.get("start_share", 0.0) for r in history], label="Pool Start %", color="#3fb950", ls="--", lw=1.8)
    ax2.plot(steps_m, [r.get("illegal", 0.0) for r in history], label="Illegal Actions", color="#f78166", lw=1.5)
    ax.set_title("Throughput (SPS), Scraped Start %, & Illegal")
    ax.set_xlabel("Env Steps (M)")
    ax.set_ylabel("Steps / sec")
    ax2.set_ylabel("Pool % / Illegal Count", color="#3fb950")
    ax.grid(True)

    # Panel 6: Deck Win Rates or Action Mix
    ax = axes[1, 2]
    if deck_win_rates:
        items = sorted(deck_win_rates.items(), key=lambda kv: kv[1])
        ax.barh([k.removeprefix("b_") for k, _ in items], [100.0 * v for _, v in items], color="#58a6ff", alpha=0.88)
        ax.set_xlabel("Greedy Win Rate (%)")
        ax.set_title("Eval Greedy Win Rate by Deck (Gold Stake)")
        ax.grid(True, axis="x")
    else:
        for k, col in [("act_play_share", "#3fb950"), ("act_discard_share", "#58a6ff"), ("act_shop_share", "#ffa657"), ("act_jmove_share", "#d2a8ff")]:
            vals = [100.0 * r.get(k, np.nan) for r in history]
            if any(isinstance(x, (int, float)) and math.isfinite(x) for x in vals):
                ax.plot(steps_m, _ema(vals, 0.25), label=k.removeprefix("act_"), color=col, lw=1.8)
        ax.set_title("Action Composition (%)")
        ax.set_xlabel("Env Steps (M)")
        ax.set_ylabel("Share (%)")
        ax.grid(True)
        ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out

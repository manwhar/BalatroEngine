"""Reinforcement Learning (PPO), Critic Warmup, and Parallel Deck Evaluation."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "CriticWarmupConfig",
    "EvalResult",
    "RLConfig",
    "evaluate_policy",
    "run_eval_episodes",
    "train_critic_warmup",
    "train_rl",
]

_LAZY = {
    "CriticWarmupConfig": (".config", "CriticWarmupConfig"),
    "RLConfig": (".config", "RLConfig"),
    "train_critic_warmup": (".critic_warmup", "train_critic_warmup"),
    "EvalResult": (".eval", "EvalResult"),
    "evaluate_policy": (".eval", "evaluate_policy"),
    "run_eval_episodes": (".eval", "run_eval_episodes"),
    "train_rl": (".train", "train_rl"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(name)


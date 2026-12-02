"""Model presets, text embedding initialization, compilation setup, and checkpoint I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from . import hand_select as HS
from . import speed as SP
from .policy import Policy, _hand_tables

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"

PRESETS: dict[str, dict[str, Any]] = {
    "run95": {
        "arch": "policy",
        "d_model": 384,
        "layers": 8,
        "heads": 12,
        "deck_emb": True,
        "obs_hide_face_down": True,
        "embed_from": str(WEIGHTS_DIR / "text_embeddings_384_v2.pt"),
    },
    "d256": {
        "arch": "policy",
        "d_model": 256,
        "layers": 6,
        "heads": 8,
        "deck_emb": True,
        "obs_hide_face_down": True,
        "embed_from": str(WEIGHTS_DIR / "text_embeddings_256_v2.pt"),
    },
}


def model_config(
    *,
    preset: str = "run95",
    d_model: int | None = None,
    layers: int | None = None,
    heads: int | None = None,
    deck_emb: bool = True,
) -> dict[str, Any]:
    """Returns canonical model config dict stored alongside checkpoints."""
    base = dict(PRESETS[preset])
    return {
        "arch": "policy",
        "preset": preset,
        "d_model": int(d_model if d_model is not None else base["d_model"]),
        "layers": int(layers if layers is not None else base["layers"]),
        "heads": int(heads if heads is not None else base["heads"]),
        "deck_emb": bool(deck_emb),
    }


def make_policy_from_config(mc: dict[str, Any], groups) -> Policy:
    """Instantiates `Policy` from a checkpoint's `config` dictionary."""
    return Policy(
        groups,
        d=int(mc["d_model"]),
        layers=int(mc["layers"]),
        heads=int(mc["heads"]),
        deck_emb=bool(mc.get("deck_emb", True)),
    )


def copy_text_embeddings(model: nn.Module, path: str | Path, dev: torch.device | str) -> list[nn.Parameter]:
    """Loads AnteZero's pretrained text embeddings into matching `nn.Embedding` tables."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Text embeddings table not found: {p}")
    sd = torch.load(p, map_location=dev, weights_only=True)
    params: list[nn.Parameter] = []
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Embedding) and f"{name}.weight" in sd:
                mod.weight.copy_(sd[f"{name}.weight"])
                params.append(mod.weight)
    return params


def save_checkpoint(
    path: str | Path,
    model: Policy,
    mc: dict[str, Any],
    *,
    opt=None,
    state: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically writes a PyTorch checkpoint compatible with AnteZero and all training stages."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "config": dict(mc),
    }
    if opt is not None:
        payload["opt"] = opt.state_dict()
    if state is not None:
        payload["state"] = state
    if extra is not None:
        payload.update(extra)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    return dst


def load_checkpoint(
    path: str | Path,
    groups,
    dev: torch.device | str = "cpu",
) -> tuple[Policy, dict[str, Any], dict[str, Any]]:
    """Loads `Policy`, model config, and raw checkpoint payload from a `.pt` file or run dir."""
    p = Path(path)
    if p.is_dir():
        for cand in ("best.pt", "model.pt", "last.pt", "ckpt.pt"):
            if (p / cand).exists():
                p = p / cand
                break
    ck = torch.load(p, map_location=dev, weights_only=False)
    mc = dict(ck["config"])
    model = make_policy_from_config(mc, groups).to(dev)
    model.load_state_dict(ck["model"])
    return model, mc, ck


@dataclass
class Net:
    """Bundled `Policy`, optional compiled pick functions, and text-embedding parameters."""

    model: Policy
    pick_roll: object
    pick_train: object
    config: dict[str, Any]
    emb_params: list[nn.Parameter] = field(default_factory=list)


def build_policy(
    groups,
    dev: torch.device | str,
    *,
    preset: str = "run95",
    d_model: int | None = None,
    layers: int | None = None,
    heads: int | None = None,
    deck_emb: bool = True,
    embed_from: str | Path | None = None,
    weights: str | Path | None = None,
    len_buckets: int = 4,
    len_round: int = 8,
    compile_model: bool = False,
) -> Net:
    """Builds or loads a `Policy`, configures `len_buckets`, and optionally loads text embeddings."""
    device = torch.device(dev)
    if weights is not None:
        model, mc, _ = load_checkpoint(weights, groups, device)
        emb: list[nn.Parameter] = [
            m.weight
            for n, m in model.named_modules()
            if isinstance(m, nn.Embedding) and n in ("center", "blind", "boss", "tag")
        ]
    else:
        mc = model_config(preset=preset, d_model=d_model, layers=layers, heads=heads, deck_emb=deck_emb)
        model = make_policy_from_config(mc, groups).to(device)
        emb_path = embed_from if embed_from is not None else PRESETS[preset]["embed_from"]
        emb = copy_text_embeddings(model, emb_path, device) if emb_path else []

    model.len_buckets = max(1, int(len_buckets))
    model.len_round = max(1, int(len_round)) if (model.len_buckets > 1 or compile_model) else 1
    _hand_tables(device)
    HS._const(device)

    if compile_model:
        if SP.toolchain_problem() and os.name == "nt":
            # Fallback to eager PyTorch on Windows without Triton rather than spamming errors.
            return Net(model=model, pick_roll=model.pick_cards, pick_train=model.pick_cards, config=mc, emb_params=emb)
        SP.configure_compile()
        model.rows_fn = {
            False: SP.CompiledSite("fwd_roll", model._rows),
            True: SP.CompiledSite("fwd_train", model._rows),
        }
        return Net(
            model=model,
            pick_roll=SP.CompiledSite("pick_roll", model.pick_cards),
            pick_train=SP.CompiledSite("pick_train", model.pick_cards),
            config=mc,
            emb_params=emb,
        )

    return Net(model=model, pick_roll=model.pick_cards, pick_train=model.pick_cards, config=mc, emb_params=emb)

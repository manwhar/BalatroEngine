"""Model presets, text embedding initialization, compilation setup, and checkpoint I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from . import hand_select as HS
from . import speed as SP
from .policy import Policy, VERBS, _hand_tables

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
    "d512": {
        "arch": "policy",
        "d_model": 512,
        "layers": 12,
        "heads": 16,
        "deck_emb": True,
        "obs_hide_face_down": True,
        "embed_from": str(WEIGHTS_DIR / "text_embeddings_512_v2.pt"),
    },
}


def model_config(
    *,
    preset: str = "run95",
    d_model: int | None = None,
    layers: int | None = None,
    heads: int | None = None,
    deck_emb: bool = True,
    critic_type: str = "scalar",
    aux_heads: bool = False,
    aux_version: int = 1,
    critic_folds: int = 0,
    multi_glob_tokens: bool = False,
    deck_seal_tokens: bool = False,
    macro_lora_rank: int = 0,
    combat_arm_dim: int = 0,
    emb_fix: bool = False,
    ent_enc: str = "id",
    joker_filters: bool = False,
    joker_filter_direct: bool = False,
    rc_skip_gate: bool = False,
    luch_sell_gate: bool = False,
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
        "critic_type": str(critic_type),
        "aux_heads": bool(aux_heads),
        "aux_version": int(aux_version),
        "critic_folds": int(critic_folds) if int(critic_folds) >= 2 else 0,
        "multi_glob_tokens": bool(multi_glob_tokens),
        "deck_seal_tokens": bool(deck_seal_tokens),
        "macro_lora_rank": max(0, int(macro_lora_rank)),
        "combat_arm_dim": max(0, int(combat_arm_dim)),
        "emb_fix": bool(emb_fix),
        "ent_enc": str(ent_enc or "id"),
        "joker_filters": bool(joker_filters),
        "joker_filter_direct": bool(joker_filter_direct and joker_filters),
        "rc_skip_gate": bool(rc_skip_gate),
        "luch_sell_gate": bool(luch_sell_gate),
    }


def make_policy_from_config(mc: dict[str, Any], groups) -> Policy:
    """Instantiates `Policy` from a checkpoint's `config` dictionary."""
    return Policy(
        groups,
        d=int(mc["d_model"]),
        layers=int(mc["layers"]),
        heads=int(mc["heads"]),
        deck_emb=bool(mc.get("deck_emb", True)),
        critic_type=str(mc.get("critic_type", "scalar")),
        aux_heads=bool(mc.get("aux_heads", False)),
        aux_version=int(mc.get("aux_version", 1)),
        critic_folds=int(mc.get("critic_folds", 0)),
        multi_glob_tokens=bool(mc.get("multi_glob_tokens", False)),
        deck_seal_tokens=bool(mc.get("deck_seal_tokens", False)),
        macro_lora_rank=int(mc.get("macro_lora_rank", 0)),
        combat_arm_dim=int(mc.get("combat_arm_dim", 0)),
        emb_fix=bool(mc.get("emb_fix", False)),
        ent_enc=str(mc.get("ent_enc", "id")),
        joker_filters=bool(mc.get("joker_filters", False)),
        joker_filter_direct=bool(mc.get("joker_filter_direct", False)),
        rc_skip_gate=bool(mc.get("rc_skip_gate", False)),
        luch_sell_gate=bool(mc.get("luch_sell_gate", False)),
    )


def unblock_skip_blind(model: Policy, target_prob: float) -> None:
    """Re-initializes `SKIP_BLIND` logit row from `SELECT_BLIND` to sample at `target_prob` cleanly.

    Preserves step-0 greedy behavior (`SELECT_BLIND > SKIP_BLIND` for `target_prob < 0.5`) while
    giving `SKIP_BLIND` immediate `Ratio = 1.0` on-policy PPO gradients without fighting prior biases.
    """
    p = float(target_prob)
    if not (0.0 < p < 0.5):
        raise ValueError(f"target_prob must lie in (0.0, 0.5), got {target_prob!r}")
    sel_aid = model.actions.index("SELECT_BLIND")
    skip_aid = model.actions.index("SKIP_BLIND")
    sel_slot = int(model.aslot[sel_aid].item())
    skip_slot = int(model.aslot[skip_aid].item())
    offset = math.log(p / (1.0 - p))
    with torch.no_grad():
        model.glob_head.weight[skip_slot].copy_(model.glob_head.weight[sel_slot])
        model.glob_head.bias[skip_slot].copy_(model.glob_head.bias[sel_slot] + offset)
        # Also mirror ShopPreviewEncoder.macro_shop_bias (0=SELECT_BLIND, 1=SKIP_BLIND) so
        # learned post-head negative bias cannot immediately re-suppress SKIP_BLIND below -6.5!
        sp = getattr(model, "shop_preview", None)
        if sp is not None and hasattr(sp, "macro_shop_bias"):
            sp.macro_shop_bias.weight[1].copy_(sp.macro_shop_bias.weight[0])


def unblock_reroll_boss(model: Policy, target_prob: float = 0.05) -> None:
    """Re-initializes `REROLL_BOSS` logit row from `SELECT_BLIND` so collapsed `p~1e-42` gets live CRN-DAPO gradients."""
    p = float(target_prob)
    if not (0.0 < p < 0.5):
        raise ValueError(f"target_prob must lie in (0.0, 0.5), got {target_prob!r}")
    sel_aid = model.actions.index("SELECT_BLIND")
    rr_aid = model.actions.index("REROLL_BOSS")
    sel_slot = int(model.aslot[sel_aid].item())
    rr_slot = int(model.aslot[rr_aid].item())
    offset = math.log(p / (1.0 - p))
    with torch.no_grad():
        model.glob_head.weight[rr_slot].copy_(model.glob_head.weight[sel_slot])
        model.glob_head.bias[rr_slot].copy_(model.glob_head.bias[sel_slot] + offset)


def unblock_joker_filters(model: Policy, target_prob: float = 0.08) -> None:
    """Re-initializes `TRIGGER_JOKER` priors (`verb_head[JOKER_FRONT_]` or legacy `jmove_gate`) to `target_prob`."""
    p = float(target_prob)
    if not (0.0 < p < 0.5):
        raise ValueError(f"target_prob must lie in (0.0, 0.5), got {target_prob!r}")
    if not getattr(model, "joker_filters", False):
        return
    offset = math.log(p / (1.0 - p))
    jf_v = next(i for i, (pref, _) in enumerate(VERBS) if pref == "JOKER_FRONT_")
    with torch.no_grad():
        if getattr(model, "joker_filter_direct", False):
            model.verb_head.weight[jf_v].zero_()
            if model.verb_head.bias is not None:
                model.verb_head.bias[jf_v].fill_(offset)
            if getattr(model, "jf_joker_bias", None) is not None:
                model.jf_joker_bias.weight.zero_()
        else:
            model.jmove_gate.weight.zero_()
            model.jmove_gate.bias.fill_(offset)
            model.verb_head.weight[jf_v].zero_()
            if model.verb_head.bias is not None:
                model.verb_head.bias[jf_v].zero_()


def copy_text_embeddings(
    model: nn.Module, path: str | Path, dev: torch.device | str, *, emb_fix: bool = False
) -> list[nn.Parameter]:
    """Loads AnteZero's pretrained text embeddings into matching `nn.Embedding` tables."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Text embeddings table not found: {p}")
    sd = torch.load(p, map_location=dev, weights_only=True)
    params: list[nn.Parameter] = []
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name == "hand_emb":
                continue
            if isinstance(mod, nn.Embedding) and f"{name}.weight" in sd:
                w = sd[f"{name}.weight"]
                if emb_fix:
                    w = w * (0.02 / w.float().std().clamp(min=1e-6))
                mod.weight.copy_(w)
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
    *,
    critic_type: str | None = None,
    aux_heads: bool | None = None,
    aux_version: int | None = None,
    critic_folds: int | None = None,
    multi_glob_tokens: bool | None = None,
    deck_seal_tokens: bool | None = None,
    macro_lora_rank: int | None = None,
    combat_arm_dim: int | None = None,
    emb_fix: bool | None = None,
    ent_enc: str | None = None,
    joker_filters: bool | None = None,
    joker_filter_direct: bool | None = None,
    rc_skip_gate: bool | None = None,
    luch_sell_gate: bool | None = None,
) -> tuple[Policy, dict[str, Any], dict[str, Any]]:
    """Loads `Policy`, model config, and raw checkpoint payload from a `.pt` file or run dir.

    Supports zero-disruption migration from older `8282` / `8512` / `9175` / `9343`-dim or `scalar`-critic
    checkpoints into newer `9487`-dim / `hl_gauss_pwin` / `aux_version=2` / Tier 2A models:
    - Missing `ZeroLinear` projections (`glob_deck_stats`, `glob_macro`, `tactical`, `shop_econ`,
      `discard_enc`, `run_hist_proj`, `fool_proj`) remain exact zeros, preserving step-0 policy logits bit-for-bit.
    - When migrating `scalar -> hl_gauss*`, transfers the critic hidden layer `v.0` -> `v_dist.net.0`.
    """
    p = Path(path)
    if p.is_dir():
        for cand in ("best.pt", "model.pt", "last.pt", "ckpt.pt"):
            if (p / cand).exists():
                p = p / cand
                break
    ck = torch.load(p, map_location=dev, weights_only=False)
    mc = dict(ck["config"])
    src_critic = str(mc.get("critic_type", "scalar"))
    src_aux = bool(mc.get("aux_heads", False))
    src_aux_ver = int(mc.get("aux_version", 1))
    if critic_type is not None:
        mc["critic_type"] = str(critic_type)
    else:
        mc.setdefault("critic_type", src_critic)
    if aux_heads is not None:
        mc["aux_heads"] = bool(aux_heads)
    else:
        mc.setdefault("aux_heads", src_aux)
    if aux_version is not None:
        mc["aux_version"] = int(aux_version)
    else:
        mc.setdefault("aux_version", src_aux_ver)
    src_folds = int(mc.get("critic_folds", 0))
    if critic_folds is not None:
        mc["critic_folds"] = int(critic_folds) if int(critic_folds) >= 2 else 0
    else:
        mc.setdefault("critic_folds", src_folds)
    src_multi_glob = bool(mc.get("multi_glob_tokens", False))
    if multi_glob_tokens is not None:
        mc["multi_glob_tokens"] = bool(multi_glob_tokens)
    else:
        mc.setdefault("multi_glob_tokens", src_multi_glob)
    src_seal_tok = bool(mc.get("deck_seal_tokens", False))
    if deck_seal_tokens is not None:
        mc["deck_seal_tokens"] = bool(deck_seal_tokens)
    else:
        mc.setdefault("deck_seal_tokens", src_seal_tok)
    src_macro_lora = int(mc.get("macro_lora_rank", 0))
    if macro_lora_rank is not None:
        mc["macro_lora_rank"] = max(0, int(macro_lora_rank))
    else:
        mc.setdefault("macro_lora_rank", src_macro_lora)
    src_cad = int(mc.get("combat_arm_dim", 0))
    if combat_arm_dim is not None:
        mc["combat_arm_dim"] = max(0, int(combat_arm_dim))
    else:
        mc.setdefault("combat_arm_dim", src_cad)
    src_ef = bool(mc.get("emb_fix", False))
    if emb_fix is not None:
        mc["emb_fix"] = bool(emb_fix)
    else:
        mc.setdefault("emb_fix", src_ef)
    src_sd = ck["model"]
    src_ee = str(mc.get("ent_enc") or ("rolemat" if "center_enc.delta_id.weight" in src_sd else "id"))
    if ent_enc is not None:
        mc["ent_enc"] = str(ent_enc)
    else:
        mc.setdefault("ent_enc", src_ee)
    src_jf = bool(mc.get("joker_filters", False))
    if joker_filters is not None:
        mc["joker_filters"] = bool(joker_filters)
    else:
        mc.setdefault("joker_filters", src_jf)
    src_jfd = bool(mc.get("joker_filter_direct", False))
    if joker_filter_direct is not None:
        mc["joker_filter_direct"] = bool(joker_filter_direct and mc["joker_filters"])
    else:
        mc["joker_filter_direct"] = bool(src_jfd and mc["joker_filters"])
    src_rcg = bool(mc.get("rc_skip_gate", False))
    if rc_skip_gate is not None:
        mc["rc_skip_gate"] = bool(rc_skip_gate)
    else:
        mc.setdefault("rc_skip_gate", src_rcg)
    src_lsg = bool(mc.get("luch_sell_gate", False))
    if luch_sell_gate is not None:
        mc["luch_sell_gate"] = bool(luch_sell_gate)
    else:
        mc.setdefault("luch_sell_gate", src_lsg)

    model = make_policy_from_config(mc, groups).to(dev)
    dst_sd = model.state_dict()
    to_load: dict[str, torch.Tensor] = {}
    transferred: list[str] = []

    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            to_load[k] = v

    # Transfer scalar critic hidden layer into HL-Gauss critic hidden layer when upgrading
    if src_critic == "scalar" and mc["critic_type"].startswith("hl_gauss"):
        for suffix in ("weight", "bias"):
            sk, dk = f"v.0.{suffix}", f"v_dist.net.0.{suffix}"
            if sk in src_sd and dk in dst_sd and src_sd[sk].shape == dst_sd[dk].shape:
                to_load[dk] = src_sd[sk]
                transferred.append(f"{sk}->{dk}")

    # Warm-initialize newly added cross-fitted fold heads from existing `v_dist` so step-0 calibration is preserved
    n_folds_dst = int(mc.get("critic_folds", 0))
    if n_folds_dst >= 2:
        for e in range(n_folds_dst):
            for suffix in ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"):
                dk = f"critic_folds.folds.{e}.head.{suffix}"
                sk = f"v_dist.{suffix}"
                if dk not in to_load and dk in dst_sd and sk in src_sd and dst_sd[dk].shape == src_sd[sk].shape:
                    to_load[dk] = src_sd[sk]
                    transferred.append(f"{sk}->{dk}")

    # Warm-initialize split global token heads from single `glob.2` when migrating `multi_glob_tokens=False -> True`
    if (not src_multi_glob) and bool(mc.get("multi_glob_tokens", False)):
        for h_i in range(4):
            for suffix in ("weight", "bias"):
                sk = f"glob.2.{suffix}"
                dk = f"glob_split_heads.{h_i}.1.{suffix}"
                if dk not in to_load and dk in dst_sd and sk in src_sd and dst_sd[dk].shape == src_sd[sk].shape:
                    to_load[dk] = src_sd[sk]
                    transferred.append(f"{sk}->{dk}")

    missing, unexpected = model.load_state_dict(to_load, strict=False)
    # Fail loudly if any core trunk / embedding / action head weights failed to load
    allowed_missing_prefixes = (
        "glob_deck_stats.",
        "glob_macro.",
        "glob_bosses_seen.",
        "glob_split_heads.",
        "tactical.",
        "rust_mask.",
        "shop_preview.",
        "shop_econ.",
        "discard_enc.",
        "run_hist_proj.",
        "fool_proj.",
        "critic_folds.",
        "v_dist.",
        "aux.",
        "v.",
        "big_tag_delta.",
        "tag_hand_emb.",
        "pick_step_emb.",
        "pick_pos_gate.",
        "pick_pair_mlp.",
        "pick_set_",
        "pick_lookahead_mlp.",
        "pick_chosen_emb.",
        "pick_step_key.",
        "verb_lora.",
        "glob_act_lora.",
        "combat_scorer.",
        "center_enc.",
        "rc_skip_gate.",
        "luch_sell_gate.",
        "jf_joker_bias.",
        "seal_tok_proj.",
        "seal_tok_emb.",
    )
    bad_missing = [
        k
        for k in missing
        if not k.startswith(allowed_missing_prefixes)
        and "_lora." not in k
    ]
    if bad_missing:
        raise RuntimeError(f"Unexpected missing keys loading {p}: {bad_missing}")
    jf_v = next(i for i, (pref, _) in enumerate(VERBS) if pref == "JOKER_FRONT_")
    if (not src_jfd) and bool(mc.get("joker_filter_direct", False)):
        with torch.no_grad():
            model.verb_head.weight[jf_v].zero_()
            if model.verb_head.bias is not None:
                model.verb_head.bias[jf_v].fill_(-3.5)
            if getattr(model, "jf_joker_bias", None) is not None:
                model.jf_joker_bias.weight.zero_()
        print(
            f"[Checkpoint] Migrated joker_filter_direct=False -> True on {p.name} "
            f"(verb_head[{jf_v}].weight=0, bias=-3.5, jmove_gate frozen)",
            flush=True,
        )
    elif (not src_jf) and bool(mc.get("joker_filters", False)):
        with torch.no_grad():
            model.jmove_gate.weight.zero_()
            model.jmove_gate.bias.fill_(-3.0)
            model.verb_head.weight[jf_v].zero_()
            if model.verb_head.bias is not None:
                model.verb_head.bias[jf_v].zero_()
        print(
            f"[Checkpoint] Migrated joker_filters=False -> True on {p.name} "
            f"(jmove_gate.bias=-3.0, verb_head[{jf_v}]=0)",
            flush=True,
        )
    if missing or transferred:
        print(
            f"[Checkpoint] Loaded {p.name} with migration: "
            f"matched={len(to_load)}/{len(dst_sd)}, transferred={len(transferred)}, "
            f"fresh={len(missing)} ({missing[:4]}{'...' if len(missing) > 4 else ''})",
            flush=True,
        )
    return model, mc, ck


@dataclass
class Net:
    """Bundled `Policy`, optional compiled pick functions, and text-embedding parameters."""

    model: Policy
    pick_roll: object
    pick_train: object
    config: dict[str, Any]
    emb_params: list[nn.Parameter] = field(default_factory=list)
    pick_roll_nomask: object = None


def build_policy(
    groups,
    dev: torch.device | str,
    *,
    preset: str = "run95",
    d_model: int | None = None,
    layers: int | None = None,
    heads: int | None = None,
    deck_emb: bool = True,
    critic_type: str | None = None,
    aux_heads: bool | None = None,
    aux_version: int | None = None,
    critic_folds: int | None = None,
    multi_glob_tokens: bool | None = None,
    deck_seal_tokens: bool | None = None,
    macro_lora_rank: int | None = None,
    combat_arm_dim: int | None = None,
    emb_fix: bool | None = None,
    ent_enc: str | None = None,
    joker_filters: bool | None = None,
    joker_filter_direct: bool | None = None,
    rc_skip_gate: bool | None = None,
    luch_sell_gate: bool | None = None,
    embed_from: str | Path | None = None,
    weights: str | Path | None = None,
    len_buckets: int = 4,
    len_round: int = 8,
    compile_model: bool = False,
    compile_mode: str = "default",
) -> Net:
    """Builds or loads a `Policy`, configures `len_buckets`, and optionally loads text embeddings."""
    device = torch.device(dev)
    if weights is not None:
        model, mc, _ = load_checkpoint(
            weights,
            groups,
            device,
            critic_type=critic_type,
            aux_heads=aux_heads,
            aux_version=aux_version,
            critic_folds=critic_folds,
            multi_glob_tokens=multi_glob_tokens,
            deck_seal_tokens=deck_seal_tokens,
            macro_lora_rank=macro_lora_rank,
            combat_arm_dim=combat_arm_dim,
            emb_fix=emb_fix,
            ent_enc=ent_enc,
            joker_filters=joker_filters,
            joker_filter_direct=joker_filter_direct,
            rc_skip_gate=rc_skip_gate,
            luch_sell_gate=luch_sell_gate,
        )
        emb: list[nn.Parameter] = [
            m.weight
            for n, m in model.named_modules()
            if isinstance(m, nn.Embedding) and (n in ("center", "blind", "boss", "tag") or n.startswith("center_enc."))
        ]
    else:
        mc = model_config(
            preset=preset,
            d_model=d_model,
            layers=layers,
            heads=heads,
            deck_emb=deck_emb,
            critic_type=critic_type or "scalar",
            aux_heads=bool(aux_heads),
            aux_version=int(aux_version if aux_version is not None else 1),
            critic_folds=int(critic_folds or 0),
            multi_glob_tokens=bool(multi_glob_tokens) if multi_glob_tokens is not None else False,
            deck_seal_tokens=bool(deck_seal_tokens) if deck_seal_tokens is not None else False,
            macro_lora_rank=int(macro_lora_rank or 0),
            combat_arm_dim=int(combat_arm_dim or 0),
            emb_fix=bool(emb_fix) if emb_fix is not None else False,
            ent_enc=str(ent_enc or "id"),
            joker_filters=bool(joker_filters) if joker_filters is not None else False,
            joker_filter_direct=bool(joker_filter_direct) if joker_filter_direct is not None else False,
            rc_skip_gate=bool(rc_skip_gate) if rc_skip_gate is not None else False,
            luch_sell_gate=bool(luch_sell_gate) if luch_sell_gate is not None else False,
        )
        model = make_policy_from_config(mc, groups).to(device)
        emb_path = embed_from if embed_from is not None else PRESETS[preset]["embed_from"]
        if emb_path and Path(emb_path).exists():
            emb = copy_text_embeddings(model, emb_path, device, emb_fix=bool(mc.get("emb_fix", False)))
        else:
            if emb_path:
                print(f"[Policy] Pretrained text embeddings not found at {emb_path}; using random nn.Embedding init.", flush=True)
            emb = [
                m.weight
                for n, m in model.named_modules()
                if isinstance(m, nn.Embedding) and (n in ("center", "blind", "boss", "tag") or n.startswith("center_enc."))
            ]

    model.len_buckets = max(1, int(len_buckets))
    model.len_round = max(1, int(len_round)) if (model.len_buckets > 1 or compile_model) else 1
    _hand_tables(device)
    HS._const(device)

    if compile_model:
        if SP.toolchain_problem() and os.name == "nt":
            # Fallback to eager PyTorch on Windows without Triton rather than spamming errors.
            return Net(
                model=model,
                pick_roll=model.pick_cards,
                pick_train=model.pick_cards,
                config=mc,
                emb_params=emb,
                pick_roll_nomask=model.pick_cards_roll_nomask,
            )
        SP.COMPILE_MODE["mode"] = str(compile_mode or "default")
        SP.configure_compile()
        model.rows_fn = {
            False: SP.CompiledSite("fwd_roll", model._rows),
            True: SP.CompiledSite("fwd_train", model._rows),
        }
        return Net(
            model=model,
            pick_roll=model.pick_cards,
            pick_train=SP.CompiledSite("pick_train", model.pick_cards),
            config=mc,
            emb_params=emb,
            pick_roll_nomask=SP.CompiledSite("pick_roll", model.pick_cards_roll_nomask),
        )

    return Net(
        model=model,
        pick_roll=model.pick_cards,
        pick_train=model.pick_cards,
        config=mc,
        emb_params=emb,
        pick_roll_nomask=model.pick_cards_roll_nomask,
    )

"""Live Balatro Watch Mode client: drives your trained model inside native Balatro!

Usage:
    # Auto-detects the latest best checkpoint (RL > Critic Warmup > BC) and hot-reloads new ones:
    python -m training.live_play

    # Watch a specific checkpoint:
    python -m training.live_play --weights training/weights/bc_bc_run3/best.pt

    # Sample stochastically instead of greedy argmax:
    python -m training.live_play --sample --temperature 0.7

Then launch Balatro, load into ANY deck, stake, and seed you want, and press:
    F9  : Play / Pause AI Agent
    F10 : Cycle Watch Speed (Slow 1.2s / Normal 0.5s / Fast 0.15s / Turbo 0.0s)
    F11 : Step 1 single decision while paused
    F8  : Hide / Show in-game HUD banner
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np
import torch

from .models.io import load_checkpoint
from .sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, obs_layout, translate_action_to_lua_codes

WEIGHTS_ROOT = Path(__file__).resolve().parent / "weights"

_SUIT_GLYPH = {"S": "♠", "H": "♥", "C": "♣", "D": "♦"}


class _NetWrap:
    def __init__(self, model: Any) -> None:
        self.model = model

    def pick_roll(self, *args: Any, **kwargs: Any) -> Any:
        return self.model.pick_cards(*args, **kwargs)


def _wsl_gateway_ip() -> str | None:
    """Returns Windows host gateway IP when running under WSL2 NAT, else None."""
    try:
        if "microsoft" not in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower():
            return None
        for line in Path("/proc/net/route").read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            cols = line.strip().split()
            if len(cols) >= 3 and cols[1] == "00000000":
                gw_hex = cols[2]
                b = bytes.fromhex(gw_hex)
                if len(b) == 4:
                    return ".".join(str(x) for x in b[::-1])
    except Exception:
        pass
    return None


def _candidate_hosts(host_arg: str) -> list[str]:
    if host_arg and host_arg.lower() != "auto":
        return [host_arg]
    hosts = ["127.0.0.1"]
    gw = _wsl_gateway_ip()
    if gw and gw not in hosts:
        hosts.append(gw)
    return hosts


def discover_best_checkpoint(weights_root: Path = WEIGHTS_ROOT) -> Path:
    """Finds the best verified checkpoint (defaults to `vine_vine_stage2_h0_v1/last.pt` if present)."""
    if not weights_root.exists():
        raise FileNotFoundError(f"Weights directory not found: {weights_root}")

    verified = weights_root / "vine_vine_stage2_h0_v1" / "last.pt"
    if verified.is_file():
        return verified

    for prefix in ("vine_", "exit_", "rl_", "critic_", "cw_", "bc_"):
        for fname in ("best.pt", "last.pt"):
            cands = [p for p in weights_root.glob(f"{prefix}*/{fname}") if p.is_file()]
            if cands:
                cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return cands[0]

    any_pt = [p for p in weights_root.rglob("*.pt") if p.is_file()]
    if any_pt:
        any_pt.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return any_pt[0]

    raise FileNotFoundError(f"No .pt checkpoints found under {weights_root}")


def _mask_to_lua_cards(mask: int) -> list[int]:
    """Converts a 0-based bitmask into 1-based Lua `G.hand.cards` indices."""
    return [i + 1 for i in range(32) if (mask >> i) & 1]


def code_to_lua_action(code: str) -> dict[str, Any]:
    """Converts a canonical `antezero_sim` text code into a 1-based `agent_bridge.lua` action dict."""
    toks = code.strip().split()
    if not toks:
        raise ValueError("Empty action code")
    op = toks[0]
    args = [int(t) for t in toks[1:]]

    if op == "select":
        return {"type": "select_blind"}
    if op == "skip":
        return {"type": "skip_blind"}
    if op == "reroll_boss":
        return {"type": "reroll_boss"}
    if op == "play":
        return {"type": "play", "cards": _mask_to_lua_cards(args[0])}
    if op == "discard":
        return {"type": "discard", "cards": _mask_to_lua_cards(args[0])}
    if op == "use":
        out: dict[str, Any] = {"type": "use", "index": args[0] + 1}
        cards = _mask_to_lua_cards(args[1]) if len(args) > 1 else []
        if cards:
            out["cards"] = cards
        return out
    if op == "sell_joker":
        return {"type": "sell_joker", "index": args[0] + 1}
    if op == "sell_consumable":
        return {"type": "sell_consumable", "index": args[0] + 1}
    if op == "move_joker":
        return {"type": "move_joker", "from": args[0] + 1, "to": args[1] + 1}
    if op == "move_hand":
        return {"type": "move_hand", "from": args[0] + 1, "to": args[1] + 1}
    if op == "sort":
        return {"type": "sort_hand", "by": "suit" if (args and args[0] == 1) else "rank"}
    if op == "buy":
        return {"type": "buy", "index": args[0] + 1}
    if op == "buy_use":
        out = {"type": "buy_and_use", "index": args[0] + 1}
        cards = _mask_to_lua_cards(args[1]) if len(args) > 1 else []
        if cards:
            out["cards"] = cards
        return out
    if op == "redeem":
        return {"type": "redeem", "index": args[0] + 1}
    if op == "open":
        return {"type": "open", "index": args[0] + 1}
    if op == "reroll":
        return {"type": "reroll"}
    if op == "end_shop":
        return {"type": "end_shop"}
    if op == "cash_out":
        return {"type": "cash_out"}
    if op == "pick":
        out = {"type": "pick", "index": args[0] + 1}
        cards = _mask_to_lua_cards(args[1]) if len(args) > 1 else []
        if cards:
            out["cards"] = cards
        return out
    if op == "skip_pack":
        return {"type": "skip_pack"}
    raise ValueError(f"Unsupported action code: {code!r}")


class ModRPCClient:
    """Minimal stdlib HTTP JSON-RPC 2.0 client for `balatro_mod/src/agent_bridge.lua`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 12346, timeout: float = 35.0) -> None:
        self.url = f"http://{host}:{int(port)}/"
        self.timeout = float(timeout)
        self._req_id = 0

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data and data["error"] is not None:
            raise RuntimeError(data["error"].get("message", str(data["error"])))
        return data.get("result") or {}


def _fmt_card(card_dict: dict[str, Any]) -> str:
    raw = str(card_dict.get("card", "?"))
    if "_" in raw:
        s, r = raw.split("_", 1)
        return f"{r}{_SUIT_GLYPH.get(s, s)}"
    return raw


@torch.no_grad()
def choose_action_with_diagnostics(
    net,
    env: BalatroEnv,
    info: dict[str, Any],
    device: torch.device,
    *,
    greedy: bool = True,
    temperature: float = 1.0,
    amp: bool = True,
) -> tuple[int, list[int], float, float, str]:
    """Runs the policy on the current `env` state and returns `(action_id, picks, conf, value, top3_str)`."""
    mask_np = info["action_mask"]
    legal_idxs = np.flatnonzero(mask_np)
    if len(legal_idxs) == 0:
        raise RuntimeError("No legal actions available in current state")

    # Single forced parameter-free action (e.g. bare RoundEval CashOut)
    if len(legal_idxs) == 1:
        a0 = int(legal_idxs[0])
        vi = int(net.model.sel_vmap[a0].item())
        if vi < 0:
            return a0, [], 1.0, float("nan"), f"1. {ACTIONS[a0]} 100% (forced)"

    x = torch.from_numpy(env.full_obs[None]).to(device)
    mask_t = torch.from_numpy(mask_np[None]).to(device)
    spec_t = torch.from_numpy(info["sel_spec"][None]).to(device).long()
    hctx_t = torch.from_numpy(info["hand_ctx"][None]).to(device)
    use_amp = bool(amp and device.type == "cuda")

    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        out = net.model(x, extra=True)
        logits = out[0]
        lp_a, _ = net.model.action_dist(logits, out[3], mask_t)
        val_t = net.model.predict_value_oof(x, amp=use_amp)

    probs = lp_a[0].exp()
    if greedy or temperature <= 0.0:
        a_t = lp_a.argmax(-1)
    else:
        scaled = (lp_a / float(temperature)).masked_fill(~mask_t, -1e9)
        a_t = torch.multinomial(torch.softmax(scaled, dim=-1), 1, True).squeeze(1)

    a_id = int(a_t[0].item())
    conf = float(probs[a_id].item())
    val = float(val_t[0].float().item())

    # Top-3 legal actions for the live HUD banner
    k = min(3, len(legal_idxs))
    top_p, top_i = probs.topk(k)
    top3_parts = [
        f"{rank}. {ACTIONS[int(ai.item())]} {float(pi.item()):.0%}"
        for rank, (pi, ai) in enumerate(zip(top_p, top_i), 1)
        if float(pi.item()) >= 0.005
    ]
    top3_str = "  ".join(top3_parts)

    # Decode card/joker picks (via RustMaskGate when selected, else pointer decoder)
    pk_t, _, _, _ = net.model.decode_action_picks(
        x,
        a_t,
        spec_t,
        hctx_t,
        info["hand_ctx"][None],
        out[2],
        out[3],
        out[4],
        out[5],
        amp=use_amp,
        pick_fn=net.pick_roll,
        greedy=bool(greedy or temperature <= 0.0),
        record=False,
    )
    picks = [int(v) for v in pk_t[0].tolist() if int(v) >= 0]
    return a_id, picks, conf, val, top3_str


def _load_model(weights_path: Path, device: torch.device, preset: str | None) -> tuple[Any, str]:
    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    groups, _ = obs_layout()
    model, _mc, _ex = load_checkpoint(str(weights_path), groups, device)
    model.eval()
    net = _NetWrap(model)
    label = f"{weights_path.parent.name}/{weights_path.name}"
    if "epoch" in ck:
        label += f" (ep {ck['epoch']})"
    elif "update" in ck:
        label += f" (upd {ck['update']})"
    return net, label


def _joker_reorder_state_sig(state_dict: dict[str, Any]) -> tuple[Any, ...]:
    """Fingerprint of decision state invariant to joker order (resets `jokers_reordered` on any real state change)."""
    return (
        state_dict.get("state"),
        state_dict.get("ante"),
        state_dict.get("round"),
        state_dict.get("hands_left"),
        state_dict.get("discards_left"),
        state_dict.get("dollars"),
        state_dict.get("chips"),
        len(state_dict.get("jokers") or ()),
        len(state_dict.get("hand") or ()),
        len(state_dict.get("shop_jokers") or ()),
        len(state_dict.get("pack_cards") or ()),
    )


def _apply_jokers_reordered_flag(env: BalatroEnv, info: dict[str, Any]) -> None:
    """Mirrors Rust sim's `jokers_reordered=true` mask and `macro_ctx[7]` feature after a reorder."""
    reorder_idx = ACTION_INDEX["REORDER_JOKERS"]
    mask = info["action_mask"]
    if mask[reorder_idx] and int(mask.sum()) > 1:
        mask[reorder_idx] = False
    for name, off, _r, c in env.groups:
        if name == "macro_ctx" and c > 7:
            env.obs_buffer[off + 7] = 1.0
            break


def _compact_card_names(items: list[dict[str, Any]] | None) -> list[str]:
    out: list[str] = []
    for it in items or ():
        if isinstance(it, dict):
            out.append(str(it.get("key") or it.get("name") or it.get("card") or "?"))
    return out


def run_live_loop(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    auto_mode = str(args.weights).lower() == "auto"
    weights_path = discover_best_checkpoint() if auto_mode else Path(args.weights)
    last_mtime = weights_path.stat().st_mtime
    net, model_label = _load_model(weights_path, device, args.preset)
    hosts = _candidate_hosts(args.host)
    client = ModRPCClient(host=hosts[0], port=args.port)
    host_idx = 0
    log_path = Path(args.log_jsonl) if getattr(args, "log_jsonl", "") else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[LivePlay] Loaded {model_label} on {device} (reorder_mask={bool(args.reorder_mask)})", flush=True)
    print(f"[LivePlay] Connecting to Balatro mod (hosts={hosts}, port={args.port}) ...", flush=True)
    if log_path is not None:
        print(f"[LivePlay] Step notes log -> {log_path}", flush=True)
    print("[LivePlay] In Balatro: load ANY seed/deck/stake and press F9 (Play/Pause), F10 (Speed), F11 (Step 1), F8 (HUD).", flush=True)

    reorder_mask = bool(args.reorder_mask)
    env = BalatroEnv(record=True, reorder_mask=reorder_mask, disable_softlocks=False)
    searcher = None
    if getattr(args, "search", False):
        from .reinforcement.search import Run95RoundSearch

        searcher = Run95RoundSearch(
            net,
            device,
            gate=args.search_gate,
            final=args.search_final,
            samples=args.search_samples,
            endgame=args.search_endgame,
            shop_search=getattr(args, "search_shop", False),
            shop_horizon_blinds=getattr(args, "search_shop_horizon", 4),
            reorder_mask=reorder_mask,
            amp=not args.no_bf16,
        )
        print(
            f"[LivePlay] RoundSearch ENABLED (gate={args.search_gate}, final={args.search_final}, endgame={args.search_endgame})",
            flush=True,
        )
    connected_once = False
    last_check_weights = time.perf_counter()
    last_run_tag = ""
    dec_id = 0
    jokers_reordered = False
    jokers_reordered_sig: tuple[Any, ...] | None = None

    try:
        while True:
            # Hot-reload newer best checkpoint while watching training progress
            if (auto_mode or args.watch_weights) and (time.perf_counter() - last_check_weights) > 10.0:
                last_check_weights = time.perf_counter()
                try:
                    cand = discover_best_checkpoint() if auto_mode else weights_path
                    mt = cand.stat().st_mtime
                    if cand != weights_path or mt > last_mtime + 0.5:
                        weights_path, last_mtime = cand, mt
                        net, model_label = _load_model(weights_path, device, args.preset)
                        if searcher is not None:
                            searcher.net = net
                            searcher.model = net.model
                        print(f"[LivePlay] Hot-reloaded newer checkpoint: {model_label}", flush=True)
                except Exception:
                    pass

            try:
                st = client.call("status", {"hud": {"model": model_label}})
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                if connected_once:
                    print("[LivePlay] Lost connection to Balatro; waiting to reconnect...", flush=True)
                    connected_once = False
                if len(hosts) > 1:
                    host_idx = (host_idx + 1) % len(hosts)
                    client = ModRPCClient(host=hosts[host_idx], port=args.port)
                time.sleep(0.5)
                continue
            except Exception as exc:
                print(f"[LivePlay] Status error: {exc}", flush=True)
                time.sleep(0.5)
                continue

            if not connected_once:
                print(f"[LivePlay] Connected to Balatro ({client.url})! Press F9 (Play/Pause) or F11 (Step 1).", flush=True)
                connected_once = True

            want_step = bool(st.get("active") or st.get("step_once"))
            if not want_step or not st.get("in_run") or st.get("paused") or st.get("win_screen"):
                time.sleep(0.15)
                continue
            if st.get("state") == "GAME_OVER":
                time.sleep(0.25)
                continue
            if not st.get("settled"):
                time.sleep(0.08)
                continue

            run_tag = f"{st.get('seed', '')}:{st.get('back', '')}:s{st.get('stake', 1)}"
            if run_tag != last_run_tag:
                last_run_tag = run_tag
                jokers_reordered = False
                jokers_reordered_sig = None
                print(
                    f"\n=== Watching Run: seed={st.get('seed')} deck={st.get('back')} stake={st.get('stake')} ===",
                    flush=True,
                )

            try:
                res_state = client.call("state", {"settle": True, "timeout": 15.0})
                state_json = res_state["state_json"]
                state_dict = json.loads(state_json)
            except Exception as exc:
                print(f"[LivePlay] Failed to fetch state: {exc}", flush=True)
                time.sleep(0.4)
                continue

            if state_dict.get("state") == "GAME_OVER":
                time.sleep(0.3)
                continue

            state_sig = _joker_reorder_state_sig(state_dict)
            if jokers_reordered and state_sig != jokers_reordered_sig:
                jokers_reordered = False
                jokers_reordered_sig = None

            try:
                _, info = env.load_state_json(state_json, auto_advance=False)
                if jokers_reordered:
                    _apply_jokers_reordered_flag(env, info)
                if searcher is not None and not args.sample:
                    dec = searcher.decide(env, info, decision_id=dec_id)
                    dec_id += 1
                    a_id, picks, conf, val, top3_str = dec.action, dec.picks, dec.confidence, dec.value, dec.top3_str
                    if dec.overrode_greedy:
                        top3_str = f"[SEARCH {dec.note}] {top3_str}"
                else:
                    a_id, picks, conf, val, top3_str = choose_action_with_diagnostics(
                        net,
                        env,
                        info,
                        device,
                        greedy=not args.sample,
                        temperature=args.temperature,
                        amp=not args.no_bf16,
                    )
                lua_codes = translate_action_to_lua_codes(state_json, a_id, picks, disable_softlocks=False)
            except Exception as exc:
                msg = f"sim/policy error: {exc}"
                print(f"[LivePlay] {msg}", flush=True)
                try:
                    client.call("hud", {"error_msg": msg})
                except Exception:
                    pass
                time.sleep(1.0)
                continue

            act_name = ACTIONS[a_id]
            if act_name == "REORDER_JOKERS":
                jokers_reordered = True
                jokers_reordered_sig = state_sig
                if not lua_codes:
                    # Identity reorder (jokers already in chosen order): immediately re-decide with REORDER_JOKERS masked
                    continue
            else:
                jokers_reordered = False
                jokers_reordered_sig = None

            if not lua_codes:
                time.sleep(0.2)
                continue

            # Format human-readable action & picked cards for both terminal and in-game HUD
            hand_list = state_dict.get("hand") or []
            pick_note = ""
            picked_cards: list[str] = []
            if picks:
                if act_name == "REORDER_JOKERS":
                    pick_note = " " + str(picks)
                else:
                    picked_cards = [_fmt_card(hand_list[i]) for i in picks if i < len(hand_list)]
                    pick_note = " [" + " ".join(picked_cards) + "]"

            run_num = max(1, int(st.get("run_num") or 1))
            next_step_num = int(st.get("step_num") or 0) + 1
            step_id = f"{run_num}-{next_step_num}"
            val_str = f"Pwin={val:.1%}" if math.isfinite(val) else ""
            action_label = f"{act_name}{pick_note} ({conf:.0%})"
            print(
                f"  [{step_id:6s} | A{state_dict.get('ante')} R{state_dict.get('round')} ${state_dict.get('dollars', 0):.0f} "
                f"{state_dict.get('state'):14s}] {action_label:34s} {val_str:11s} | {top3_str} -> {lua_codes}",
                flush=True,
            )

            hud_payload = {
                "model": model_label,
                "step_id": step_id,
                "last_action": action_label,
                "confidence": f"{conf:.0%}",
                "value": val_str,
                "top3": top3_str,
                "error_msg": "",
            }

            if log_path is not None:
                try:
                    rec = {
                        "ts": time.time(),
                        "step_id": step_id,
                        "run_num": run_num,
                        "step_num": next_step_num,
                        "weights": str(weights_path),
                        "seed": state_dict.get("seed"),
                        "deck": state_dict.get("back"),
                        "stake": state_dict.get("stake"),
                        "ante": state_dict.get("ante"),
                        "round": state_dict.get("round"),
                        "dollars": state_dict.get("dollars"),
                        "state": state_dict.get("state"),
                        "action": act_name,
                        "picks": picks,
                        "pick_cards": picked_cards,
                        "lua_codes": lua_codes,
                        "conf": round(conf, 4),
                        "p_win": round(val, 4) if math.isfinite(val) else None,
                        "top3": top3_str,
                        "hand": [_fmt_card(c) for c in hand_list],
                        "jokers": _compact_card_names(state_dict.get("jokers")),
                        "consumables": _compact_card_names(state_dict.get("consumables")),
                        "shop_jokers": _compact_card_names(state_dict.get("shop_jokers")),
                    }
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                except Exception:
                    pass

            # Execute translated native Lua sequence (usually 1 action; move_hand/move_joker may emit multiple)
            step_once_mode = bool(st.get("step_once"))
            for idx_c, code in enumerate(lua_codes):
                lua_act = code_to_lua_action(code)
                is_last = idx_c == len(lua_codes) - 1
                try:
                    client.call(
                        "act",
                        {
                            "action": lua_act,
                            "hud": hud_payload,
                            "step_id": step_id,
                            "run_num": run_num,
                            "step_num": next_step_num,
                            "count_step": (idx_c == 0),
                            "settle": True,
                            "consume_step_once": step_once_mode and is_last,
                            "timeout": 25.0,
                        },
                    )
                except Exception as exc:
                    print(f"[LivePlay] Action {code!r} rejected by game: {exc}", flush=True)
                    break

            delay = float(st.get("delay", 0.5))
            if delay > 0.0 and not step_once_mode:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\n[LivePlay] Stopped by user.", flush=True)
    finally:
        if searcher is not None:
            searcher.close()
        env.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Watch your trained Balatro agent play live inside Balatro.")
    p.add_argument(
        "--weights",
        default="auto",
        help="Path to checkpoint .pt file, or 'auto' to pick the latest best RL > CW > BC checkpoint.",
    )
    p.add_argument("--preset", default=None, help="Override model preset (inferred from checkpoint by default).")
    p.add_argument("--host", default="auto", help="Bridge host ('auto' tries 127.0.0.1 then WSL2 Windows gateway).")
    p.add_argument("--port", type=int, default=12346)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sample", action="store_true", help="Sample from policy instead of greedy argmax.")
    p.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature when --sample is set.")
    p.add_argument("--watch-weights", action="store_true", help="Hot-reload checkpoint if updated on disk.")
    p.add_argument("--reorder-mask", action="store_true", default=True, help="Mask provably neutral joker reorders (default True).")
    p.add_argument("--no-reorder-mask", dest="reorder_mask", action="store_false", help="Disable reorder mask.")
    p.add_argument("--log-jsonl", default="tools/live_watch_log.jsonl", help="Path to append structured step logs keyed by step_id.")
    p.add_argument("--search", action="store_true", help="Enable risk-gated determinized RoundSearch lookahead.")
    p.add_argument("--search-endgame", action="store_true", help="Also run lookahead in Ante 8 shops/packs.")
    p.add_argument("--search-shop", action="store_true", help="Enable Phase 4 value-bootstrapped Gumbel shop search.")
    p.add_argument("--search-shop-horizon", type=int, default=4)
    p.add_argument("--search-gate", type=int, default=16)
    p.add_argument("--search-final", type=int, default=32)
    p.add_argument("--search-samples", type=int, default=12)
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_live_loop(parse_args())

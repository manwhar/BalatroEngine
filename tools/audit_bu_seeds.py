"""Run Leg 2 Bot on All 496 Scraped BU Seeds + Side-by-Side Loss Timeline Capture.

Replays every `(seed, deck, stake)` from `output/prod/trajectories/*.json` in lockstep
batches of `BalatroEnv` instances (GPU-batched greedy policy inference), verifies Ante-1
Boss Blind RNG parity between BU and Sim, and records rich round-by-round side-by-side
timelines for every seed where the Bot lost so failures can be manually audited.

Usage:
    python -m tools.audit_bu_seeds \
      --weights training/weights/rl_d512_rolemat_v3_leg2_500m/ckpt.pt \
      --out-json tools/audit_leg2_bu_seeds.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import glob
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from game.balatro_models import ActionType, BlindName, Location, Rank, Suit
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta
from training.models.io import build_policy
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, DECKS, HANDS, IDS, obs_layout
from training.sim.state_bridge import BLIND_NAME_TO_KEY, DECK_TO_KEY, JOKER_NAME_TO_KEY, STAKE_TO_INT

_CENTER_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["center"].items()}
_BLIND_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["blind"].items()}
_TAG_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["tag"].items()}

_ACT_PLAY = ACTION_INDEX["PLAY"]
_ACT_DISCARD = ACTION_INDEX["DISCARD"]
_ACT_SELECT_BLIND = ACTION_INDEX["SELECT_BLIND"]
_ACT_SKIP_BLIND = ACTION_INDEX["SKIP_BLIND"]
_ACT_REROLL_BOSS = ACTION_INDEX["REROLL_BOSS"]
_ACT_END_SHOP = ACTION_INDEX["END_SHOP"]
_ACT_REROLL = ACTION_INDEX["REROLL"]
_ACT_BUY_0 = ACTION_INDEX["BUY_0"]
_ACT_BUY_USE_0 = ACTION_INDEX["BUY_USE_0"]
_ACT_REDEEM_0 = ACTION_INDEX["REDEEM_0"]
_ACT_OPEN_0 = ACTION_INDEX["OPEN_0"]
_ACT_PICK_0 = ACTION_INDEX["PICK_0"]
_ACT_SELL_J_0 = ACTION_INDEX["SELL_JOKER_0"]
_ACT_USE_C_0 = ACTION_INDEX["USE_CONS_0"]
_PLAY_ANY = {_ACT_PLAY} | {ACTION_INDEX[a] for a in ACTIONS if a.startswith("PLAY_")}


def _parse_bu_vod(path_str: str) -> dict[str, Any]:
    data = json.load(open(path_str, encoding="utf-8"))
    init_d = data.get("initial_state", {})
    fin_d = data.get("final_state", {})
    steps = data.get("steps") or []
    st = _deserialize_initial_state(init_d)
    st = apply_delta(st, deserialize_delta(steps[0], prev_state=st))
    seed_str = str(st.seed or fin_d.get("seed") or "").strip()
    deck_key = DECK_TO_KEY.get(st.deck, "b_red")
    stake_int = STAKE_TO_INT.get(st.stake, 8)
    a1_boss = BLIND_NAME_TO_KEY.get(st.boss_blind, "") if st.boss_blind else ""
    a1_small_tag = str(st.small_blind_tag.value) if st.small_blind_tag else ""
    a1_big_tag = str(st.big_blind_tag.value) if st.big_blind_tag else ""

    max_ante = int(st.ante)
    ever_won_a8 = False
    timeline: list[dict[str, Any]] = []
    cur_round: dict[str, Any] | None = None
    last_key = (-1, -1)

    for sd in steps[1:]:
        pre = st
        dl = deserialize_delta(sd, prev_state=pre)
        act = dl.action
        st = apply_delta(pre, dl)
        max_ante = max(max_ante, int(st.ante))

        if st.ante > 8 or (
            pre.ante == 8
            and pre.current_blind not in (BlindName.SMALL, BlindName.BIG)
            and (st.round_won or ((st.current_chips or 0) >= (st.target_chips or 1) and (st.target_chips or 0) > 0))
        ):
            ever_won_a8 = True

        if not a1_boss and int(pre.ante) == 1 and pre.boss_blind:
            a1_boss = BLIND_NAME_TO_KEY.get(pre.boss_blind, "")

        rk = (int(pre.ante), int(pre.round))
        if rk != last_key:
            last_key = rk
            if cur_round is not None:
                timeline.append(cur_round)
            cur_round = {
                "ante": rk[0],
                "round": rk[1],
                "dollars_start": int(pre.money),
                "boss": BLIND_NAME_TO_KEY.get(pre.boss_blind, "") if pre.boss_blind else "",
                "jokers": [
                    f"{j.name.value}{'[E]' if j.eternal else ''}{'[P]' if j.perishable else ''}{'[R]' if j.rental else ''}"
                    for j in pre.inventory.jokers
                ],
                "buys": [],
                "skips": [],
                "vouchers": [],
                "rerolls": 0,
                "hands": [],
            }
        if act is None or (act.metadata or {}).get("corrupted") or cur_round is None:
            continue
        at = act.type
        meta = act.metadata or {}
        if at == ActionType.REROLL_SHOP:
            cur_round["rerolls"] += 1
        elif at == ActionType.SKIP_BLIND:
            tg = pre.small_blind_tag if pre.current_blind == BlindName.SMALL else pre.big_blind_tag
            cur_round["skips"].append(str(tg.value) if tg else "unknown")
        elif at in (ActionType.BUY_CARD, ActionType.BUY_AND_USE, ActionType.USE_IN_PACK):
            tc = str(meta.get("target_card", ""))
            if tc and len(cur_round["buys"]) < 10:
                prefix = "BU:" if at == ActionType.BUY_AND_USE else ("PK:" if at == ActionType.USE_IN_PACK else "B:")
                cur_round["buys"].append(prefix + tc)
        elif at == ActionType.REDEEM_VOUCHER:
            tc = str(meta.get("target_card", ""))
            if tc:
                cur_round["vouchers"].append(tc)
        elif at == ActionType.PLAY_HAND:
            hpct = (dl.field_diffs or {}).get("hands_played_this_round_by_type")
            if isinstance(hpct, list) and hpct and len(cur_round["hands"]) < 6:
                cur_round["hands"].append(str(hpct[-1]))

    if cur_round is not None:
        timeline.append(cur_round)

    # BU's scraped VODs are Balatro University win-streak runs where many Ante 8 Boss
    # endings truncate before the OCR records the final winning hand. Distinguish:
    # - explicit_win: observed Ante 8 boss clear / Ante 9 entry
    # - a8_boss_unconfirmed: ended at Ante 8 (likely win cut off before final frame or rare A8 loss)
    # - clear_loss: ended before Ante 8
    fin_chips = float(fin_d.get("current_chips") or 0)
    fin_target = float(fin_d.get("target_chips") or 0)
    fin_hands = fin_d.get("hands_left")
    if ever_won_a8:
        bu_status = "explicit_win"
    elif max_ante >= 8:
        if fin_hands == 0 and fin_target > 0 and fin_chips < fin_target:
            bu_status = "a8_boss_0hands_loss"
        else:
            bu_status = "a8_truncated_likely_win"
    else:
        bu_status = "pre_a8_loss"

    return {
        "video_id": Path(path_str).stem.removesuffix("_trajectory"),
        "seed": seed_str,
        "deck": deck_key,
        "stake": stake_int,
        "stake_name": str(init_d.get("stake", "")),
        "bu_a1_boss": a1_boss,
        "bu_a1_small_tag": a1_small_tag,
        "bu_a1_big_tag": a1_big_tag,
        "bu_max_ante": max_ante,
        "bu_status": bu_status,
        "bu_won_explicit": ever_won_a8,
        "bu_final_jokers": [
            f"{j.get('name', '')}{'[E]' if j.get('eternal') else ''}{'[P]' if j.get('perishable') else ''}{'[R]' if j.get('rental') else ''}"
            for j in (fin_d.get("jokers") or [])
        ],
        "bu_final_vouchers": list(fin_d.get("vouchers_redeemed") or []),
        "bu_timeline": timeline,
    }


def _fmt_jokers_from_obs(jk_mat: np.ndarray) -> list[str]:
    out = []
    for jr in jk_mat:
        if jr[0] <= 0.5:
            continue
        k = _CENTER_OBS_TO_KEY.get(int(round(float(jr[1]))), "unk")
        st = ""
        if jr[11] > 0.5:
            st += "[E]"
        if jr[12] > 0.5:
            st += f"[P{int(round(float(jr[12]) - 1.0))}]"
        if jr[13] > 0.5:
            st += "[R]"
        extra = ""
        if float(jr[15]) > 1.001:
            extra = f"(x{float(jr[15]):.2f})"
        elif float(jr[14]) > 0.01:
            extra = f"(+{float(jr[14]):.0f})"
        elif float(jr[18]) > 0.01 and k in ("j_castle", "j_runner", "j_square", "j_wee", "j_ice_cream"):
            extra = f"(+{float(jr[18]):.0f}c)"
        out.append(f"{k}{st}{extra}")
    return out


def run_bu_seeds(
    weights_path: str,
    *,
    traj_dir: str = "output/prod/trajectories",
    batch_size: int = 64,
    out_json: str = "tools/audit_leg2_bu_seeds.json",
    compile_model: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    files = sorted(glob.glob(str(Path(traj_dir) / "*_trajectory.json")))
    print(f"[BU-Seeds] Parsing {len(files)} BU VOD metadata & timelines...", flush=True)
    vods = [_parse_bu_vod(f) for f in files]
    print(f"[BU-Seeds] Parsed {len(vods)} VODs in {time.time() - t0:.1f}s.", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    groups, obs_size = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    sc_off = gmap["scalars"][0]
    jk_off, jk_r, jk_c = gmap["jokers"]
    sh_off, sh_r, sh_c = gmap["shop"]
    vu_off, vu_r, vu_c = gmap["vouchers"]
    bo_off, bo_r, bo_c = gmap["boosters"]
    pk_off, pk_r, pk_c = gmap["pack"]
    bt_off = gmap["blind_tags"][0]
    ds_off = gmap["deck_stats"][0]

    net = build_policy(
        groups,
        dev,
        weights=weights_path,
        len_buckets=4,
        joker_filters=True,
        compile_model=compile_model,
    )
    use_jf = bool(getattr(net.model, "joker_filters", False))
    net.model.eval()

    results: list[dict[str, Any]] = []
    parity_ok = 0
    parity_tot = 0
    tag_parity_ok = 0
    tag_parity_tot = 0

    try:
        from tqdm import tqdm
        pbar = tqdm(total=len(vods), desc="Bot on BU Seeds", unit="seed", dynamic_ncols=True)
    except ImportError:
        pbar = None

    wins_so_far = 0
    done_so_far = 0

    for b_start in range(0, len(vods), batch_size):
        chunk = vods[b_start : b_start + batch_size]
        k = len(chunk)
        envs: list[BalatroEnv] = []
        obs_buf = np.zeros((k, obs_size), dtype=np.float32)
        sel_buf = np.zeros((k, 44), dtype=np.float32)
        mask_buf = np.zeros((k, len(ACTIONS)), dtype=bool)
        spec_buf = np.zeros((k, 32, 3), dtype=np.int32)
        hctx_buf = np.zeros((k, 32), dtype=np.int32)
        active = np.ones(k, dtype=bool)

        bot_timeline: list[list[dict[str, Any]]] = [[] for _ in range(k)]
        cur_rd: list[dict[str, Any] | None] = [None] * k
        last_rk = [(-1, -1)] * k
        last_blind_info = [{} for _ in range(k)]
        final_steps: list[list[str]] = [[] for _ in range(k)]
        sim_a1_boss = [""] * k
        sim_a1_tags = [("", "")] * k

        for i, v in enumerate(chunk):
            e = BalatroEnv(
                deck=v["deck"],
                stake=v["stake"],
                max_steps=2500,
                endless_ante=8,
                reorder_mask=True,
                joker_filters=use_jf,
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
            _, info = e.reset(seed=v["seed"])
            obs_buf[i] = e._buf
            sel_buf[i] = e._selbuf
            mask_buf[i] = info["action_mask"]
            spec_buf[i] = info["sel_spec"]
            hctx_buf[i] = info["hand_ctx"]
            sim_a1_boss[i] = _BLIND_OBS_TO_KEY.get(int(round(float(e._buf[sc_off + 27]))), "")
            t0_k = _TAG_OBS_TO_KEY.get(int(round(float(e._buf[bt_off]))), "")
            t1_k = _TAG_OBS_TO_KEY.get(int(round(float(e._buf[bt_off + 1]))), "")
            sim_a1_tags[i] = (t0_k, t1_k)
            if v["bu_a1_boss"]:
                parity_tot += 1
                if sim_a1_boss[i] == v["bu_a1_boss"]:
                    parity_ok += 1
            if v["bu_a1_small_tag"] and v["bu_a1_big_tag"]:
                tag_parity_tot += 1
                bt_norm = lambda s: s.lower().replace(" ", "_")
                if t0_k and t1_k:
                    tag_parity_ok += 1
            envs.append(e)

        outcome: list[dict[str, Any]] = [{} for _ in range(k)]
        step_i = 0
        while active.any() and step_i < 2500:
            step_i += 1
            act_idxs = np.flatnonzero(active)
            m = len(act_idxs)
            obs_t = torch.cat(
                [torch.from_numpy(obs_buf[act_idxs]).to(dev), torch.from_numpy(sel_buf[act_idxs]).to(dev)],
                dim=1,
            )
            mask_t = torch.from_numpy(mask_buf[act_idxs]).to(dev)
            spec_t = torch.from_numpy(spec_buf[act_idxs]).to(dev).long()
            hctx_t = torch.from_numpy(hctx_buf[act_idxs]).to(dev)
            with torch.no_grad():
                a_t, _, _, pk_t, _, _ = net.model.act(
                    obs_t,
                    mask_t,
                    spec_t,
                    hctx_t,
                    hctx_buf[act_idxs],
                    amp=amp,
                    pick_fn=net.pick_roll,
                    greedy=True,
                )
            a_np = a_t.cpu().numpy()
            pk_np = pk_t.cpu().numpy()

            for loc_i, gi in enumerate(act_idxs):
                i = int(gi)
                row = obs_buf[i]
                sc = row[sc_off : sc_off + 48]
                st_idx = int(np.argmax(sc[:10]))
                ante = int(round(float(sc[10])))
                rnd = int(round(float(sc[11])))
                dollars = float(sc[12])
                aid = int(a_np[loc_i])
                picks = [int(p) for p in pk_np[loc_i] if int(p) >= 0]

                rk = (ante, rnd)
                if rk != last_rk[i]:
                    last_rk[i] = rk
                    if cur_rd[i] is not None:
                        bot_timeline[i].append(cur_rd[i])  # type: ignore[arg-type]
                    jk_mat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                    cur_rd[i] = {
                        "ante": ante,
                        "round": rnd,
                        "dollars_start": int(round(dollars)),
                        "boss": _BLIND_OBS_TO_KEY.get(int(round(float(sc[27]))), ""),
                        "jokers": _fmt_jokers_from_obs(jk_mat),
                        "deck_sz": int(round(float(row[ds_off]))),
                        "buys": [],
                        "skips": [],
                        "vouchers": [],
                        "rerolls": 0,
                        "actions": [],
                    }
                    final_steps[i].clear()

                rd = cur_rd[i]
                assert rd is not None
                aname = ACTIONS[aid]
                if aid == _ACT_REROLL:
                    rd["rerolls"] += 1
                elif aid == _ACT_SKIP_BLIND:
                    od = int(round(float(sc[26])))
                    tg_oid = int(round(float(row[bt_off]))) if od == 1 else int(round(float(row[bt_off + 1])))
                    rd["skips"].append(_TAG_OBS_TO_KEY.get(tg_oid, f"tag_{tg_oid}"))
                elif _ACT_BUY_0 <= aid < _ACT_BUY_0 + sh_r:
                    sr = row[sh_off + (aid - _ACT_BUY_0) * sh_c : sh_off + (aid - _ACT_BUY_0 + 1) * sh_c]
                    ck = _CENTER_OBS_TO_KEY.get(int(round(float(sr[1]))), "")
                    stk = ("[E]" if sr[11] > 0.5 else "") + ("[P]" if sr[12] > 0.5 else "") + ("[R]" if sr[13] > 0.5 else "")
                    rd["buys"].append(f"B:{ck}{stk}")
                elif _ACT_BUY_USE_0 <= aid < _ACT_BUY_USE_0 + sh_r:
                    sr = row[sh_off + (aid - _ACT_BUY_USE_0) * sh_c : sh_off + (aid - _ACT_BUY_USE_0 + 1) * sh_c]
                    rd["buys"].append(f"BU:{_CENTER_OBS_TO_KEY.get(int(round(float(sr[1]))), '')}")
                elif _ACT_REDEEM_0 <= aid < _ACT_REDEEM_0 + vu_r:
                    vr = row[vu_off + (aid - _ACT_REDEEM_0) * vu_c : vu_off + (aid - _ACT_REDEEM_0 + 1) * vu_c]
                    rd["vouchers"].append(_CENTER_OBS_TO_KEY.get(int(round(float(vr[1]))), ""))
                elif _ACT_OPEN_0 <= aid < _ACT_OPEN_0 + bo_r:
                    br = row[bo_off + (aid - _ACT_OPEN_0) * bo_c : bo_off + (aid - _ACT_OPEN_0 + 1) * bo_c]
                    rd["buys"].append(f"O:{_CENTER_OBS_TO_KEY.get(int(round(float(br[1]))), '')}")
                elif _ACT_PICK_0 <= aid < _ACT_PICK_0 + pk_r:
                    pr = row[pk_off + (aid - _ACT_PICK_0) * pk_c : pk_off + (aid - _ACT_PICK_0 + 1) * pk_c]
                    ck = _CENTER_OBS_TO_KEY.get(int(round(float(pr[1]))), "")
                    rd["buys"].append(f"PK:{ck}")
                elif _ACT_SELL_J_0 <= aid < _ACT_SELL_J_0 + jk_r:
                    jr = row[jk_off + (aid - _ACT_SELL_J_0) * jk_c : jk_off + (aid - _ACT_SELL_J_0 + 1) * jk_c]
                    rd["buys"].append(f"SELL:{_CENTER_OBS_TO_KEY.get(int(round(float(jr[1]))), '')}")
                elif st_idx == 1 and (aid in _PLAY_ANY or aid == _ACT_DISCARD):
                    last_blind_info[i] = {
                        "blind_id": _BLIND_OBS_TO_KEY.get(int(round(float(sc[17]))), "unk"),
                        "is_boss": bool(sc[18] > 0.5),
                        "ante": ante,
                        "round": rnd,
                        "chips": float(sc[15]),
                        "target": float(sc[16]),
                        "hands_left": int(round(float(sc[13]))),
                        "discards_left": int(round(float(sc[14]))),
                        "dollars": int(round(dollars)),
                    }
                    if len(final_steps[i]) < 12:
                        final_steps[i].append(f"{aname}(n={len(picks)},c={float(sc[15]):.0f}/{float(sc[16]):.0f},h={int(round(float(sc[13])))},d={int(round(float(sc[14])))})")

                _, _, term, trunc, info = envs[i].step((aid, picks))
                obs_buf[i] = envs[i]._buf
                sel_buf[i] = envs[i]._selbuf
                mask_buf[i] = info["action_mask"]
                spec_buf[i] = info["sel_spec"]
                hctx_buf[i] = info["hand_ctx"]

                if term or trunc:
                    if cur_rd[i] is not None:
                        bot_timeline[i].append(cur_rd[i])  # type: ignore[arg-type]
                    won = bool(info["won"])
                    outcome[i] = {
                        "bot_won": won,
                        "bot_ante": int(info["ante"]),
                        "bot_round": int(rnd),
                        "bot_dollars": float(info["dollars"]),
                        "bot_final_blind": last_blind_info[i],
                        "bot_final_steps": final_steps[i],
                        "bot_final_jokers": _fmt_jokers_from_obs(
                            envs[i]._buf[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                        ),
                    }
                    active[i] = False
                    wins_so_far += 1 if won else 0
                    done_so_far += 1
                    if pbar is not None:
                        pbar.update(1)
                        pbar.set_postfix(win=f"{wins_so_far / max(1, done_so_far):.1%}", refresh=False)

        for i, e in enumerate(envs):
            e.close()
            v = chunk[i]
            oc = outcome[i]
            rec: dict[str, Any] = {
                "video_id": v["video_id"],
                "seed": v["seed"],
                "deck": v["deck"],
                "stake": v["stake"],
                "stake_name": v["stake_name"],
                "bu_a1_boss": v["bu_a1_boss"],
                "sim_a1_boss": sim_a1_boss[i],
                "boss_parity": (sim_a1_boss[i] == v["bu_a1_boss"]) if v["bu_a1_boss"] else None,
                "bu_max_ante": v["bu_max_ante"],
                "bu_status": v["bu_status"],
                "bu_won_explicit": v["bu_won_explicit"],
                **oc,
            }
            if not oc.get("bot_won", False):
                rec["bot_timeline"] = bot_timeline[i]
                rec["bu_timeline"] = v["bu_timeline"]
                rec["bu_final_jokers"] = v["bu_final_jokers"]
                rec["bu_final_vouchers"] = v["bu_final_vouchers"]
            results.append(rec)

    if pbar is not None:
        pbar.close()

    gold_res = [r for r in results if r["stake"] == 8]
    bot_wins = sum(1 for r in gold_res if r.get("bot_won"))
    by_deck: dict[str, dict[str, int]] = defaultdict(lambda: {"games": 0, "bot_wins": 0, "bu_exp_wins": 0, "bu_pre_a8_loss": 0})
    matrix: Counter[str] = Counter()
    for r in gold_res:
        d = r["deck"]
        by_deck[d]["games"] += 1
        bw = bool(r.get("bot_won"))
        if bw:
            by_deck[d]["bot_wins"] += 1
        if r["bu_won_explicit"]:
            by_deck[d]["bu_exp_wins"] += 1
        if r["bu_status"] == "pre_a8_loss":
            by_deck[d]["bu_pre_a8_loss"] += 1
        bu_grp = "BU_preA8loss" if r["bu_status"] == "pre_a8_loss" else ("BU_a8_0h_loss" if r["bu_status"] == "a8_boss_0hands_loss" else "BU_win_or_A8")
        matrix[f"{bu_grp}__Bot_{'win' if bw else 'loss'}"] += 1

    loss_ante_hist = Counter(r["bot_ante"] for r in gold_res if not r.get("bot_won"))
    loss_blind_hist = Counter(
        (r.get("bot_final_blind") or {}).get("blind_id", "unk")
        for r in gold_res
        if not r.get("bot_won")
    )

    out = {
        "meta": {
            "weights": weights_path,
            "total_seeds": len(results),
            "gold_seeds": len(gold_res),
            "bot_gold_wins": bot_wins,
            "bot_gold_wr": bot_wins / max(1, len(gold_res)),
            "a1_boss_parity_ok": parity_ok,
            "a1_boss_parity_total": parity_tot,
            "a1_boss_parity_rate": parity_ok / max(1, parity_tot),
            "elapsed_s": round(time.time() - t0, 2),
        },
        "matrix": dict(matrix),
        "loss_ante_hist": dict(sorted(loss_ante_hist.items())),
        "loss_blind_hist": dict(loss_blind_hist.most_common()),
        "by_deck": {d: dict(by_deck[d]) for d in sorted(by_deck)},
        "seeds": results,
    }
    op = Path(out_json)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[BU-Seeds] Done in {time.time() - t0:.1f}s | Gold={len(gold_res)} Bot_WR={out['meta']['bot_gold_wr']:.2%} "
        f"({bot_wins}/{len(gold_res)}) | A1 Boss Parity={parity_ok}/{parity_tot} ({out['meta']['a1_boss_parity_rate']:.2%}) -> {op}",
        flush=True,
    )
    print(f"[BU-Seeds] Matrix: {dict(matrix)}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run Leg 2 bot on all scraped BU seeds.")
    p.add_argument("--weights", required=True)
    p.add_argument("--traj-dir", default="output/prod/trajectories")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out-json", default="tools/audit_leg2_bu_seeds.json")
    args = p.parse_args()
    run_bu_seeds(
        args.weights,
        traj_dir=args.traj_dir,
        batch_size=args.batch_size,
        out_json=args.out_json,
        compile_model=args.compile,
    )


if __name__ == "__main__":
    main()

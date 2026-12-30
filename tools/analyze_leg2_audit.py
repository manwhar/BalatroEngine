"""Cross-reference analyzer for Leg 2 10k-game audit vs BU Gold Stake reference & 496 BU seeds.

Usage:
    python -m tools.analyze_leg2_audit \
      --bu tools/audit_leg2_bu_ref.json \
      --bot tools/audit_leg2_bot_10k.json \
      --seeds tools/audit_leg2_bu_seeds.json \
      --out-txt tools/audit_leg2_summary.txt
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from training.sim.env import DECKS, HANDS


def _bal_rate(by_deck: dict[str, Any], num_k: str, den_k: str, item_k: str) -> tuple[float, int, int]:
    vals = []
    tot_n = 0
    tot_d = 0
    for d in DECKS:
        dd = by_deck.get(d)
        if not dd:
            continue
        den = int(dd.get(den_k, {}).get(item_k, 0))
        num = int(dd.get(num_k, {}).get(item_k, 0))
        tot_n += num
        tot_d += den
        if den > 0:
            vals.append(num / den)
    bal = sum(vals) / len(vals) if vals else 0.0
    return bal, tot_n, tot_d


def _pct(n: int | float, d: int | float) -> str:
    return f"{100.0 * n / d:5.1f}%" if d > 0 else "  n/a "


def analyze(bu_path: str, bot_path: str, seeds_path: str) -> str:
    bu = json.loads(Path(bu_path).read_text(encoding="utf-8"))
    bot = json.loads(Path(bot_path).read_text(encoding="utf-8"))
    sd = json.loads(Path(seeds_path).read_text(encoding="utf-8")) if Path(seeds_path).exists() else None

    lines: list[str] = []
    out = lines.append

    bu_r = bu["raw"]
    bot_r = bot["raw"]
    bu_g = max(1, bu_r["games"])
    bot_g = max(1, bot_r["games"])

    out("=" * 96)
    out("LEG 2 WEAK-POINT AUDIT CROSS-REFERENCE (BOT 10K vs BU GOLD STAKE REF vs BU SEEDS)")
    out("=" * 96)
    out(f"BU Gold Stake VODs : {bu_r['games']} (raw WR={bu_r['win_rate']:.2%}, deck-bal={bu['meta']['balanced_win_rate']:.2%}, note: many A8 VODs truncate before final frame)")
    out(f"Bot 10k Gold Stake : {bot_r['games']} (WR={bot_r['win_rate']:.2%}, {bot_r['wins']}/{bot_r['games']}, {bot['meta']['games_per_s']:.2f} game/s, {bot['meta']['elapsed_s']:.0f}s)")
    if sd:
        m = sd["meta"]
        out(f"Bot on BU Seeds    : {m['gold_seeds']} Gold seeds, WR={m['bot_gold_wr']:.2%} ({m['bot_gold_wins']}/{m['gold_seeds']}), A1 Boss Parity={m['a1_boss_parity_ok']}/{m['a1_boss_parity_total']} ({m['a1_boss_parity_rate']:.1%})")
        out(f"  Outcome Matrix   : {sd['matrix']}")
        out(f"  Loss Ante Hist   : {sd['loss_ante_hist']}")

    # 1. Per-deck win rate & loss antes
    out("\n--- 1. PER-DECK BOT WINRATE (10K) & LOSS ANTE HISTOGRAM ---")
    out(f"Bot Loss Antes (10k): {dict(sorted((int(k), v) for k, v in bot_r['loss_antes'].items()))}")
    out(f"BU  Deck Counts     : {bu['meta']['deck_counts']}")
    for d in sorted(DECKS, key=lambda x: bot["by_deck"][x]["win_rate"]):
        bd = bot["by_deck"][d]
        bu_d_n = bu["meta"]["deck_counts"].get(d, 0)
        sd_line = ""
        if sd and d in sd["by_deck"]:
            sdd = sd["by_deck"][d]
            sd_line = f" | BU-seed={sdd['bot_wins']}/{sdd['games']} ({100*sdd['bot_wins']/max(1,sdd['games']):5.1f}%)"
        out(f"  {d:<13s} Bot={bd['win_rate']:6.2%} ({bd['wins']:3d}/{bd['games']:3d}) | BU_n={bu_d_n:2d}{sd_line}")

    # 2. Sticker rates & hygiene
    out("\n--- 2. JOKER STICKER PICKUP RATES & HYGIENE ---")
    stks = ["clean", "eternal", "perishable", "rental", "eternal+rental", "perishable+rental"]
    out(f"{'Sticker':<20s} {'BU_Shop%':>9s} {'Bot_Shop%':>10s} {'Diff':>7s} | {'BU_Pack%':>9s} {'Bot_Pack%':>10s} | {'BU_Rnd/g':>9s} {'Bot_Rnd/g':>10s}")
    for s in stks:
        bu_sb, bu_sn, bu_sd = _bal_rate(bu["by_deck"], "sticker_shop_bought", "sticker_shop_offered", s)
        bo_sn = bot_r["sticker_shop_bought"].get(s, 0)
        bo_sd = bot_r["sticker_shop_offered"].get(s, 0)
        bo_sb = bo_sn / max(1, bo_sd)
        bu_pb, bu_pn, bu_pd = _bal_rate(bu["by_deck"], "sticker_pack_picked", "sticker_pack_offered", s)
        bo_pn = bot_r["sticker_pack_picked"].get(s, 0)
        bo_pd = bot_r["sticker_pack_offered"].get(s, 0)
        bo_pb = bo_pn / max(1, bo_pd)
        bu_rg = bu_r["sticker_rounds_held"].get(s, 0) / bu_g
        bo_rg = bot_r["sticker_rounds_held"].get(s, 0) / bot_g
        out(f"{s:<20s} {100*bu_sb:8.1f}% {100*bo_sb:9.1f}% {100*(bo_sb-bu_sb):+6.1f}% | {100*bu_pb:8.1f}% {100*bo_pb:9.1f}% | {bu_rg:9.2f} {bo_rg:10.2f}")
    out(f"Perishable sold @t=1 / other / expired -> BU: {bu_r['perish_sold_t1']} / {bu_r['perish_sold_other']} / {bu_r['perish_expired']}  |  Bot: {bot_r['perish_sold_t1']} / {bot_r['perish_sold_other']} / {bot_r['perish_expired']}")
    bu_rent_kept = bu_r["rental_bought_total"] - bu_r["rental_churn_same_shop"]
    bo_rent_kept = bot_r["rental_bought_total"] - bot_r["rental_churn_same_shop"]
    bu_rent_off = bu_r["sticker_shop_offered"].get("rental", 0) + bu_r["sticker_shop_offered"].get("eternal+rental", 0) + bu_r["sticker_shop_offered"].get("perishable+rental", 0) + bu_r["sticker_pack_offered"].get("rental", 0) + bu_r["sticker_pack_offered"].get("eternal+rental", 0) + bu_r["sticker_pack_offered"].get("perishable+rental", 0)
    bo_rent_off = bot_r["sticker_shop_offered"].get("rental", 0) + bot_r["sticker_shop_offered"].get("eternal+rental", 0) + bot_r["sticker_shop_offered"].get("perishable+rental", 0) + bot_r["sticker_pack_offered"].get("rental", 0) + bot_r["sticker_pack_offered"].get("eternal+rental", 0) + bot_r["sticker_pack_offered"].get("perishable+rental", 0)
    out(f"Rental churn (bought & sold same shop) -> BU: {bu_r['rental_churn_same_shop']}/{bu_r['rental_bought_total']} ({_pct(bu_r['rental_churn_same_shop'], bu_r['rental_bought_total'])}) | Bot: {bot_r['rental_churn_same_shop']}/{bot_r['rental_bought_total']} ({_pct(bot_r['rental_churn_same_shop'], bot_r['rental_bought_total'])})")
    out(f"Rental net-kept (total bought - churn) -> BU: {bu_rent_kept}/{bu_rent_off} ({_pct(bu_rent_kept, bu_rent_off)}) | Bot: {bo_rent_kept}/{bo_rent_off} ({_pct(bo_rent_kept, bo_rent_off)})")
    out("Avg Jokers Held by Ante (shop entry):")
    out("  Ante: " + "  ".join(f"A{a}" for a in range(1, 9)))
    out("  BU  : " + "  ".join(f"{bu_r['jokers_held_by_ante'].get(str(a), 0):.2f}" for a in range(1, 9)))
    out("  Bot : " + "  ".join(f"{bot_r['jokers_held_by_ante'].get(str(a), 0):.2f}" for a in range(1, 9)))

    # 3. Top Joker Buy-Rate Outliers (Shop)
    out("\n--- 3. JOKER SHOP PURCHASE RATE OUTLIERS (BU_off>=25, Bot_off>=200) ---")
    j_rows = []
    all_j = set(bu_r["joker_shop_offered"]) | set(bot_r["joker_shop_offered"])
    for jk in all_j:
        bu_off = bu_r["joker_shop_offered"].get(jk, 0)
        bu_buy = bu_r["joker_shop_bought"].get(jk, 0)
        bo_off = bot_r["joker_shop_offered"].get(jk, 0)
        bo_buy = bot_r["joker_shop_bought"].get(jk, 0)
        if bu_off < 25 or bo_off < 200:
            continue
        bu_rate = bu_buy / bu_off
        bo_rate = bo_buy / bo_off
        bu_bal, _, _ = _bal_rate(bu["by_deck"], "joker_shop_bought", "joker_shop_offered", jk)
        j_rows.append((bo_rate - bu_rate, jk, bu_rate, bu_bal, bo_rate, bu_buy, bu_off, bo_buy, bo_off))
    j_rows.sort()
    out("BOT UNDER-BUYS (most negative diff vs BU raw):")
    out(f"  {'Joker':<22s} {'BU%':>6s} {'BUbal%':>7s} {'Bot%':>6s} {'Diff':>7s}   {'BU(b/o)':>10s} {'Bot(b/o)':>12s}")
    for diff, jk, bu_rt, bu_bl, bo_rt, bb, bo, ob, oo in j_rows[:30]:
        out(f"  {jk:<22s} {100*bu_rt:5.1f}% {100*bu_bl:6.1f}% {100*bo_rt:5.1f}% {100*diff:+6.1f}%   {bb:4d}/{bo:<5d} {ob:5d}/{oo:<6d}")
    out("BOT OVER-BUYS (most positive diff vs BU raw):")
    for diff, jk, bu_rt, bu_bl, bo_rt, bb, bo, ob, oo in j_rows[-25:][::-1]:
        out(f"  {jk:<22s} {100*bu_rt:5.1f}% {100*bu_bl:6.1f}% {100*bo_rt:5.1f}% {100*diff:+6.1f}%   {bb:4d}/{bo:<5d} {ob:5d}/{oo:<6d}")

    # Buffoon pack joker outliers
    out("\n--- 3b. BUFFOON PACK JOKER PICK OUTLIERS (BU_off>=10, Bot_off>=80) ---")
    jp_rows = []
    for jk in set(bu_r["joker_pack_offered"]) | set(bot_r["joker_pack_offered"]):
        bu_off = bu_r["joker_pack_offered"].get(jk, 0)
        bu_pk = bu_r["joker_pack_picked"].get(jk, 0)
        bo_off = bot_r["joker_pack_offered"].get(jk, 0)
        bo_pk = bot_r["joker_pack_picked"].get(jk, 0)
        if bu_off < 10 or bo_off < 80:
            continue
        jp_rows.append((bo_pk / bo_off - bu_pk / bu_off, jk, bu_pk / bu_off, bo_pk / bo_off, bu_pk, bu_off, bo_pk, bo_off))
    jp_rows.sort()
    out("  UNDER-PICKED:")
    for diff, jk, br, or_, bp, bo, op, oo in jp_rows[:18]:
        out(f"  {jk:<22s} BU={100*br:5.1f}% ({bp:3d}/{bo:<3d})  Bot={100*or_:5.1f}% ({op:4d}/{oo:<4d})  Diff={100*diff:+6.1f}%")
    out("  OVER-PICKED:")
    for diff, jk, br, or_, bp, bo, op, oo in jp_rows[-12:][::-1]:
        out(f"  {jk:<22s} BU={100*br:5.1f}% ({bp:3d}/{bo:<3d})  Bot={100*or_:5.1f}% ({op:4d}/{oo:<4d})  Diff={100*diff:+6.1f}%")

    # 4. Consumables & Boosters
    out("\n--- 4. CONSUMABLES: SHOP BUY%, SELL/(USE+SELL), PACK PICK% ---")
    all_c = sorted(set(bu_r["cons_shop_offered"]) | set(bot_r["cons_shop_offered"]) | set(bu_r["cons_pack_offered"]))
    c_shop = []
    c_sell = []
    c_pack = []
    for ck in all_c:
        bo_o = bu_r["cons_shop_offered"].get(ck, 0)
        bo_b = bu_r["cons_shop_bought"].get(ck, 0) + bu_r["cons_shop_buy_use"].get(ck, 0)
        bt_o = bot_r["cons_shop_offered"].get(ck, 0)
        bt_b = bot_r["cons_shop_bought"].get(ck, 0) + bot_r["cons_shop_buy_use"].get(ck, 0)
        if bo_o >= 15 and bt_o >= 100:
            c_shop.append((bt_b / bt_o - bo_b / bo_o, ck, bo_b / bo_o, bt_b / bt_o, bu_r["cons_shop_buy_use"].get(ck, 0) / max(1, bo_b), bot_r["cons_shop_buy_use"].get(ck, 0) / max(1, bt_b)))
        bu_u, bu_s = bu_r["cons_used"].get(ck, 0), bu_r["cons_sold"].get(ck, 0)
        bt_u, bt_s = bot_r["cons_used"].get(ck, 0), bot_r["cons_sold"].get(ck, 0)
        if (bu_u + bu_s) >= 20 and (bt_u + bt_s) >= 100:
            c_sell.append((bt_s / (bt_u + bt_s) - bu_s / (bu_u + bu_s), ck, bu_s / (bu_u + bu_s), bt_s / (bt_u + bt_s), bu_s, bu_u, bt_s, bt_u))
        bpo, bpp = bu_r["cons_pack_offered"].get(ck, 0), bu_r["cons_pack_picked"].get(ck, 0)
        tpo, tpp = bot_r["cons_pack_offered"].get(ck, 0), bot_r["cons_pack_picked"].get(ck, 0)
        if bpo >= 15 and tpo >= 100:
            c_pack.append((tpp / tpo - bpp / bpo, ck, bpp / bpo, tpp / tpo, bpp, bpo, tpp, tpo))
    c_shop.sort()
    out("  Shop Buy% BIGGEST DIFFS (under-bought & over-bought):")
    for diff, ck, br, tr, bbu, tbu in c_shop[:15] + c_shop[-10:][::-1]:
        out(f"    {ck:<22s} BU={100*br:5.1f}% (buy_use={100*bbu:4.0f}%)  Bot={100*tr:5.1f}% (buy_use={100*tbu:4.0f}%)  Diff={100*diff:+6.1f}%")
    c_sell.sort(key=lambda x: -abs(x[0]))
    out("  Sell/(Use+Sell) BIGGEST DIFFS:")
    for diff, ck, br, tr, bs, bu_, ts, tu in c_sell[:20]:
        out(f"    {ck:<22s} BU={100*br:5.1f}% (s={bs}/u={bu_})  Bot={100*tr:5.1f}% (s={ts}/u={tu})  Diff={100*diff:+6.1f}%")
    c_pack.sort()
    out("  Pack Use-In-Pack (Pick%) BIGGEST DIFFS (under-picked & over-picked):")
    for diff, ck, br, tr, bp, bo, tp, to in c_pack[:15] + c_pack[-12:][::-1]:
        out(f"    {ck:<22s} BU={100*br:5.1f}% ({bp:3d}/{bo:<3d})  Bot={100*tr:5.1f}% ({tp:4d}/{to:<4d})  Diff={100*diff:+6.1f}%")

    # Boosters
    out("\n--- 4b. BOOSTER PACK OPEN RATES & SKIP RATES ---")
    for bk in sorted(set(bu_r["booster_offered"]) | set(bot_r["booster_offered"])):
        bo_o, bo_op = bu_r["booster_offered"].get(bk, 0), bu_r["booster_opened"].get(bk, 0)
        bt_o, bt_op = bot_r["booster_offered"].get(bk, 0), bot_r["booster_opened"].get(bk, 0)
        if bo_o < 5 and bt_o < 20:
            continue
        out(f"  {bk:<20s} BU={_pct(bo_op, bo_o)} ({bo_op:4d}/{bo_o:<4d})  Bot={_pct(bt_op, bt_o)} ({bt_op:5d}/{bt_o:<5d})  Diff={100*(bt_op/max(1,bt_o)-bo_op/max(1,bo_o)):+6.1f}%")
    out("  Pack Skip Rates by Type:")
    for pt in ("arcana", "celestial", "spectral", "standard", "buffoon"):
        bu_sk, bu_op = bu_r["pack_skipped_by_type"].get(pt, 0), bu_r["pack_opened_by_type"].get(pt, 0)
        bt_sk, bt_op = bot_r["pack_skipped_by_type"].get(pt, 0), bot_r["pack_opened_by_type"].get(pt, 0)
        out(f"    {pt:<12s} BU={_pct(bu_sk, bu_op)} ({bu_sk}/{bu_op})  Bot={_pct(bt_sk, bt_op)} ({bt_sk}/{bt_op})")

    # 5. Activatable & Scaling Jokers
    out("\n--- 5. ACTIVATABLE & SCALING JOKERS (CONDITIONAL HIT RATES & DELTAS / ROUND HELD) ---")
    out("  Conditional Hit Rates:")
    cond_keys = sorted(set(bu_r["joker_cond_opp"]) | set(bot_r["joker_cond_opp"]))
    for ck in cond_keys:
        if ck == "j_ride_the_bus_play" or ck == "j_green_disc_rate":
            continue
        if ck == "j_ride_the_bus_face":
            bo_n, bo_d = bu_r["joker_cond_hit"].get(ck, 0), bu_r["joker_cond_opp"].get("j_ride_the_bus_play", 0)
            bt_n, bt_d = bot_r["joker_cond_hit"].get(ck, 0), bot_r["joker_cond_opp"].get("j_ride_the_bus_play", 0)
        else:
            bo_n, bo_d = bu_r["joker_cond_hit"].get(ck, 0), bu_r["joker_cond_opp"].get(ck, 0)
            bt_n, bt_d = bot_r["joker_cond_hit"].get(ck, 0), bot_r["joker_cond_opp"].get(ck, 0)
        out(f"    {ck:<22s} BU={_pct(bo_n, bo_d)} ({bo_n:4d}/{bo_d:<4d})  Bot={_pct(bt_n, bt_d)} ({bt_n:5d}/{bt_d:<5d})")
    out("  Blueprint / Brainstorm Utility Copy Rates:")
    for uk in sorted(set(bu_r["bp_opp"]) | set(bot_r["bp_opp"])):
        bo_n, bo_d = bu_r["bp_hit"].get(uk, 0), bu_r["bp_opp"].get(uk, 0)
        bt_n, bt_d = bot_r["bp_hit"].get(uk, 0), bot_r["bp_opp"].get(uk, 0)
        out(f"    copy {uk:<16s} BU={_pct(bo_n, bo_d)} ({bo_n}/{bo_d})  Bot={_pct(bt_n, bt_d)} ({bt_n}/{bt_d})")
    out("  Scaling Joker Gains / Round Held (mult / x_mult / chips / payout / jv / perma):")
    sc_jokers = [
        ("j_green_joker", "mult"), ("j_ride_the_bus", "mult"), ("j_trousers", "mult"),
        ("j_red_card", "mult"), ("j_flash", "mult"), ("j_ceremonial", "mult"),
        ("j_runner", "chips"), ("j_square", "chips"), ("j_wee", "chips"), ("j_castle", "chips"),
        ("j_constellation", "x_mult"), ("j_hologram", "x_mult"), ("j_vampire", "x_mult"),
        ("j_obelisk", "x_mult"), ("j_lucky_cat", "x_mult"), ("j_campfire", "x_mult"),
        ("j_madness", "x_mult"), ("j_glass", "x_mult"), ("j_hit_the_road", "x_mult"),
        ("j_rocket", "payout"), ("j_hiker", "perma"),
        ("j_caino", "caino_xmult"), ("j_yorick", "yorick_discards"), ("j_egg", "extra_value"),
        ("j_gift", "extra_value"),
    ]
    for jk, stat in sc_jokers:
        bu_rh = bu_r["joker_rounds_held"].get(jk, 0)
        bt_rh = bot_r["joker_rounds_held"].get(jk, 0)
        bu_dd = bu_r["joker_stat_delta"].get(jk, {})
        bt_dd = bot_r["joker_stat_delta"].get(jk, {})
        bu_g_tot = bu_dd.get(f"{stat}_gain", bu_dd.get("jv_gain", 0.0))
        bu_tr = bu_dd.get(f"{stat}_trig", bu_dd.get("jv_trig", 0.0))
        bu_rs = bu_dd.get(f"{stat}_reset", bu_dd.get("jv_reset", 0.0))
        bt_g_tot = bt_dd.get(f"{stat}_gain", bt_dd.get("jv_gain", 0.0))
        bt_tr = bt_dd.get(f"{stat}_trig", bt_dd.get("jv_trig", 0.0))
        bt_rs = bt_dd.get(f"{stat}_reset", bt_dd.get("jv_reset", 0.0))
        if bu_rh == 0 and bt_rh == 0:
            continue
        out(
            f"    {jk:<18s} ({stat:<8s}) | BU: gain/r={bu_g_tot/max(1,bu_rh):6.3f} tr/r={bu_tr/max(1,bu_rh):5.2f} rst={int(bu_rs):3d} (r={bu_rh:4d}) | "
            f"Bot: gain/r={bt_g_tot/max(1,bt_rh):6.3f} tr/r={bt_tr/max(1,bt_rh):5.2f} rst={int(bt_rs):4d} (r={bt_rh:5d})"
        )
    # Also list any extra jokers with jv_gain/extra_value in Bot not listed above
    listed_sc = {j for j, _ in sc_jokers}
    extra_sc = [
        jk for jk in sorted(set(bot_r["joker_stat_delta"]) | set(bu_r["joker_stat_delta"]))
        if jk not in listed_sc and bot_r["joker_rounds_held"].get(jk, 0) >= 100
    ]
    if extra_sc:
        out("  Additional Tracked Joker Stat Deltas (jv / extra_value / rounds>=100):")
        for jk in extra_sc[:25]:
            bu_rh = bu_r["joker_rounds_held"].get(jk, 0)
            bt_rh = bot_r["joker_rounds_held"].get(jk, 0)
            bt_dd = bot_r["joker_stat_delta"].get(jk, {})
            bu_dd = bu_r["joker_stat_delta"].get(jk, {})
            out(
                f"    {jk:<18s} BU(r={bu_rh:4d}): { {k: round(v/max(1,bu_rh),3) for k,v in bu_dd.items() if 'gain' in k or 'trig' in k} } | "
                f"Bot(r={bt_rh:5d}): { {k: round(v/max(1,bt_rh),3) for k,v in bt_dd.items() if 'gain' in k or 'trig' in k} }"
            )
    out("  Trigger Activations / Round Held (DNA, Sixth, Trading, Mail, Vagabond):")
    for jk in ("j_dna", "j_sixth_sense", "j_trading", "j_mail", "j_vagabond"):
        bu_rh = bu_r["joker_rounds_held"].get(jk, 0)
        bt_rh = bot_r["joker_rounds_held"].get(jk, 0)
        bu_a = bu_r["joker_act_cnt"].get(jk, 0)
        bt_a = bot_r["joker_act_cnt"].get(jk, 0)
        out(f"    {jk:<18s} BU={bu_a/max(1,bu_rh):.3f}/r ({bu_a}/{bu_rh}) | Bot={bt_a/max(1,bt_rh):.3f}/r ({bt_a}/{bt_rh})")

    # 6. Skip Tags (Overall + Anaglyph vs Non-Anaglyph + Double Tag count)
    out("\n--- 6. SKIP TAGS (OVERALL + ANAGLYPH vs NON-ANAGLYPH) ---")
    bu_tot_off, bu_tot_sk = sum(bu_r["tag_offered"].values()), sum(bu_r["tag_skipped"].values())
    bt_tot_off, bt_tot_sk = sum(bot_r["tag_offered"].values()), sum(bot_r["tag_skipped"].values())
    out(f"Overall Skip Rate: BU={_pct(bu_tot_sk, bu_tot_off)} ({bu_tot_sk}/{bu_tot_off})  |  Bot={_pct(bt_tot_sk, bt_tot_off)} ({bt_tot_sk}/{bt_tot_off})")
    bu_an, bt_an = bu["anaglyph"], bot["anaglyph"]
    bu_na, bt_na = bu["non_anaglyph"], bot["non_anaglyph"]
    out(f"Anaglyph SkipRate: BU={_pct(sum(bu_an['tag_skipped'].values()), sum(bu_an['tag_offered'].values()))}  |  Bot={_pct(sum(bt_an['tag_skipped'].values()), sum(bt_an['tag_offered'].values()))}")
    out(f"Non-Anag SkipRate: BU={_pct(sum(bu_na['tag_skipped'].values()), sum(bu_na['tag_offered'].values()))}  |  Bot={_pct(sum(bt_na['tag_skipped'].values()), sum(bt_na['tag_offered'].values()))}")
    out(f"  {'Tag':<18s} {'BU_All%':>8s} {'Bot_All%':>9s} {'Diff':>7s} | {'BU_Ana%':>8s} {'Bot_Ana%':>9s} | {'BU_A1%':>7s} {'Bot_A1%':>8s}")
    for tk in sorted(set(bu_r["tag_offered"]) | set(bot_r["tag_offered"])):
        bo_o, bo_s = bu_r["tag_offered"].get(tk, 0), bu_r["tag_skipped"].get(tk, 0)
        bt_o, bt_s = bot_r["tag_offered"].get(tk, 0), bot_r["tag_skipped"].get(tk, 0)
        ba_o, ba_s = bu_an["tag_offered"].get(tk, 0), bu_an["tag_skipped"].get(tk, 0)
        ta_o, ta_s = bt_an["tag_offered"].get(tk, 0), bt_an["tag_skipped"].get(tk, 0)
        b1_o, b1_s = bu_r["tag_offered_by_ante"].get("A1", {}).get(tk, 0), bu_r["tag_skipped_by_ante"].get("A1", {}).get(tk, 0)
        t1_o, t1_s = bot_r["tag_offered_by_ante"].get("A1", {}).get(tk, 0), bot_r["tag_skipped_by_ante"].get("A1", {}).get(tk, 0)
        out(
            f"  {tk:<18s} {_pct(bo_s, bo_o):>8s} {_pct(bt_s, bt_o):>9s} {100*(bt_s/max(1,bt_o)-bo_s/max(1,bo_o)):+6.1f}% | "
            f"{_pct(ba_s, ba_o):>8s} {_pct(ta_s, ta_o):>9s} | {_pct(b1_s, b1_o):>7s} {_pct(t1_s, t1_o):>8s}"
        )
    out("  Anaglyph Skip Rate by Held Double Tag Count:")
    for db in ("0", "1", "2", "3+"):
        bo_o = sum(bu_an["tag_offered_by_dbl"].get(db, {}).values())
        bo_s = sum(bu_an["tag_skipped_by_dbl"].get(db, {}).values())
        bt_o = sum(bt_an["tag_offered_by_dbl"].get(db, {}).values())
        bt_s = sum(bt_an["tag_skipped_by_dbl"].get(db, {}).values())
        out(f"    double_tags={db:<3s}: BU={_pct(bo_s, bo_o)} ({bo_s}/{bo_o})  |  Bot={_pct(bt_s, bt_o)} ({bt_s}/{bt_o})")

    # 7. Hand Types by Ante + Levels
    out("\n--- 7. POKER HAND DISTRIBUTION BY ANTE (BU vs BOT) ---")
    for a in range(1, 9):
        bh = bu_r["hand_by_ante"].get(str(a), {})
        th = bot_r["hand_by_ante"].get(str(a), {})
        btot, ttot = max(1, sum(bh.values())), max(1, sum(th.values()))
        row_s = f"  A{a}: "
        parts = []
        for h in HANDS:
            bp = 100.0 * bh.get(h, 0) / btot
            tp = 100.0 * th.get(h, 0) / ttot
            if bp >= 1.0 or tp >= 1.0:
                short = h.replace("Three of a Kind", "3oaK").replace("Four of a Kind", "4oaK").replace("Five of a Kind", "5oaK").replace("Full House", "FH").replace("Two Pair", "2P").replace("High Card", "HC").replace("Straight Flush", "SF").replace("Flush Five", "F5").replace("Flush House", "FHse").replace("Straight", "Str")
                parts.append(f"{short}:{bp:.1f}/{tp:.1f}%")
        out(row_s + "  ".join(parts))
    out("  Mean Hand Levels at A4 & A8 (BU / Bot):")
    for a in ("4", "8"):
        bhl = bu_r["hand_level_mean"].get(a, {})
        thl = bot_r["hand_level_mean"].get(a, {})
        parts = [f"{h[:4]}:{bhl.get(h,1.0):.2f}/{thl.get(h,1.0):.2f}" for h in ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House", "Four of a Kind")]
        out(f"    A{a}: " + "  ".join(parts))

    # 8. Deck Composition Curve
    out("\n--- 8. DECK COMPOSITION CURVE BY ANTE (BU / BOT) ---")
    for a in range(1, 9):
        bd = bu_r["deck_ante_mean"].get(str(a), {})
        td = bot_r["deck_ante_mean"].get(str(a), {})
        if not bd and not td:
            continue
        out(
            f"  A{a}: tot={bd.get('total',0):.1f}/{td.get('total',0):.1f}  enh={bd.get('enh_any',0):.1f}/{td.get('enh_any',0):.1f} "
            f"(Lck={bd.get('enh_lucky',0):.1f}/{td.get('enh_lucky',0):.1f} Gld={bd.get('enh_gold',0):.1f}/{td.get('enh_gold',0):.1f} "
            f"Stl={bd.get('enh_steel',0):.1f}/{td.get('enh_steel',0):.1f} Gls={bd.get('enh_glass',0):.1f}/{td.get('enh_glass',0):.1f} "
            f"Mlt={bd.get('enh_mult',0):.1f}/{td.get('enh_mult',0):.1f} Bon={bd.get('enh_bonus',0):.1f}/{td.get('enh_bonus',0):.1f} "
            f"Wld={bd.get('enh_wild',0):.1f}/{td.get('enh_wild',0):.1f} Stn={bd.get('enh_stone',0):.1f}/{td.get('enh_stone',0):.1f})  "
            f"ed={bd.get('ed_any',0):.2f}/{td.get('ed_any',0):.2f} "
            f"seal={bd.get('seal_any',0):.2f}/{td.get('seal_any',0):.2f} (B={bd.get('seal_blue',0):.2f}/{td.get('seal_blue',0):.2f} P={bd.get('seal_purple',0):.2f}/{td.get('seal_purple',0):.2f} G={bd.get('seal_gold',0):.2f}/{td.get('seal_gold',0):.2f} R={bd.get('seal_red',0):.2f}/{td.get('seal_red',0):.2f})  "
            f"suitMax={bd.get('max_suit_share',0):.2f}/{td.get('max_suit_share',0):.2f} rankMax={bd.get('max_rank_cnt',0):.1f}/{td.get('max_rank_cnt',0):.1f} face={bd.get('faces',0):.1f}/{td.get('faces',0):.1f}"
        )
    out("  Deck Total / Enhanced / Sealed by Round (R1, R4, R7, R10, R13, R16, R19, R22):")
    for r in (1, 4, 7, 10, 13, 16, 19, 22):
        bd = bu_r["deck_round_mean"].get(str(r), {})
        td = bot_r["deck_round_mean"].get(str(r), {})
        if not bd and not td:
            continue
        out(
            f"    R{r:2d}: tot={bd.get('total',0):4.1f}/{td.get('total',0):4.1f}  enh={bd.get('enh_any',0):4.1f}/{td.get('enh_any',0):4.1f}  "
            f"ed={bd.get('ed_any',0):4.2f}/{td.get('ed_any',0):4.2f}  seal={bd.get('seal_any',0):4.2f}/{td.get('seal_any',0):4.2f}  "
            f"suitMax={bd.get('max_suit_share',0):.2f}/{td.get('max_suit_share',0):.2f}  perma={bd.get('perma_bonus',0):5.1f}/{td.get('perma_bonus',0):5.1f}"
        )

    # 9. Vouchers, Econ, Pacing, Bosses, Seals
    out("\n--- 9. VOUCHERS (REDEEMED / OFFERED, BU vs BOT) ---")
    vrows = []
    for vk in sorted(set(bu_r["voucher_offered"]) | set(bot_r["voucher_offered"])):
        bo_o, bo_r = bu_r["voucher_offered"].get(vk, 0), bu_r["voucher_redeemed"].get(vk, 0)
        bt_o, bt_r = bot_r["voucher_offered"].get(vk, 0), bot_r["voucher_redeemed"].get(vk, 0)
        if bo_o >= 10 and bt_o >= 50:
            vrows.append((bt_r / bt_o - bo_r / bo_o, vk, bo_r / bo_o, bt_r / bt_o, bo_r, bo_o, bt_r, bt_o))
    vrows.sort()
    for diff, vk, br, tr, bo_r, bo_o, bt_r, bt_o in vrows:
        out(f"  {vk:<22s} BU={100*br:5.1f}% ({bo_r:3d}/{bo_o:<3d})  Bot={100*tr:5.1f}% ({bt_r:4d}/{bt_o:<4d})  Diff={100*diff:+6.1f}%")

    out("\n--- 10. ECONOMY, PACING, BOSSES, SEALS ---")
    be, te = bu_r["econ"], bot_r["econ"]
    out(f"  Exit >=$25 (A2+): BU={100*be['exit_ge25_rate_a2p']:.1f}% ({be['exit_ge25_cnt']}/{be['exit_a2p_tot']}) | Bot={100*te['exit_ge25_rate_a2p']:.1f}% ({te['exit_ge25_cnt']}/{te['exit_a2p_tot']})")
    out(f"  Rerolls/game    : BU={be['rerolls_per_game']:.2f} ({be['rerolls_per_shop']:.2f}/shop, {be['shops_per_game']:.1f} shops/g) | Bot={te['rerolls_per_game']:.2f} ({te['rerolls_per_shop']:.2f}/shop, {te['shops_per_game']:.1f} shops/g)")
    out(f"  Shop Entry $    : " + "  ".join(f"A{a}:{be['shop_entry_by_ante'].get(str(a),0):.0f}/{te['shop_entry_by_ante'].get(str(a),0):.0f}" for a in range(1, 9)))
    out(f"  Shop Exit  $    : " + "  ".join(f"A{a}:{be['shop_exit_by_ante'].get(str(a),0):.0f}/{te['shop_exit_by_ante'].get(str(a),0):.0f}" for a in range(1, 9)))
    bp, tp = bu_r["pacing"], bot_r["pacing"]
    out(f"  Hands/Blind     : " + "  ".join(f"A{a}:{bp['hands_per_blind_by_ante'].get(str(a),0):.2f}/{tp['hands_per_blind_by_ante'].get(str(a),0):.2f}" for a in range(1, 9)))
    out(f"  Discards/Blind  : " + "  ".join(f"A{a}:{bp['discards_per_blind_by_ante'].get(str(a),0):.2f}/{tp['discards_per_blind_by_ante'].get(str(a),0):.2f}" for a in range(1, 9)))
    out(f"  R1 Outcomes BU  : {bp['r1_outcomes']}")
    out(f"  R1 Outcomes Bot : {tp['r1_outcomes']}")
    out(f"  R1 b_black Bot  : {bot['by_deck']['b_black']['pacing']['r1_outcomes']}")
    out(f"  Boss Rerolls    : BU={_pct(bu_r['boss_reroll_used'], bu_r['boss_reroll_opp'])} ({bu_r['boss_reroll_used']}/{bu_r['boss_reroll_opp']}) | Bot={_pct(bot_r['boss_reroll_used'], bot_r['boss_reroll_opp'])} ({bot_r['boss_reroll_used']}/{bot_r['boss_reroll_opp']})")
    out("  Card Seal / Enhancement Retention:")
    for sk in ("blue_all", "blue_lethal", "gold_lethal", "steel_all", "purple_disc", "red_all"):
        out(f"    {sk:<14s} BU={_pct(bu_r['seal_hit'].get(sk,0), bu_r['seal_opp'].get(sk,0))} ({bu_r['seal_hit'].get(sk,0)}/{bu_r['seal_opp'].get(sk,0)}) | Bot={_pct(bot_r['seal_hit'].get(sk,0), bot_r['seal_opp'].get(sk,0))} ({bot_r['seal_hit'].get(sk,0)}/{bot_r['seal_opp'].get(sk,0)})")
    out("  Bot Sim Extras  : " + str(bot_r.get("sim_extra", {})))
    out("  Bot Worst Boss Blinds (lost/seen):")
    b_rows = []
    for bk, seen in bot_r["boss_seen"].items():
        lst = bot_r["boss_lost"].get(bk, 0)
        b_rows.append((lst / max(1, seen), bk, lst, seen))
    for rate, bk, lst, seen in sorted(b_rows, reverse=True):
        out(f"    {bk:<18s} {100*rate:5.1f}% ({lst:3d}/{seen:<4d})")

    if sd:
        out("\n--- 11. BU SEEDS HEAD-TO-HEAD FAILURE CATEGORIZATION ---")
        gold_lost = [r for r in sd["seeds"] if r["stake"] == 8 and not r.get("bot_won") and r["bu_status"] != "pre_a8_loss"]
        cat_cnt = Counter()
        for r in gold_lost:
            a = int(r["bot_ante"])
            fb = r.get("bot_final_blind") or {}
            bid = fb.get("blind_id", "unk")
            if a <= 2:
                cat_cnt["A1-2_early_survival"] += 1
            elif a <= 5:
                cat_cnt["A3-5_mid_econ_scaling"] += 1
            else:
                cat_cnt["A6-8_late_collapse"] += 1
            if fb.get("is_boss"):
                cat_cnt[f"boss:{bid}"] += 1
            else:
                cat_cnt[f"nonboss:{bid}"] += 1
        out(f"  BU_win_or_A8 & Bot_loss count: {len(gold_lost)}")
        for k, v in cat_cnt.most_common(25):
            out(f"    {k:<28s}: {v:3d}")

    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze Leg 2 audit cross-references.")
    p.add_argument("--bu", default="tools/audit_leg2_bu_ref.json")
    p.add_argument("--bot", default="tools/audit_leg2_bot_10k.json")
    p.add_argument("--seeds", default="tools/audit_leg2_bu_seeds.json")
    p.add_argument("--out-txt", default="tools/audit_leg2_summary.txt")
    args = p.parse_args()
    txt = analyze(args.bu, args.bot, args.seeds)
    Path(args.out_txt).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

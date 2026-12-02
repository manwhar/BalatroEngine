"""Validation suite for AnteZero architecture, Rust StartPool reseeding, state_bridge, BC, Critic Warmup, and PPO."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from game.balatro_models import (
    Action,
    ActionType,
    BlindName,
    Deck,
    Edition,
    Joker,
    JokerName,
    Location,
    Planet,
    PlanetName,
    PlayingCard,
    PokerHand,
    Rank,
    Stake,
    Suit,
    Tarot,
    TarotName,
    VoucherName,
)
from game.gamestate import GameState
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta
from training.behavior_clone.dataset import BCDataset, build_bc_datasets
from training.models.io import PRESETS, build_policy
from training.models.optim import build_optimizer
from training.reinforcement.config import CriticWarmupConfig
from training.reinforcement.critic_warmup import train_critic_warmup
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, StartPool, obs_layout
from training.sim.state_bridge import build_state_dump, encode_step, joker_order_to_picks

SAMPLE_TRAJ = Path("output/prod/trajectories/-0jK1Z_LeuQ_trajectory.json")


class TestTrainingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.groups, cls.obs_size = obs_layout()
        cls.net = build_policy(cls.groups, "cpu", preset="d256", len_buckets=1)
        cls.model = cls.net.model

    def test_text_embeddings_and_act_eval_parity(self) -> None:
        """Both presets load pretrained text embeddings cleanly and `act` matches `evaluate_actions`."""
        run95_net = build_policy(self.groups, "cpu", preset="run95", len_buckets=1)
        n_params = sum(p.numel() for p in run95_net.model.parameters())
        self.assertGreater(n_params, 15_000_000)
        emb_path = Path(PRESETS["run95"]["embed_from"])
        sd = torch.load(emb_path, map_location="cpu", weights_only=True)
        self.assertTrue(torch.allclose(run95_net.model.center.weight, sd["center.weight"]))

        env = BalatroEnv(deck="b_red", stake=8)
        o, info = env.reset(seed=7)
        x = torch.from_numpy(env.full_obs[None]).float()
        m = torch.from_numpy(info["action_mask"][None])
        sp_t = torch.from_numpy(info["sel_spec"][None]).long()
        hc_t = torch.from_numpy(info["hand_ctx"][None])
        a, lp, _, pk, sp, pm = run95_net.model.act(x, m, sp_t, hc_t, info["hand_ctx"][None], greedy=False)
        lp2, v2, _ = run95_net.model.evaluate_actions(x, m, a, sp, pk, pm)
        self.assertLess(float((lp - lp2).abs().max().item()), 1e-5)
        self.assertTrue(torch.isfinite(v2).all())

    def test_start_pool_reseed_randomizes_hidden_state_only(self) -> None:
        """Loading a scraped JSON state with `reseed=True` preserves visible obs while diverging on draw/shop."""
        env = BalatroEnv(deck="b_blue", stake=8)
        env.reset(seed=123)
        # Advance to selecting hand so there is an unseen draw pile
        env.step((ACTION_INDEX["SELECT_BLIND"], ()))
        state_json = env.state_json()

        pool = StartPool()
        sid = pool.add_state_json(state_json)
        self.assertEqual(sid, 0)

        env_a = BalatroEnv()
        env_b = BalatroEnv()
        env_a.set_start(pool, sid, reseed=True)
        env_b.set_start(pool, sid, reseed=True)
        _, info_a = env_a.reset(seed=11111)
        _, info_b = env_b.reset(seed=99999)

        # Visible observation must be identical immediately upon reset (only col 43 = unseen ante voucher is reseeded)
        keep_cols = np.ones(len(env_a.full_obs), dtype=bool)
        keep_cols[43] = False
        np.testing.assert_allclose(env_a.full_obs[keep_cols], env_b.full_obs[keep_cols], atol=1e-6)
        self.assertTrue(np.array_equal(info_a["action_mask"], info_b["action_mask"]))

        # Play/discard -> replacement draws from reseeded deck must diverge across seeds
        env_a.step((ACTION_INDEX["DISCARD"], [0, 1, 2, 3, 4]))
        env_b.step((ACTION_INDEX["DISCARD"], [0, 1, 2, 3, 4]))
        self.assertFalse(np.allclose(env_a.full_obs, env_b.full_obs))

    def test_death_sell_and_joker_reorder_bridge(self) -> None:
        """Verifies Death `[max, min]` order, SELL joker/consumable split, and REORDER_JOKERS."""
        env = BalatroEnv()
        gs = GameState(deck=Deck.RED_DECK, stake=Stake.GOLD)
        gs.location = Location.BLIND
        gs.current_chips = 0
        gs.target_chips = 300
        gs.hands_left = 4
        gs.discards_left = 3
        gs.inventory.jokers = [
            Joker(name=JokerName.JOKER),
            Joker(name=JokerName.BLUEPRINT),
            Joker(name=JokerName.GREEDY_JOKER),
        ]
        gs.inventory.consumables = [Tarot(name=TarotName.DEATH)]
        cards = [
            PlayingCard(rank=Rank.TWO, suit=Suit.CLUBS, id=1),
            PlayingCard(rank=Rank.ACE, suit=Suit.SPADES, id=2),
            PlayingCard(rank=Rank.KING, suit=Suit.HEARTS, id=3),
            PlayingCard(rank=Rank.QUEEN, suit=Suit.DIAMONDS, id=4),
            PlayingCard(rank=Rank.JACK, suit=Suit.SPADES, id=5),
        ]
        gs.full_deck = list(cards)
        from game.balatro_models import HandCard

        gs.hand.cards = [HandCard(card=c) for c in cards]

        # Reorder jokers + use Death on victim=0 (2C), template=1 (AS)
        act_death = Action(
            type=ActionType.USE_CONSUMABLE,
            target_idx=0,
            selected_cards=[cards[0], cards[1]],
            joker_order=[1, 0, 2],  # move Blueprint to front
        )
        items, err = encode_step(
            env, gs, act_death, value_target=2.0, sel_vmap=self.model.sel_vmap, sel_ht=self.model.sel_ht
        )
        self.assertIsNone(err)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].action_name, "REORDER_JOKERS")
        self.assertEqual(items[0].picks[:3].tolist(), [1, 0, 2])
        self.assertEqual(items[1].action_name, "USE_CONS_0")
        # Death picks in AnteZero must be [template(max)=1, victim(min)=0]
        self.assertEqual(items[1].picks[:2].tolist(), [1, 0])

        # Sell consumable idx=3 (len(jokers)=3 -> cons idx 0)
        act_sell_cons = Action(type=ActionType.SELL_CARD, target_idx=3)
        sell_items, sell_err = encode_step(
            env, gs, act_sell_cons, value_target=1.0, sel_vmap=self.model.sel_vmap, sel_ht=self.model.sel_ht
        )
        self.assertIsNone(sell_err)
        self.assertEqual(sell_items[0].action_name, "SELL_CONS_0")

        # Validate permutation helper requires exact `min(5, nj)` prefix matching AnteZero's `lo = hi`
        self.assertEqual(joker_order_to_picks(gs.inventory.jokers, [2, 0, 1]), [2, 0, 1])
        self.assertIsNone(joker_order_to_picks(gs.inventory.jokers, [0, 1, 2]))

    def test_real_trajectory_and_bc_overfit(self) -> None:
        """Compiles a real trajectory and verifies BC gradient descent drives loss down smoothly."""
        if not SAMPLE_TRAJ.exists():
            self.skipTest(f"Sample trajectory not found at {SAMPLE_TRAJ}")
        data = json.loads(SAMPLE_TRAJ.read_text(encoding="utf-8"))
        steps = data["steps"]
        env = BalatroEnv()
        curr = _deserialize_initial_state(data["initial_state"])
        curr = apply_delta(curr, deserialize_delta(steps[0], prev_state=curr))
        encoded = []
        for sd in steps[1:80]:
            pre = curr
            delta = deserialize_delta(sd, prev_state=pre)
            act = delta.action
            curr = apply_delta(pre, delta)
            if act is None or (act.metadata or {}).get("corrupted"):
                continue
            items, _ = encode_step(
                env,
                pre,
                act,
                post_state=curr,
                value_target=1.0,
                sel_vmap=self.model.sel_vmap,
                sel_ht=self.model.sel_ht,
            )
            encoded.extend(items)
            if len(encoded) >= 16:
                break
        self.assertGreaterEqual(len(encoded), 12)

        batch_items = encoded[:16]
        x = torch.from_numpy(np.stack([t.x for t in batch_items])).float()
        m = torch.from_numpy(np.stack([t.mask for t in batch_items]))
        a = torch.tensor([t.action for t in batch_items], dtype=torch.long)
        sp = torch.from_numpy(np.stack([t.action_vec_sp for t in batch_items])).long()
        pk = torch.from_numpy(np.stack([t.picks for t in batch_items])).long()
        pm = torch.from_numpy(np.stack([t.pick_masks for t in batch_items])).int()

        local_net = build_policy(self.groups, "cpu", preset="d256", embed_from="", len_buckets=1)
        opt, _ = build_optimizer(local_net.model, optimizer="adamw", lr=2e-3, dev="cpu")
        local_net.model.train()

        init_loss = None
        final_acc = 0.0
        for step_i in range(25):
            opt.zero_grad(set_to_none=True)
            out = local_net.model.bc_loss(x, m, a, sp, pk, pm, label_smoothing=0.0, pick_weight=1.0, amp=False)
            if init_loss is None:
                init_loss = float(out["loss"].item())
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(local_net.model.parameters(), 1.0)
            opt.step()
            final_acc = float(out["full_ok"].float().mean().item())
        final_loss = float(out["loss"].item())
        self.assertLess(final_loss, init_loss * 0.25)
        self.assertGreaterEqual(final_acc, 0.85)

    def test_critic_warmup_zero_actor_drift(self) -> None:
        """Critic warmup updates `model.v` while keeping all actor parameters bit-identical."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_in = Path(tmp) / "init.pt"
            from training.models.io import model_config, save_checkpoint

            mc = model_config(preset="d256")
            save_checkpoint(ckpt_in, self.model, mc)
            res = train_critic_warmup(
                CriticWarmupConfig(
                    name="_unit_test_critic",
                    weights=str(ckpt_in),
                    start_frac=0.0,
                    num_envs=8,
                    num_steps=16,
                    env_threads=2,
                    updates=2,
                    ppo_epochs=2,
                    minibatch_size=64,
                    microbatch_size=64,
                    bf16=False,
                    len_buckets=1,
                    device="cpu",
                    save_every=1,
                )
            )
            self.assertEqual(res["last_row"]["max_actor_drift"], 0.0)
            self.assertTrue(Path(res["best_checkpoint"]).exists())
            self.assertTrue(Path(res["dashboard"]).exists())

            # Clean up unit test artifacts in training/{weights,metrics}/critic__unit_test_critic
            import shutil

            shutil.rmtree(res["weights_dir"], ignore_errors=True)
            shutil.rmtree(res["metrics_dir"], ignore_errors=True)

    def test_run_level_split_disjoint(self) -> None:
        """Verifies `build_bc_datasets` keeps train and val VODs strictly disjoint."""
        tfiles = sorted(Path("output/prod/trajectories").glob("*_trajectory.json"))
        if len(tfiles) < 4:
            self.skipTest("Need >=4 trajectory files to test run-level split.")
        with tempfile.TemporaryDirectory() as ctmp:
            tr, va, sm = build_bc_datasets(
                "output/prod/trajectories",
                cache_dir=ctmp,
                val_split=0.20,
                seed=7,
                max_runs=5,
                workers=1,
                pin_memory=False,
            )
            tr_ids = {v.video_id for v in tr.vods}
            va_ids = {v.video_id for v in va.vods}
            self.assertFalse(tr_ids & va_ids)
            self.assertGreater(len(tr), 0)
            self.assertGreater(len(va), 0)
            self.assertEqual(set(sm.val_video_ids), va_ids)

    def test_model_observes_and_responds_to_stake(self) -> None:
        """Simulator writes `stake` into `scalars[37]`, and `Policy.stake_emb` alters trunk/values/logits."""
        env1 = BalatroEnv(deck="b_red", stake=1)
        env8 = BalatroEnv(deck="b_red", stake=8)
        o1, _ = env1.reset(seed=42)
        o8, _ = env8.reset(seed=42)
        self.assertEqual(float(o1["scalars"][37]), 1.0)
        self.assertEqual(float(o8["scalars"][37]), 8.0)

        local_net = build_policy(self.groups, "cpu", preset="d256", embed_from="", len_buckets=1)
        m = local_net.model
        self.assertIsNotNone(m.stake_emb)
        x1 = torch.from_numpy(env1.full_obs[None]).float()
        x8 = torch.from_numpy(env8.full_obs[None]).float()

        # Value head is nonzero-initialized; trunk representation & v differ immediately across stakes
        m.eval()
        with torch.no_grad():
            _, v1 = m(x1)
            _, v8 = m(x8)
        self.assertNotEqual(float(v1.item()), float(v8.item()))

        # Policy heads start zero-init in az_run95; once trained/non-zero, stake shifts action logits & stake_emb grads
        with torch.no_grad():
            m.glob_head.weight.normal_(std=0.05)
            m.verb_head.weight.normal_(std=0.05)
        m.train()
        l1, _ = m(x1)
        l8, _ = m(x8)
        self.assertGreater(float((l8 - l1).abs().max().item()), 1e-4)
        (l1.sum() + l8.sum()).backward()
        self.assertGreater(float(m.stake_emb.weight.grad[1].abs().sum().item()), 0.0)
        self.assertGreater(float(m.stake_emb.weight.grad[8].abs().sum().item()), 0.0)

    def test_weighted_stake_curriculum_distribution(self) -> None:
        """Default RL curriculum samples all 8 stakes weighted toward Gold (40% Gold, 25% Orange, 1% White)."""
        from training.reinforcement.config import DEFAULT_STAKE_WEIGHTS
        from training.reinforcement.curriculum import TaskCurriculum

        vec = BalatroVecEnv(32, stake=8, threads=2, max_steps=100)
        try:
            cur = TaskCurriculum(
                vec,
                seed=123,
                stake_only=0,
                stake_weights=DEFAULT_STAKE_WEIGHTS,
                start_frac=0.0,
            )
            counts = {s: 0 for s in range(1, 9)}
            n_draws = 10_000
            for _ in range(n_draws):
                idx = int(cur.rng.choice(len(cur.combos), p=cur.combo_probs))
                _, st = cur.combos[idx]
                counts[st] += 1

            # Verify Gold ~40%, Orange ~25%, White ~1%, and strictly increasing weights White -> Gold
            shares = {s: counts[s] / n_draws for s in range(1, 9)}
            self.assertAlmostEqual(shares[8], 0.40, delta=0.025)
            self.assertAlmostEqual(shares[7], 0.25, delta=0.025)
            self.assertAlmostEqual(shares[6], 0.15, delta=0.020)
            self.assertAlmostEqual(shares[1], 0.01, delta=0.008)
            for s in range(1, 8):
                self.assertLess(counts[s], counts[s + 1])
        finally:
            vec.close()

    def test_round_eval_bc_and_rl_parity_and_state_bridge_fields(self) -> None:
        """Verifies `State::RoundEval` (`CASH_OUT` threshold) matches across BC and RL plus economy/boss dump parity."""
        # 1. RL side: beating a blind with jokers + consumable pauses at RoundEval (s[2]==1.0)
        import antezero_sim

        env_rl = BalatroEnv(deck="b_red", stake=1)
        g = antezero_sim.Game("PARITY1", "b_red", 1)
        jkeys = [k for k, _, _ in antezero_sim.centers() if k.startswith("j_")]
        pkeys = [k for k, _, _ in antezero_sim.centers() if k.startswith("c_")]
        p_off = pkeys.index("c_mercury")
        g.inject(f"inject_joker {jkeys.index('j_stuntman')} 0 0")
        g.inject(f"inject_joker {jkeys.index('j_cavendish')} 0 0")
        g.inject(f"inject_cons 1 {pkeys.index('c_saturn') - p_off} 0")
        g.step("select")
        env_rl.load_state_json(g.state_json(), auto_advance=False)
        obs_rl, _, _, _, info_rl = env_rl.step((ACTION_INDEX["PLAY"], [0]))
        self.assertFalse(info_rl["illegal"])
        self.assertEqual(float(obs_rl["scalars"][2]), 1.0, "RL must pause at State::RoundEval")
        self.assertTrue(bool(info_rl["action_mask"][ACTION_INDEX["CASH_OUT"]]))
        self.assertTrue(bool(info_rl["action_mask"][ACTION_INDEX["USE_CONS_0"]]))
        self.assertTrue(bool(info_rl["action_mask"][ACTION_INDEX["SELL_JOKER_0"]]))
        self.assertTrue(bool(info_rl["action_mask"][ACTION_INDEX["REORDER_JOKERS"]]))
        rl_obs_shape = env_rl.full_obs.shape
        rl_mask_shape = info_rl["action_mask"].shape

        # 2. BC side: GameState at Location.BLIND with round_won=True emits compatible RoundEval shapes
        gs = GameState(deck=Deck.RED_DECK, stake=Stake.WHITE)
        gs.location = Location.BLIND
        gs.round_won = True
        gs.round_advanced = True
        gs.ante = 4
        gs.round = 10
        gs.current_blind = BlindName.THE_HOOK  # Boss Blind beaten
        gs.current_chips = 25000
        gs.money = 12
        gs.hands_left = 2
        gs.discards_left = 1
        gs.vouchers_redeemed = [VoucherName.SEED_MONEY]
        gs.inventory.jokers = [
            Joker(name=JokerName.CREDIT_CARD),
            Joker(name=JokerName.TO_THE_MOON),
            Joker(name=JokerName.OOPS_ALL_6S),
            Joker(name=JokerName.CANIO, state={"x_mult": 3.0}),
        ]
        gs.inventory.consumables = [Planet(name=PlanetName.SATURN)]
        gs.full_deck = [PlayingCard(rank=Rank.ACE, suit=Suit.SPADES, id=1)]
        gs.played_cards_this_ante = [gs.full_deck[0]]

        dump = build_state_dump(gs)
        # Post-boss RoundEval matches Rust Game: ante incremented to 5, round normalized to 9, Boss Defeated
        self.assertEqual(dump["state"], "ROUND_EVAL")
        self.assertEqual(dump["ante"], 5)
        self.assertEqual(dump["round"], 9)
        self.assertEqual(dump["blind_states"]["Boss"], "Defeated")
        self.assertEqual(dump["blind"]["name"], "")
        self.assertEqual(dump["bankrupt_at"], -20.0)
        self.assertEqual(dump["interest_cap"], 50.0)
        self.assertEqual(dump["interest_amount"], 2.0)
        self.assertEqual(dump["probabilities"], 2.0)
        self.assertGreater(dump["round_dollars"], 0.0)
        self.assertEqual(dump["jokers"][3]["ability"]["caino_xmult"], 3.0)
        # balatro_source/functions/state_events.lua:265-267 clears played_this_ante on Boss defeat before ROUND_EVAL
        self.assertFalse(dump["deck"][0]["ability"]["played_this_ante"])

        # Mid-ante (Small/Big Blind) preserves played_this_ante
        gs_small = copy.deepcopy(gs)
        gs_small.current_blind = BlindName.SMALL
        dump_small = build_state_dump(gs_small)
        self.assertTrue(dump_small["deck"][0]["ability"]["played_this_ante"])

        env_bc = BalatroEnv()
        co_items, co_err = encode_step(
            env_bc,
            gs,
            Action(type=ActionType.CASH_OUT),
            value_target=2.0,
            sel_vmap=self.model.sel_vmap,
            sel_ht=self.model.sel_ht,
        )
        self.assertIsNone(co_err)
        self.assertEqual(len(co_items), 1)
        self.assertEqual(co_items[0].action_name, "CASH_OUT")
        self.assertEqual(co_items[0].x.shape, rl_obs_shape)
        self.assertEqual(co_items[0].mask.shape, rl_mask_shape)
        self.assertEqual(float(co_items[0].x[2]), 1.0)
        self.assertTrue(bool(co_items[0].mask[ACTION_INDEX["USE_CONS_0"]]))
        self.assertTrue(bool(co_items[0].mask[ACTION_INDEX["REORDER_JOKERS"]]))

        # Forced 1-action CashOut (no jokers, no consumables) is skipped in BC just like auto_advance in RL
        gs_bare = GameState(deck=Deck.RED_DECK, stake=Stake.WHITE)
        gs_bare.location = Location.BLIND
        gs_bare.round_won = True
        gs_bare.round_advanced = True
        gs_bare.full_deck = [PlayingCard(rank=Rank.ACE, suit=Suit.SPADES, id=1)]
        bare_items, bare_err = encode_step(
            env_bc,
            gs_bare,
            Action(type=ActionType.CASH_OUT),
            value_target=1.0,
            sel_vmap=self.model.sel_vmap,
            sel_ht=self.model.sel_ht,
        )
        self.assertIsNone(bare_err)
        self.assertEqual(len(bare_items), 0)

    def test_lua_ground_truth_parity_and_action_translation(self) -> None:
        """Verifies Balatro 1.0.1o Lua counter resets, shelf hydration, and live Lua action code translation."""
        import antezero_sim
        from training.sim.env import translate_action_to_lua_codes

        # 1. SHOP / BLIND_SELECT always expose full base_hands / base_discards (button_callbacks.lua:2929-2930)
        gs_shop = GameState(deck=Deck.RED_DECK, stake=Stake.GOLD)
        gs_shop.location = Location.SHOP
        gs_shop.base_hands = 4
        gs_shop.base_discards = 2
        gs_shop.hands_left = 1  # stale leftover from round
        gs_shop.discards_left = 0  # stale leftover from round
        gs_shop.current_chips = 999
        gs_shop.idol_card = (Rank.KING, Suit.HEARTS)
        gs_shop.mail_card_rank = Rank.QUEEN
        gs_shop.full_deck = [PlayingCard(rank=Rank.ACE, suit=Suit.SPADES, id=1)]
        dump_shop = build_state_dump(gs_shop)
        self.assertEqual(dump_shop["hands_left"], 4.0)
        self.assertEqual(dump_shop["discards_left"], 2.0)
        self.assertEqual(dump_shop["chips"], 0.0)
        self.assertEqual(dump_shop["idol"], {"rank": 13, "suit": "Hearts"})
        self.assertEqual(dump_shop["mail"], 12)

        # 2. First-shop-action fallback reconstructs shop shelf from post_state + target_card
        post_shop = copy.deepcopy(gs_shop)
        post_shop.shop_cards = [Joker(name=JokerName.JOKER)]
        post_shop.shop_vouchers = []
        post_shop.shop_packs = []
        gs_shop.money = 20
        buy_act = Action(
            type=ActionType.BUY_CARD,
            target_idx=0,
            metadata={"target_card": Joker(name=JokerName.GOLDEN_JOKER)},
        )
        env = BalatroEnv()
        try:
            items, err = encode_step(
                env,
                gs_shop,
                buy_act,
                post_state=post_shop,
                value_target=1.0,
                sel_vmap=self.model.sel_vmap,
                sel_ht=self.model.sel_ht,
            )
            self.assertIsNone(err)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].action_name, "BUY_0")
        finally:
            env.close()

        # 3. Live Lua action translation: every policy decision (including RoundEval USE/SELL/REORDER/CASH_OUT)
        # decomposes into valid native Lua AZB.act_main / antezero_bridge action codes.
        g = antezero_sim.Game("LUAPAR01", "b_red", 1)
        jkeys = [k for k, _, _ in antezero_sim.centers() if k.startswith("j_")]
        pkeys = [k for k, _, _ in antezero_sim.centers() if k.startswith("c_")]
        p_off = pkeys.index("c_mercury")
        g.inject(f"inject_joker {jkeys.index('j_stuntman')} 0 0")
        g.inject(f"inject_joker {jkeys.index('j_cavendish')} 0 0")
        g.inject(f"inject_cons 1 {pkeys.index('c_saturn') - p_off} 0")
        g.step("select")
        g.step("play 1")
        round_eval_json = g.state_json()

        codes_use = translate_action_to_lua_codes(round_eval_json, ACTION_INDEX["USE_CONS_0"])
        self.assertEqual(codes_use, ["use 0 0"])
        codes_sell = translate_action_to_lua_codes(round_eval_json, ACTION_INDEX["SELL_JOKER_0"])
        self.assertEqual(codes_sell, ["sell_joker 0"])
        codes_reorder = translate_action_to_lua_codes(round_eval_json, ACTION_INDEX["REORDER_JOKERS"], [1, 0])
        self.assertEqual(codes_reorder, ["move_joker 1 0"])
        codes_cashout = translate_action_to_lua_codes(round_eval_json, ACTION_INDEX["CASH_OUT"])
        self.assertEqual(codes_cashout, ["cash_out"])

        # Verify every translated code executes cleanly on a fresh antezero_sim.Game (oracle-matched to Lua)
        for seq in (codes_use, codes_sell, codes_reorder, codes_cashout):
            g_check = antezero_sim.Game("LUAPAR01", "b_red", 1)
            g_check.inject(f"inject_joker {jkeys.index('j_stuntman')} 0 0")
            g_check.inject(f"inject_joker {jkeys.index('j_cavendish')} 0 0")
            g_check.inject(f"inject_cons 1 {pkeys.index('c_saturn') - p_off} 0")
            g_check.step("select")
            g_check.step("play 1")
            for code in seq:
                op = code.split()[0]
                self.assertIn(
                    op,
                    {
                        "select", "skip", "reroll_boss", "play", "discard", "use",
                        "sell_joker", "sell_consumable", "move_joker", "move_hand",
                        "sort", "buy", "buy_use", "redeem", "open", "reroll",
                        "end_shop", "cash_out", "pick", "skip_pack",
                    },
                )
                g_check.step(code)

    def test_hand_hydration_zero_leakage_and_play_declared(self) -> None:
        """Reconstructed pre-decision hands must be canonically sorted (no suffix leakage) and emit PLAY_* declared verbs."""
        from game.balatro_models import HandCard

        # Pre-decision hand: Ace/King/Queen/Jack/9 of Spades (Flush) + 10d/5h/2c (remaining in post_state)
        flush_cards = [
            PlayingCard(rank=Rank.ACE, suit=Suit.SPADES, id=101),
            PlayingCard(rank=Rank.KING, suit=Suit.SPADES, id=102),
            PlayingCard(rank=Rank.QUEEN, suit=Suit.SPADES, id=103),
            PlayingCard(rank=Rank.JACK, suit=Suit.SPADES, id=104),
            PlayingCard(rank=Rank.NINE, suit=Suit.SPADES, id=105),
        ]
        remaining_cards = [
            PlayingCard(rank=Rank.TEN, suit=Suit.DIAMONDS, id=106),
            PlayingCard(rank=Rank.FIVE, suit=Suit.HEARTS, id=107),
            PlayingCard(rank=Rank.TWO, suit=Suit.CLUBS, id=108),
        ]
        pre = GameState(deck=Deck.RED_DECK, stake=Stake.GOLD)
        pre.location = Location.BLIND
        pre.round_won = False
        pre.current_blind = BlindName.SMALL
        pre.target_chips = 300
        pre.hands_left = 4
        pre.discards_left = 3
        pre.full_deck = flush_cards + remaining_cards
        pre.hand.cards = []  # unpopulated before post_state hydration

        post = copy.deepcopy(pre)
        post.hand.cards = [HandCard(card=c) for c in remaining_cards]

        act = Action(type=ActionType.PLAY_HAND, selected_cards=flush_cards)
        env = BalatroEnv()
        try:
            items, err = encode_step(
                env,
                pre,
                act,
                post_state=post,
                value_target=1.0,
                sel_vmap=self.model.sel_vmap,
                sel_ht=self.model.sel_ht,
            )
            self.assertIsNone(err)
            self.assertEqual(len(items), 1)
            it = items[0]
            # Must emit PLAY_FLUSH (declared hand verb), NOT generic PLAY
            self.assertEqual(it.action_name, "PLAY_FLUSH")
            # Canonical rank-descending order: A♠(0), K♠(1), Q♠(2), J♠(3), 10♦(4), 9♠(5), 5♥(6), 2♣(7)
            # So Flush picks MUST be [0, 1, 2, 3, 5] — NOT leaked at rightmost suffix [3, 4, 5, 6, 7]!
            self.assertEqual(it.picks.tolist(), [0, 1, 2, 3, 5])
            # Verify every pick bit is legal under HandMasker pick_masks
            for k, p in enumerate(it.picks.tolist()):
                self.assertTrue(bool((int(it.pick_masks[k]) >> p) & 1))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

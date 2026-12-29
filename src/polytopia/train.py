"""GPU-ready vectorized self-play trainer for the sparse `EnergyModel`."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from polygym.arena import evaluate, play_game
from polygym.engine.api import EngineConfig
from polygym.engine.vec import VecEngine

from .buffer import (
    SparseTransitionStore,
    batch_obs_to_torch,
    pad_legal_actions,
    slice_compact_obs,
)
from .model import EnergyModel, EnergyModelConfig, resolve_device
from .policy import EnergyPolicy


@dataclass
class TrainConfig:
    # Environment / game settings
    tribes: str = "random_regular"       # "random_regular", "random", or comma-separated tribe names
    n_players: int = 2
    map_width: int = 11
    map_preset: str = "lakes"
    game_mode: str = "domination"
    max_turns: int = 30
    n_games: int = 32
    threads: int = 0                     # 0 => auto

    # Model architecture
    backbone: str = "hybrid"             # "hybrid" or "cnn"
    d_model: int = 64
    d_pair: int = 32
    cnn_dilations: Tuple[int, ...] = (1, 2)
    n_attn_layers: int = 2
    n_heads: int = 4
    hidden: int = 128
    temperature: float = 1.0
    learn_temperature: bool = False

    # Self-play / RL optimization
    total_steps: int = 200_000
    rollout_steps: int = 2_048           # learner transitions collected per update
    batch_size: int = 256
    n_epochs: int = 4
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    turn_gamma: bool = True              # discount only when turn advances
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01               # MaxEnt regularization on Boltzmann energy policy
    energy_reg: float = 1e-4             # mild L2 anchor keeping energies well-conditioned
    max_grad_norm: float = 0.5

    # Reward shaping
    score_coef: float = 1.0 / 1000.0
    win_bonus: float = 2.0
    lead_bonus: float = 1.0

    # Snapshot league self-play
    snapshot_every: int = 25_000         # learner steps between adding a frozen snapshot to the pool
    max_pool_size: int = 12
    latest_vs_latest_prob: float = 0.5   # fraction of games where all seats run current policy

    # Runtime / IO
    device: str = "auto"
    amp: bool = True                     # mixed precision on CUDA when available
    seed: int = 0
    eval_every: int = 50_000
    eval_games: int = 10
    replay_out: bool = True
    out_dir: str = os.path.join("runs", "energy_self_play")
    resume: Optional[str] = None


def _parse_tribes(tribes_arg: str) -> str | Tuple[str, ...]:
    if tribes_arg in ("random_regular", "random"):
        return tribes_arg
    parts = [p.strip().lower() for p in tribes_arg.split(",") if p.strip()]
    return tuple(parts)


def _has_native_bf16() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _select_device_and_amp(device_arg: str, use_amp: bool) -> Tuple[torch.device, bool, torch.dtype]:
    device = resolve_device(device_arg)
    amp_enabled = bool(use_amp and device.type == "cuda")
    if amp_enabled:
        amp_dtype = torch.bfloat16 if _has_native_bf16() else torch.float16
    else:
        amp_dtype = torch.float32
    return device, amp_enabled, amp_dtype


def _build_env_config(cfg: TrainConfig) -> EngineConfig:
    tribes = _parse_tribes(cfg.tribes)
    n_players = cfg.n_players if isinstance(tribes, str) else len(tribes)
    return EngineConfig(
        tribes=tribes,
        n_players=n_players,
        map_width=cfg.map_width,
        map_preset=cfg.map_preset,
        game_mode=cfg.game_mode,
        controllers=["agent"] * n_players,
        max_turns=cfg.max_turns,
        obs_format="compact",
    )


def _compute_terminal_rewards(
    status: int,
    winner_pid: int,
    scores_row: np.ndarray,
    cfg: TrainConfig,
) -> Dict[int, float]:
    n_players = len(scores_row)
    rewards: Dict[int, float] = {}
    if status == 1 and winner_pid > 0:
        for seat in range(n_players):
            rewards[seat] = cfg.win_bonus if (seat + 1) == winner_pid else -cfg.win_bonus
    else:
        # Cut off at max_turns: reward sole leader(s) relative to others
        best = scores_row.max()
        leaders = np.flatnonzero(scores_row == best)
        if len(leaders) == 1:
            lead_seat = int(leaders[0])
            for seat in range(n_players):
                rewards[seat] = cfg.lead_bonus if seat == lead_seat else -cfg.lead_bonus
        else:
            for seat in range(n_players):
                rewards[seat] = 0.0
    return rewards


class SnapshotPool:
    """Rolling pool of frozen past `EnergyModel` weights for league self-play."""

    def __init__(self, max_size: int = 12):
        self.max_size = max_size
        self.snapshots: List[Tuple[int, Dict[str, torch.Tensor]]] = []

    def add(self, step: int, model: EnergyModel) -> None:
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.snapshots.append((int(step), state))
        if len(self.snapshots) > self.max_size:
            # Keep first snapshot as a permanent anchor and drop oldest middle entry
            self.snapshots.pop(1 if len(self.snapshots) > 2 else 0)

    def __len__(self) -> int:
        return len(self.snapshots)


def _assign_game_roles(
    rng: np.random.Generator,
    n_players: int,
    pool_size: int,
    latest_vs_latest_prob: float,
) -> Tuple[int, int]:
    """Return `(learner_seat, snapshot_index)` where `snapshot_index == -1` means all seats are latest."""
    if pool_size == 0 or rng.random() < latest_vs_latest_prob:
        return -1, -1  # all seats controlled by latest model
    learner_seat = int(rng.integers(0, n_players))
    # Bias half the time toward the most recent snapshot, half uniformly over the pool
    if pool_size > 1 and rng.random() < 0.5:
        snap_idx = pool_size - 1
    else:
        snap_idx = int(rng.integers(0, pool_size))
    return learner_seat, snap_idx


def _run_ppo_update(
    model: EnergyModel,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    items: List[Dict],
    cfg: TrainConfig,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
) -> Dict[str, float]:
    from .buffer import iter_minibatches

    model.train()
    stats = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "energy": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
        "temperature": float(model.temperature.item()),
    }
    n_batches = 0

    for _ in range(cfg.n_epochs):
        for batch in iter_minibatches(items, cfg.batch_size, device, normalize_adv=True, rng=rng):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                values, log_probs, entropy, mean_energy = model.evaluate_actions(
                    batch.obs,
                    batch.actions,
                    batch.legal_ids,
                    batch.legal_valid,
                )
                log_ratio = (log_probs - batch.old_log_probs).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * batch.advantages
                surr2 = ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * batch.advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.smooth_l1_loss(values, batch.returns)
                ent_mean = entropy.mean()
                # Mild energy magnitude regularization keeps logits well-scaled over long self-play runs.
                e_reg = cfg.energy_reg * (mean_energy ** 2)
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * ent_mean + e_reg

            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()

            stats["policy_loss"] += float(policy_loss.item())
            stats["value_loss"] += float(value_loss.item())
            stats["entropy"] += float(ent_mean.item())
            stats["energy"] += float(mean_energy.item())
            stats["approx_kl"] += float(approx_kl)
            stats["clip_frac"] += float(clip_frac)
            n_batches += 1

    if n_batches > 0:
        for k in ("policy_loss", "value_loss", "entropy", "energy", "approx_kl", "clip_frac"):
            stats[k] /= n_batches
    return stats


def _evaluate_model(
    model: EnergyModel,
    cfg: TrainConfig,
    device: torch.device,
    seed: int = 50_000,
    opponents: Sequence[str] = ("random", "bot:easy", "bot:normal"),
    replay_path: Optional[str] = None,
) -> Dict[str, Any]:
    tribes = _parse_tribes(cfg.tribes)
    if isinstance(tribes, tuple) and len(tribes) != 2:
        eval_tribes: Any = "random_regular"
    else:
        eval_tribes = tribes
    pol = EnergyPolicy(model, deterministic=True, device=device, name="energy")
    summary: Dict[str, Any] = {}
    for opp in opponents:
        res = evaluate(
            pol,
            opp,
            n_games=cfg.eval_games,
            tribes=eval_tribes,
            map_width=cfg.map_width,
            map_preset=cfg.map_preset,
            max_turns=cfg.max_turns,
            obs_format="compact",
            seed=seed,
            verbose=False,
        )
        summary[opp] = {
            "win_rate": res["win_rate"],
            "lead_rate": res["lead_rate"],
            "loss_rate": res["loss_rate"],
            "mean_score": res["mean_score"],
            "mean_opp_score": res["mean_best_opponent_score"],
        }
    if replay_path:
        play_game(
            [pol, "bot:normal"],
            tribes=eval_tribes,
            seed=seed,
            map_width=cfg.map_width,
            map_preset=cfg.map_preset,
            max_turns=cfg.max_turns,
            obs_format="compact",
            replay=replay_path,
        )
    return summary


def train(cfg: TrainConfig) -> Dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(asdict(cfg), fh, indent=2)

    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device, amp_enabled, amp_dtype = _select_device_and_amp(cfg.device, cfg.amp)
    env_cfg = _build_env_config(cfg)
    n_players = env_cfg.n_players or (len(env_cfg.tribes) if not isinstance(env_cfg.tribes, str) else 2)
    threads = cfg.threads or os.cpu_count() or 1

    print(
        f"Training EnergyModel | device={device} amp={amp_enabled} ({amp_dtype}) "
        f"| tribes={cfg.tribes} n_players={n_players} map={cfg.map_width}x{cfg.map_width} "
        f"| n_games={cfg.n_games} threads={threads}"
    )

    if cfg.resume:
        model, extra = EnergyModel.load_checkpoint(cfg.resume, device=device)
        start_step = int(extra.get("steps", 0))
        print(f"Resumed from {cfg.resume} at step {start_step}")
    else:
        model_cfg = EnergyModelConfig(
            map_width=cfg.map_width,
            d_model=cfg.d_model,
            d_pair=cfg.d_pair,
            cnn_dilations=cfg.cnn_dilations,
            n_attn_layers=cfg.n_attn_layers,
            n_heads=cfg.n_heads,
            backbone=cfg.backbone,
            hidden=cfg.hidden,
            temperature=cfg.temperature,
            learn_temperature=cfg.learn_temperature,
        )
        model = EnergyModel(model_cfg).to(device)
        start_step = 0

    print(f"Model parameters: {model.count_parameters():,}")

    # Dedicated frozen opponent model for snapshot league games (avoids reloading from disk)
    opp_model = EnergyModel(model.config).to(device)
    opp_model.eval()
    loaded_snap_step: Optional[int] = None
    pool = SnapshotPool(max_size=cfg.max_pool_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    vec = VecEngine(env_cfg, n_games=cfg.n_games, threads=threads)
    next_seed = int(cfg.seed * 10_000 + 1)
    init_seeds = list(range(next_seed, next_seed + cfg.n_games))
    next_seed += cfg.n_games
    vec.reset(init_seeds)

    store = SparseTransitionStore(cfg.n_games, n_players)
    prev_scores = vec.scores().astype(np.float32).copy()
    game_roles = [_assign_game_roles(rng, n_players, len(pool), cfg.latest_vs_latest_prob) for _ in range(cfg.n_games)]

    learner_steps = start_step
    episodes_done = 0
    last_snapshot = start_step
    last_eval = start_step
    update_idx = 0
    t_start = time.perf_counter()
    history: List[Dict[str, Any]] = []

    target_steps = start_step + cfg.total_steps

    while learner_steps < target_steps:
        model.eval()
        while store.num_ready() + store.num_open() < cfg.rollout_steps:
            obs_batch = vec.observe()
            offsets, flat_legal = vec.legal_actions()
            cur_players = vec.current_players()  # 1-indexed player id
            turns = vec.turns()
            scores = vec.scores().astype(np.float32)

            # Partition games into latest-model vs snapshot-opponent seats
            latest_games: List[int] = []
            snap_by_idx: Dict[int, List[int]] = {}
            actions = np.full(cfg.n_games, -1, dtype=np.int64)

            for g in range(cfg.n_games):
                seat = int(cur_players[g]) - 1
                l_seat, s_idx = game_roles[g]
                if l_seat == -1 or seat == l_seat or s_idx < 0 or s_idx >= len(pool):
                    latest_games.append(g)
                else:
                    snap_by_idx.setdefault(s_idx, []).append(g)

            # Score all latest-model decisions in one GPU/CPU batch
            if latest_games:
                l_obs = [slice_compact_obs(obs_batch, g) for g in latest_games]
                l_legals = [flat_legal[offsets[g]:offsets[g + 1]].astype(np.int64, copy=True) for g in latest_games]
                obs_t = batch_obs_to_torch(l_obs, device)
                ids_np, valid_np = pad_legal_actions(l_legals)
                ids_t = torch.from_numpy(ids_np).to(device)
                valid_t = torch.from_numpy(valid_np).to(device)

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    act_t, logp_t, val_t = model.act(obs_t, ids_t, valid_t, deterministic=False)

                act_np = act_t.cpu().numpy()
                logp_np = logp_t.float().cpu().numpy()
                val_np = val_t.float().cpu().numpy()

                for i, g in enumerate(latest_games):
                    seat = int(cur_players[g]) - 1
                    actions[g] = int(act_np[i])
                    store.add(
                        game=g,
                        seat=seat,
                        obs_row=l_obs[i],
                        legal=l_legals[i],
                        action=int(act_np[i]),
                        log_prob=float(logp_np[i]),
                        value=float(val_np[i]),
                        turn=int(turns[g]),
                    )

            # Score frozen snapshot opponent seats grouped by snapshot index
            for s_idx, g_list in snap_by_idx.items():
                snap_step, snap_state = pool.snapshots[s_idx]
                if loaded_snap_step != snap_step:
                    opp_model.load_state_dict(snap_state)
                    loaded_snap_step = snap_step
                s_obs = [slice_compact_obs(obs_batch, g) for g in g_list]
                s_legals = [flat_legal[offsets[g]:offsets[g + 1]].astype(np.int64, copy=True) for g in g_list]
                obs_t = batch_obs_to_torch(s_obs, device)
                ids_np, valid_np = pad_legal_actions(s_legals)
                ids_t = torch.from_numpy(ids_np).to(device)
                valid_t = torch.from_numpy(valid_np).to(device)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    act_t, _, _ = opp_model.act(obs_t, ids_t, valid_t, deterministic=False)
                act_np = act_t.cpu().numpy()
                for i, g in enumerate(g_list):
                    actions[g] = int(act_np[i])

            vec.step(actions)

            new_scores = vec.scores().astype(np.float32)
            statuses = vec.status()
            winners = vec.winners()

            # Credit per-step score deltas to every open latest-policy seat (captures lost cities/tiles too)
            if cfg.score_coef != 0.0:
                score_deltas = (new_scores - prev_scores) * cfg.score_coef
                for g in range(cfg.n_games):
                    l_seat, _ = game_roles[g]
                    seats_to_credit = range(n_players) if l_seat == -1 else (l_seat,)
                    for seat in seats_to_credit:
                        delta = float(score_deltas[g, seat])
                        if delta != 0.0:
                            store.credit_reward(g, seat, delta)

            done_games = np.flatnonzero(statuses != 0)
            if len(done_games) > 0:
                reset_seeds = []
                for g_raw in done_games:
                    g = int(g_raw)
                    st = int(statuses[g])
                    term_rewards = _compute_terminal_rewards(st, int(winners[g]), new_scores[g], cfg)
                    # Only credit terminal reward for seats controlled by latest policy
                    l_seat, _ = game_roles[g]
                    if l_seat != -1:
                        term_rewards = {s: r for s, r in term_rewards.items() if s == l_seat}
                    # Treat both elimination/win (status==1) and max-turn cutoff with lead_bonus (status==2)
                    # as terminal episodes so critic bootstrap values are never double-counted with lead_bonus.
                    store.finish_game(g, term_rewards, is_terminal=True)
                    game_roles[g] = _assign_game_roles(rng, n_players, len(pool), cfg.latest_vs_latest_prob)
                    reset_seeds.append(next_seed)
                    next_seed += 1
                    episodes_done += 1
                vec.reset(reset_seeds, games=done_games.tolist())
                new_scores[done_games] = vec.scores()[done_games].astype(np.float32)

            prev_scores = new_scores

            if store.num_ready() + store.num_open() >= cfg.rollout_steps:
                break

        # Bootstrap open trajectories at rollout boundary with current critic
        open_obs_list: List[Dict[str, np.ndarray]] = []
        open_keys: List[Tuple[int, int]] = []
        for (g, seat), traj in store._open.items():
            if traj:
                open_keys.append((g, seat))
                open_obs_list.append(traj[-1]["obs"])
        boots: Dict[Tuple[int, int], float] = {}
        if open_obs_list:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                _, _, v_open = model.forward_trunk(batch_obs_to_torch(open_obs_list, device))
            v_np = v_open.float().cpu().numpy()
            for key, v in zip(open_keys, v_np):
                boots[key] = float(v)
        store.flush_open(boots)

        items, raw_adv = store.compute_gae(gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, turn_gamma=cfg.turn_gamma)
        n_batch_steps = len(items)
        learner_steps += n_batch_steps
        update_idx += 1

        # Cosine LR decay across training
        progress = min(max((learner_steps - start_step) / max(cfg.total_steps, 1), 0.0), 1.0)
        cur_lr = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        metrics = _run_ppo_update(model, optimizer, scaler, items, cfg, device, amp_enabled, amp_dtype, rng)
        elapsed = time.perf_counter() - t_start
        sps = (learner_steps - start_step) / max(elapsed, 1e-6)
        rec = {
            "update": update_idx,
            "steps": learner_steps,
            "episodes": episodes_done,
            "sps": round(sps, 1),
            "lr": round(cur_lr, 6),
            "pool_size": len(pool),
            "adv_std": round(float(raw_adv.std()) if len(raw_adv) else 0.0, 4),
            **{k: round(v, 4) for k, v in metrics.items()},
        }
        history.append(rec)
        print(
            f"[upd {update_idx:4d} | steps {learner_steps:7d}/{target_steps} | ep {episodes_done:5d} | {sps:6.0f} sps] "
            f"pi={metrics['policy_loss']:+.3f} vf={metrics['value_loss']:.3f} ent={metrics['entropy']:.2f} "
            f"E={metrics['energy']:+.2f} kl={metrics['approx_kl']:.4f} pool={len(pool)}"
        )

        if learner_steps - last_snapshot >= cfg.snapshot_every:
            last_snapshot = learner_steps
            pool.add(learner_steps, model)
            snap_path = out_dir / f"snapshot_{learner_steps}.pt"
            model.save_checkpoint(snap_path, extra={"steps": learner_steps, "episodes": episodes_done})

        if cfg.eval_every > 0 and learner_steps - last_eval >= cfg.eval_every:
            last_eval = learner_steps
            eval_res = _evaluate_model(model, cfg, device)
            print("  eval:", " | ".join(
                f"{k}: lead={v['lead_rate']*100:.0f}% win={v['win_rate']*100:.0f}%"
                for k, v in eval_res.items()
            ))
            rec["eval"] = eval_res

    final_path = out_dir / "model.pt"
    model.save_checkpoint(final_path, extra={"steps": learner_steps, "episodes": episodes_done})
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    print(f"Saved final checkpoint to {final_path}")

    final_eval: Dict[str, Any] = {}
    if cfg.eval_games > 0:
        replay_file = str(out_dir / "eval_game.html") if cfg.replay_out else None
        final_eval = _evaluate_model(model, cfg, device, replay_path=replay_file)
        print("\nFinal evaluation (vs baselines, alternating seats):")
        for opp, v in final_eval.items():
            print(
                f"  vs {opp:<12s}: win={v['win_rate']*100:5.1f}%  lead={v['lead_rate']*100:5.1f}%  "
                f"loss={v['loss_rate']*100:5.1f}%  score={v['mean_score']:6.0f} vs {v['mean_opp_score']:6.0f}"
            )
        if replay_file:
            print(f"Replay saved to {replay_file}")

    return {"model_path": str(final_path), "steps": learner_steps, "episodes": episodes_done, "eval": final_eval}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train a sparse EnergyModel via GPU-ready multi-tribe self-play.")
    ap.add_argument("--tribes", default="random_regular", help="'random_regular', 'random', or comma-separated tribes")
    ap.add_argument("--n-players", type=int, default=2)
    ap.add_argument("--width", type=int, default=11)
    ap.add_argument("--preset", default="lakes")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--n-games", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0)

    ap.add_argument("--backbone", default="hybrid", choices=("hybrid", "cnn"))
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--d-pair", type=int, default=32)
    ap.add_argument("--n-attn-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--learn-temperature", action="store_true")

    ap.add_argument("--steps", type=int, default=200_000, dest="total_steps")
    ap.add_argument("--rollout-steps", type=int, default=2_048)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--no-turn-gamma", action="store_true")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--win-bonus", type=float, default=2.0)
    ap.add_argument("--lead-bonus", type=float, default=1.0)
    ap.add_argument("--snapshot-every", type=int, default=25_000)
    ap.add_argument("--latest-prob", type=float, default=0.5, dest="latest_vs_latest_prob")

    ap.add_argument("--device", default="auto", help="'auto', 'cuda', 'mps', or 'cpu'")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--eval-games", type=int, default=10)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--out", default=os.path.join("runs", "energy_self_play"), dest="out_dir")
    ap.add_argument("--resume", default=None)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig(
        tribes=args.tribes,
        n_players=args.n_players,
        map_width=args.width,
        map_preset=args.preset,
        max_turns=args.max_turns,
        n_games=args.n_games,
        threads=args.threads,
        backbone=args.backbone,
        d_model=args.d_model,
        d_pair=args.d_pair,
        n_attn_layers=args.n_attn_layers,
        n_heads=args.n_heads,
        hidden=args.hidden,
        temperature=args.temperature,
        learn_temperature=args.learn_temperature,
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        turn_gamma=not args.no_turn_gamma,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        win_bonus=args.win_bonus,
        lead_bonus=args.lead_bonus,
        snapshot_every=args.snapshot_every,
        latest_vs_latest_prob=args.latest_vs_latest_prob,
        device=args.device,
        amp=not args.no_amp,
        seed=args.seed,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        replay_out=not args.no_replay,
        out_dir=args.out_dir,
        resume=args.resume,
    )
    train(cfg)


if __name__ == "__main__":
    main()

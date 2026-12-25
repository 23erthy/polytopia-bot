"""Sparse rollout buffer for multi-seat vectorized self-play with turn-boundary GAE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class RolloutBatch:
    obs: Dict[str, torch.Tensor]
    actions: torch.Tensor          # (B,) int64
    old_log_probs: torch.Tensor    # (B,) float32
    old_values: torch.Tensor       # (B,) float32
    advantages: torch.Tensor       # (B,) float32
    returns: torch.Tensor          # (B,) float32
    legal_ids: torch.Tensor        # (B, L) int64 (-1 padded)
    legal_valid: torch.Tensor      # (B, L) bool


def pad_legal_actions(rows: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Pad variable-length legal action arrays to `(B, max_len)` with `-1` and a bool valid mask."""
    max_len = max((len(r) for r in rows), default=1)
    max_len = max(max_len, 1)
    ids = np.full((len(rows), max_len), -1, dtype=np.int64)
    valid = np.zeros((len(rows), max_len), dtype=bool)
    for i, r in enumerate(rows):
        n = len(r)
        if n > 0:
            ids[i, :n] = r
            valid[i, :n] = True
    return ids, valid


def slice_compact_obs(obs: Dict[str, np.ndarray], row_idx: int) -> Dict[str, np.ndarray]:
    """Copy a single game's row from a batched compact observation dict."""
    return {
        "tiles": obs["tiles"][row_idx].copy(),
        "self": obs["self"][row_idx].copy(),
        "techs": obs["techs"][row_idx].copy(),
        "opponents": obs["opponents"][row_idx].copy(),
    }


def batch_obs_to_torch(
    obs_list: List[Dict[str, np.ndarray]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Stack compact obs dicts into contiguous tensors on `device` (pinned async copy on CUDA)."""
    use_pin = device.type == "cuda"
    out: Dict[str, torch.Tensor] = {}
    for key in ("tiles", "self", "techs", "opponents"):
        arr = np.stack([o[key] for o in obs_list], axis=0)
        t = torch.from_numpy(arr)
        if use_pin:
            t = t.pin_memory()
        out[key] = t.to(device, non_blocking=use_pin)
    return out


class SparseTransitionStore:
    """Collects learner transitions across parallel games and seats.

    Polytopia turns contain variable numbers of commands (1-30+) and self-play interleaves
    all seats. Each `(game, seat)` stream maintains its own contiguous segment so reward
    crediting, bootstrapping, and turn-boundary discounting (`gamma ** delta_turn`) are exact.
    """

    def __init__(self, n_games: int, n_players: int):
        self.n_games = n_games
        self.n_players = n_players
        self._open: Dict[Tuple[int, int], List[Dict]] = {}
        self._ready: List[Dict] = []

    def add(
        self,
        game: int,
        seat: int,
        obs_row: Dict[str, np.ndarray],
        legal: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
        turn: int,
    ) -> None:
        key = (int(game), int(seat))
        traj = self._open.setdefault(key, [])
        traj.append(
            {
                "obs": obs_row,
                "legal": np.asarray(legal, dtype=np.int64),
                "action": int(action),
                "log_prob": float(log_prob),
                "value": float(value),
                "turn": int(turn),
                "reward": 0.0,
                "done": False,
                "segment_end": False,
                "next_turn": int(turn),
                "next_value": 0.0,
            }
        )

    def credit_reward(self, game: int, seat: int, reward: float) -> None:
        """Add reward to the most recent open transition of `(game, seat)`."""
        traj = self._open.get((int(game), int(seat)))
        if traj:
            traj[-1]["reward"] += float(reward)

    def _close_segment(self, traj: List[Dict], done: bool, bootstrap: float) -> None:
        if not traj:
            return
        for i in range(len(traj) - 1):
            traj[i]["next_turn"] = traj[i + 1]["turn"]
            traj[i]["next_value"] = traj[i + 1]["value"]
            traj[i]["done"] = False
            traj[i]["segment_end"] = False
        traj[-1]["done"] = bool(done)
        traj[-1]["segment_end"] = True
        traj[-1]["next_turn"] = traj[-1]["turn"] + 1
        traj[-1]["next_value"] = 0.0 if done else float(bootstrap)
        self._ready.extend(traj)

    def finish_game(
        self,
        game: int,
        terminal_rewards: Dict[int, float],
        is_terminal: bool,
        bootstrap_values: Optional[Dict[int, float]] = None,
    ) -> None:
        """Close every open seat trajectory for `game` upon win/loss or max-turn cutoff."""
        for seat in range(self.n_players):
            key = (int(game), seat)
            traj = self._open.pop(key, None)
            if not traj:
                continue
            if seat in terminal_rewards:
                traj[-1]["reward"] += float(terminal_rewards[seat])
            boot = 0.0 if is_terminal else float((bootstrap_values or {}).get(seat, traj[-1]["value"]))
            self._close_segment(traj, done=is_terminal, bootstrap=boot)

    def flush_open(self, bootstrap_values: Optional[Dict[Tuple[int, int], float]] = None) -> None:
        """Finalize still-open trajectories at rollout end using critic bootstrap values."""
        boots = bootstrap_values or {}
        for key, traj in list(self._open.items()):
            if not traj:
                continue
            boot = float(boots.get(key, traj[-1]["value"]))
            self._close_segment(traj, done=False, bootstrap=boot)
        self._open.clear()

    def num_ready(self) -> int:
        return len(self._ready)

    def num_open(self) -> int:
        return sum(len(t) for t in self._open.values())

    def compute_gae(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        turn_gamma: bool = True,
    ) -> Tuple[List[Dict], np.ndarray]:
        """Compute GAE advantages and returns on all ready transitions, then clear the store."""
        items = self._ready
        self._ready = []
        n = len(items)
        if n == 0:
            return [], np.zeros(0, dtype=np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for i in range(n - 1, -1, -1):
            step = items[i]
            if step["done"]:
                g = 0.0
                gae = 0.0
            elif step["segment_end"]:
                g = gamma
                gae = 0.0
            elif turn_gamma:
                dt = max(step["next_turn"] - step["turn"], 0)
                g = gamma ** dt
            else:
                g = gamma

            delta = step["reward"] + g * step["next_value"] - step["value"]
            gae = delta + g * gae_lambda * gae
            advantages[i] = gae
            step["advantage"] = float(gae)
            step["return"] = float(gae + step["value"])

        return items, advantages


def iter_minibatches(
    items: List[Dict],
    batch_size: int,
    device: torch.device,
    normalize_adv: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Iterator[RolloutBatch]:
    """Yield shuffled GPU/CPU minibatches from finalized rollout items."""
    n = len(items)
    if n == 0:
        return
    if rng is None:
        rng = np.random.default_rng()
    perm = rng.permutation(n)
    use_pin = device.type == "cuda"

    all_adv = np.asarray([s["advantage"] for s in items], dtype=np.float32)
    if normalize_adv and n > 1:
        std = float(all_adv.std())
        if std > 1e-8:
            all_adv = (all_adv - float(all_adv.mean())) / (std + 1e-8)
        else:
            all_adv = all_adv - float(all_adv.mean())

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        if use_pin:
            t = t.pin_memory()
        return t.to(device, non_blocking=use_pin)

    for start in range(0, n, batch_size):
        idxs = perm[start:start + batch_size]
        sub = [items[i] for i in idxs]
        obs = batch_obs_to_torch([s["obs"] for s in sub], device)
        legal_ids, legal_valid = pad_legal_actions([s["legal"] for s in sub])
        yield RolloutBatch(
            obs=obs,
            actions=_to_dev(np.asarray([s["action"] for s in sub], dtype=np.int64)),
            old_log_probs=_to_dev(np.asarray([s["log_prob"] for s in sub], dtype=np.float32)),
            old_values=_to_dev(np.asarray([s["value"] for s in sub], dtype=np.float32)),
            advantages=_to_dev(all_adv[idxs].astype(np.float32, copy=False)),
            returns=_to_dev(np.asarray([s["return"] for s in sub], dtype=np.float32)),
            legal_ids=_to_dev(legal_ids),
            legal_valid=_to_dev(legal_valid),
        )

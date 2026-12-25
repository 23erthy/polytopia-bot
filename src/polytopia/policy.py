"""Adapter allowing `EnergyModel` checkpoints to play in `polygym.arena` and self-play pools."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from .buffer import pad_legal_actions
from .model import EnergyModel, resolve_device


class EnergyPolicy:
    """PolyGym-compatible callable policy `policy(engine, player_id) -> int`."""

    def __init__(
        self,
        model: EnergyModel,
        deterministic: bool = True,
        device: Optional[str | torch.device] = None,
        name: Optional[str] = None,
    ):
        self.model = model
        self.deterministic = deterministic
        self.device = resolve_device(device) if device is not None else next(model.parameters()).device
        self.name = name or "energy"
        self.illegal = 0
        self._rng = np.random.default_rng()

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed))

    def _obs_to_batch(self, obs: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        return {
            k: torch.from_numpy(np.asarray(obs[k])[None, ...]).to(self.device)
            for k in ("tiles", "self", "techs", "opponents")
        }

    @torch.no_grad()
    def __call__(self, engine, player_id: int) -> int:
        legal = np.asarray(engine.get_legal_actions(), dtype=np.int64)
        if legal.size == 0:
            raise RuntimeError("EnergyPolicy called with no legal actions")
        if legal.size == 1:
            return int(legal[0])

        obs = engine.observe(player_id)
        if "tiles" not in obs:
            raise ValueError(
                "EnergyPolicy requires compact observations; pass obs_format='compact' to play_game/evaluate/tournament"
            )
        obs_t = self._obs_to_batch(obs)
        ids_np, valid_np = pad_legal_actions([legal])
        ids_t = torch.from_numpy(ids_np).to(self.device)
        valid_t = torch.from_numpy(valid_np).to(self.device)

        was_training = self.model.training
        self.model.eval()
        try:
            dist, _ = self.model.distribution(obs_t, ids_t, valid_t)
            if self.deterministic:
                pos = int(dist.logits[0].argmax().item())
            else:
                probs = dist.logp[0].exp().float().cpu().numpy()
                probs = probs * valid_np[0]
                s = probs.sum()
                if s <= 0 or not np.isfinite(s):
                    pos = int(dist.logits[0].argmax().item())
                else:
                    probs /= s
                    pos = int(self._rng.choice(len(probs), p=probs))
        finally:
            if was_training:
                self.model.train()

        return int(legal[pos])

    @classmethod
    def load(
        cls,
        path: str | Path,
        deterministic: bool = True,
        device: str | torch.device = "auto",
        name: Optional[str] = None,
    ) -> "EnergyPolicy":
        model, _ = EnergyModel.load_checkpoint(path, device=device)
        return cls(model, deterministic=deterministic, device=next(model.parameters()).device, name=name or Path(path).stem)

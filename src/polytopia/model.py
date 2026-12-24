import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class EnergyModel(nn.Module):
    def __init__(
        self,
        name: str,
        venv: DummyVecEnv,
        n_steps: int = 512,
        batch_size: int = 256,
        n_epochs: int = 4,
        gamma: float = 0.995,
        ent_coef: float = 0.01,
        seed: int = 11,
        device: str | torch.device = "cpu",
        verbose: bool = True,
        policy_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.name = name
        self.venv = venv
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.seed = seed
        self.device = device
        self.verbose = verbose
        self.policy_kwargs = policy_kwargs

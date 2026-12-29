"""Unit and integration tests for EnergyModel, SparseTransitionStore, EnergyPolicy, and self-play trainer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from polygym.arena import play_game
from polygym.engine.api import EngineConfig, make_engine
from polygym.engine.codec import ActionCodec
from polygym.engine.vec import VecEngine

from polytopia.buffer import (
    SparseTransitionStore,
    batch_obs_to_torch,
    iter_minibatches,
    pad_legal_actions,
    slice_compact_obs,
)
from polytopia.model import EnergyModel, EnergyModelConfig, resolve_device
from polytopia.policy import EnergyPolicy
from polytopia.train import TrainConfig, train


def _make_dummy_obs(batch_size: int = 3, width: int = 11, n_players: int = 2) -> dict:
    tiles = np.zeros((batch_size, 18, width, width), dtype=np.int16)
    tiles[:, 0] = 1                                         # explored
    tiles[:, 1] = np.random.randint(0, 9, (batch_size, width, width))  # terrain
    tiles[:, 2] = np.random.randint(0, 10, (batch_size, width, width)) # resource
    tiles[:, 3] = np.random.randint(0, 56, (batch_size, width, width)) # improvement
    tiles[:, 5] = np.random.randint(0, n_players + 2, (batch_size, width, width))
    tiles[:, 12] = np.random.randint(0, 63, (batch_size, width, width)) # unit_type
    tiles[:, 13] = np.random.randint(0, n_players + 2, (batch_size, width, width))
    tiles[:, 14] = 10
    tiles[:, 15] = np.random.randint(0, 8, (batch_size, width, width))
    tiles[:, 16] = np.random.randint(0, 512, (batch_size, width, width))
    tiles[:, 17] = np.random.randint(0, 63, (batch_size, width, width))
    me = np.zeros((batch_size, 10), dtype=np.int32)
    me[:, 0] = 5
    me[:, 5] = 3
    me[:, 8] = -1
    me[:, 9] = -1
    techs = np.random.randint(0, 2, (batch_size, 50), dtype=np.int8)
    opps = np.zeros((batch_size, max(1, n_players - 1), 8), dtype=np.int32)
    opps[:, :, 0] = 1
    opps[:, :, 1] = 1
    return {
        "tiles": torch.from_numpy(tiles),
        "self": torch.from_numpy(me),
        "techs": torch.from_numpy(techs),
        "opponents": torch.from_numpy(opps),
    }


@pytest.mark.parametrize("backbone", ["hybrid", "cnn"])
@pytest.mark.parametrize("n_players", [2, 4])
def test_energy_model_forward_and_sparse_math(backbone: str, n_players: int) -> None:
    width = 11
    codec = ActionCodec(width)
    cfg = EnergyModelConfig(map_width=width, d_model=32, d_pair=16, n_attn_layers=1, n_heads=4, hidden=64, backbone=backbone)
    model = EnergyModel(cfg)
    obs = _make_dummy_obs(batch_size=3, width=width, n_players=n_players)

    # Mix move, attack, tile, and global action IDs
    move_id = codec.blocks["move"][0] + 10
    atk_id = codec.blocks["attack"][0] + 12
    build_id = codec.blocks["build"][0] + 5
    end_id = codec.blocks["end_turn"][0]
    legals = [
        np.array([move_id, atk_id, build_id, end_id], dtype=np.int64),
        np.array([move_id, end_id], dtype=np.int64),
        np.array([end_id], dtype=np.int64),
    ]
    ids_np, valid_np = pad_legal_actions(legals)
    ids_t = torch.from_numpy(ids_np)
    valid_t = torch.from_numpy(valid_np)

    dist, values = model.distribution(obs, ids_t, valid_t)
    assert values.shape == (3,)
    # Probabilities over legal actions must sum exactly to 1 for every row
    probs = dist.logp.exp() * valid_t
    assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)
    # Invalid padded entries must carry zero probability
    assert (probs[~valid_t] == 0.0).all()

    actions, logp_act, _ = model.act(obs, ids_t, valid_t, deterministic=False)
    for i, legal in enumerate(legals):
        assert int(actions[i].item()) in legal

    # evaluate_actions must agree with act's log_prob and produce finite gradients
    vals_e, logp_e, entropy, mean_e = model.evaluate_actions(obs, actions, ids_t, valid_t)
    assert torch.allclose(logp_e, logp_act, atol=1e-5)
    assert torch.allclose(vals_e, values, atol=1e-5)
    assert (entropy >= -1e-6).all()
    assert entropy[2].item() == pytest.approx(0.0, abs=1e-5)  # single legal action => 0 entropy
    assert torch.isfinite(mean_e)

    loss = -logp_e.mean() + vals_e.pow(2).mean() - 0.01 * entropy.mean()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


def test_checkpoint_roundtrip(tmp_path) -> None:
    cfg = EnergyModelConfig(map_width=11, d_model=32, d_pair=16, n_attn_layers=1, n_heads=4, hidden=64, learn_temperature=True)
    model = EnergyModel(cfg)
    ckpt = tmp_path / "energy.pt"
    model.save_checkpoint(ckpt, extra={"steps": 1234})

    loaded, extra = EnergyModel.load_checkpoint(ckpt, device="cpu")
    assert extra["steps"] == 1234
    assert loaded.config == model.config

    obs = _make_dummy_obs(batch_size=2, width=11, n_players=2)
    codec = ActionCodec(11)
    ids = torch.tensor([[codec.blocks["end_turn"][0], codec.blocks["research"][0]]], dtype=torch.long).repeat(2, 1)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        d1, v1 = model.eval().distribution(obs, ids, valid)
        d2, v2 = loaded.eval().distribution(obs, ids, valid)
    assert torch.allclose(d1.energies, d2.energies, atol=1e-6)
    assert torch.allclose(v1, v2, atol=1e-6)


def test_turn_boundary_gae() -> None:
    store = SparseTransitionStore(n_games=1, n_players=2)
    dummy_obs = {k: v[0].numpy() for k, v in _make_dummy_obs(1).items()}
    legal = np.array([0, 1], dtype=np.int64)

    # Same turn (turn 1 -> turn 1) => discount = 1.0 under turn_gamma=True
    store.add(0, 0, dummy_obs, legal, 0, -0.5, 0.0, turn=1)
    store.add(0, 0, dummy_obs, legal, 1, -0.5, 0.0, turn=1)
    # Advances to turn 2 => discount = gamma
    store.add(0, 0, dummy_obs, legal, 0, -0.5, 0.0, turn=2)
    store.credit_reward(0, 0, 1.0)
    store.finish_game(0, terminal_rewards={0: 0.0}, is_terminal=True)

    items, adv = store.compute_gae(gamma=0.9, gae_lambda=1.0, turn_gamma=True)
    assert len(items) == 3
    # With V=0, lambda=1, rewards=[0, 0, 1]: turns=[1, 1, 2] -> returns=[0.9, 0.9, 1.0]
    assert np.allclose(adv, [0.9, 0.9, 1.0], atol=1e-5)

    batches = list(iter_minibatches(items, batch_size=2, device=torch.device("cpu")))
    assert len(batches) == 2
    assert batches[0].legal_ids.shape[0] == 2


def test_policy_plays_arena_game_multitribe() -> None:
    cfg = EnergyModelConfig(map_width=11, d_model=32, d_pair=16, n_attn_layers=1, n_heads=4, hidden=64)
    model = EnergyModel(cfg)
    pol = EnergyPolicy(model, deterministic=False, device="cpu", name="test_energy")
    res = play_game(
        [pol, "random"],
        tribes="random_regular",
        seed=7,
        map_width=11,
        max_turns=6,
        obs_format="compact",
    )
    assert res.commands > 0
    assert pol.illegal == 0
    assert len(res.tribes) == 2


def test_end_to_end_self_play_smoke(tmp_path) -> None:
    cfg = TrainConfig(
        tribes="random_regular",
        n_players=2,
        map_width=11,
        max_turns=5,
        n_games=4,
        threads=2,
        d_model=32,
        d_pair=16,
        n_attn_layers=1,
        n_heads=4,
        hidden=64,
        total_steps=64,
        rollout_steps=32,
        batch_size=16,
        n_epochs=2,
        snapshot_every=32,
        eval_every=0,
        eval_games=2,
        replay_out=False,
        device="auto",
        out_dir=str(tmp_path / "run"),
    )
    result = train(cfg)
    assert result["steps"] >= 64
    assert (tmp_path / "run" / "model.pt").exists()
    assert (tmp_path / "run" / "metrics.json").exists()
    assert "random" in result["eval"]
    assert resolve_device("auto").type in ("cuda", "mps", "cpu")


def test_amp_prefers_native_bf16_over_emulated(monkeypatch) -> None:
    from polytopia import train as train_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = {}

    def fake_bf16(including_emulation=True):
        seen["including_emulation"] = including_emulation
        return including_emulation  # True only if emulated

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake_bf16)
    dev, amp_on, dtype = train_mod._select_device_and_amp("cuda", True)
    assert dev.type == "cuda"
    assert amp_on is True
    assert seen["including_emulation"] is False
    assert dtype == torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    _, _, dtype_native = train_mod._select_device_and_amp("cuda", True)
    assert dtype_native == torch.bfloat16


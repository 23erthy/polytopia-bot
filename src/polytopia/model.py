"""Sparse Energy-Based Policy model for Polytopia (`PolyGym` compact observations).

Defines scalar energy E_theta(s, a) over legal actions only, yielding an exact
Boltzmann policy over the legal action set L(s):

    pi_theta(a | s) = exp(-E_theta(s, a) / tau) / sum_{a' in L(s)} exp(-E_theta(s, a') / tau)

Because PolyGym exposes ~50-150 legal action IDs per step out of 94,142 on an 11x11 map,
the partition function is exact and cheap to compute on both GPU and CPU.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from polygym.engine.codec import ActionCodec
from polygym.engine.observation import TECHS, TILE_PLANES

TILE_BLOCKS = ("move", "attack", "unit_action", "upgrade", "train", "build", "destroy")
GLOBAL_BLOCKS = ("research", "diplomacy", "city_reward", "peace_response", "end_turn")

# Safe embedding table cardinalities derived from PolyGym enums.json (max enum value + padding margin).
NUM_TERRAINS = 16
NUM_RESOURCES = 16
NUM_IMPROVEMENTS = 64
NUM_UNITS = 64
NUM_OWNERS = 20          # 0=unowned, 1=self, 2..16=opponents, 17=nature (+ margin)
NUM_TRIGGERS = 8
NUM_RELATIONS = 8
NUM_TILE_EFFECT_BITS = 6
NUM_UNIT_FLAG_BITS = 3
NUM_UNIT_EFFECT_BITS = 9
NUM_TECHS = len(TECHS)

PLANE_IDX = {name: i for i, name in enumerate(TILE_PLANES)}


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, then MPS, otherwise CPU."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


@dataclass
class EnergyModelConfig:
    map_width: int = 11
    d_model: int = 64
    d_pair: int = 32
    cnn_dilations: Tuple[int, ...] = (1, 2)
    n_attn_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.0
    backbone: str = "hybrid"          # "hybrid" (dilated CNN + spatial transformer) or "cnn"
    temperature: float = 1.0
    learn_temperature: bool = False
    min_temperature: float = 0.2
    max_temperature: float = 5.0
    hidden: int = 128

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cnn_dilations"] = list(self.cnn_dilations)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EnergyModelConfig":
        d = dict(data)
        if "cnn_dilations" in d:
            d["cnn_dilations"] = tuple(d["cnn_dilations"])
        return cls(**d)


class _ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.global_proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(x))
        h = self.conv1(h)
        h = h + self.global_proj(x.mean(dim=(2, 3)))[:, :, None, None]
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class _SpatialTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class CompactObsEncoder(nn.Module):
    """Encodes PolyGym `compact` observations into spatial tile embeddings and a global context vector."""

    def __init__(self, map_width: int, d_model: int):
        super().__init__()
        self.map_width = map_width
        self.d_model = d_model

        # Learned categorical embeddings for tile planes
        self.terrain_emb = nn.Embedding(NUM_TERRAINS, 8)
        self.resource_emb = nn.Embedding(NUM_RESOURCES, 8)
        self.improvement_emb = nn.Embedding(NUM_IMPROVEMENTS, 12)
        self.owner_emb = nn.Embedding(NUM_OWNERS, 8)
        self.unit_type_emb = nn.Embedding(NUM_UNITS, 16)
        self.unit_owner_emb = nn.Embedding(NUM_OWNERS, 8)
        self.passenger_emb = nn.Embedding(NUM_UNITS, 8)

        # Bitmask shifts cached as buffers
        self.register_buffer("tile_eff_shifts", torch.arange(NUM_TILE_EFFECT_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("unit_flag_shifts", torch.arange(NUM_UNIT_FLAG_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("unit_eff_shifts", torch.arange(NUM_UNIT_EFFECT_BITS, dtype=torch.long), persistent=False)

        # Continuous + flag tile channels:
        # explored(1) + capital(1) + road(1) + route(1) + improvement_level(1) + city_xp(1)
        # + city_production(1) + unit_health_norm(1) + tile_effects(6) + unit_flags(3) + unit_effects(9) = 26
        n_scalar_tile = 8 + NUM_TILE_EFFECT_BITS + NUM_UNIT_FLAG_BITS + NUM_UNIT_EFFECT_BITS
        n_emb_tile = 8 + 8 + 12 + 8 + 16 + 8 + 8  # 68
        self.tile_stem = nn.Conv2d(n_emb_tile + n_scalar_tile, d_model, kernel_size=1)
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, map_width, map_width) * 0.02)

        # Global encoder: self scalars(7) + trigger one-hot(8) + trigger xy/flag(3) + techs(50) = 68
        self.trigger_emb = nn.Embedding(NUM_TRIGGERS, 8)
        self.self_proj = nn.Sequential(
            nn.Linear(7 + 8 + 3 + NUM_TECHS, d_model),
            nn.GELU(),
        )

        # Variable-count opponent encoder (permutation-invariant pool over any number of opponents)
        self.rel_emb = nn.Embedding(NUM_RELATIONS, 4)
        self.opp_proj = nn.Sequential(
            nn.Linear(7 + 4, d_model // 2),
            nn.GELU(),
        )
        self.global_fuse = nn.Sequential(
            nn.Linear(d_model + 2 * (d_model // 2), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns tile_map (B, d_model, H, W) and global_ctx (B, d_model)."""
        tiles = obs["tiles"].long()
        b, _, h, w = tiles.shape

        def _emb(emb_layer: nn.Embedding, plane_name: str) -> torch.Tensor:
            idx = tiles[:, PLANE_IDX[plane_name]].clamp(0, emb_layer.num_embeddings - 1)
            return emb_layer(idx).permute(0, 3, 1, 2)

        def _bits(plane_name: str, shifts: torch.Tensor) -> torch.Tensor:
            vals = tiles[:, PLANE_IDX[plane_name]].unsqueeze(1)  # (B, 1, H, W)
            return ((vals >> shifts.view(1, -1, 1, 1)) & 1).float()

        scalars = torch.stack(
            [
                tiles[:, PLANE_IDX["explored"]].float(),
                tiles[:, PLANE_IDX["capital"]].float(),
                tiles[:, PLANE_IDX["road"]].float(),
                tiles[:, PLANE_IDX["route"]].float(),
                symlog(tiles[:, PLANE_IDX["improvement_level"]].float()),
                symlog(tiles[:, PLANE_IDX["city_xp"]].float()),
                symlog(tiles[:, PLANE_IDX["city_production"]].float()),
                tiles[:, PLANE_IDX["unit_health"]].float() / 10.0,
            ],
            dim=1,
        )

        tile_in = torch.cat(
            [
                _emb(self.terrain_emb, "terrain"),
                _emb(self.resource_emb, "resource"),
                _emb(self.improvement_emb, "improvement"),
                _emb(self.owner_emb, "owner"),
                _emb(self.unit_type_emb, "unit_type"),
                _emb(self.unit_owner_emb, "unit_owner"),
                _emb(self.passenger_emb, "unit_passenger"),
                scalars,
                _bits("tile_effects", self.tile_eff_shifts),
                _bits("unit_flags", self.unit_flag_shifts),
                _bits("unit_effects", self.unit_eff_shifts),
            ],
            dim=1,
        )

        # Global features
        me = obs["self"].float()
        # self: stars(0), score(1), cities(2), kills(3), casualties(4), turn(5), income(6),
        #       trigger_type(7), trigger_x(8), trigger_y(9)
        self_scalars = symlog(me[:, :7])
        trig_type = obs["self"][:, 7].long().clamp(0, NUM_TRIGGERS - 1)
        trig_e = self.trigger_emb(trig_type)
        has_trig = (me[:, 8] >= 0).float().unsqueeze(1)
        denom = max(float(self.map_width - 1), 1.0)
        trig_xy = torch.where(
            has_trig > 0.5,
            me[:, 8:10] / denom,
            torch.zeros_like(me[:, 8:10]),
        )
        techs = obs["techs"].float()
        self_feat = self.self_proj(torch.cat([self_scalars, trig_e, has_trig, trig_xy, techs], dim=1))

        # Opponents: (B, O, 8) -> present(0), alive(1), known(2), score(3), cities(4),
        #            relation(5), embassy_in_theirs(6), embassy_in_mine(7)
        opps = obs["opponents"]
        opp_f = opps.float()
        present = (opp_f[..., 0] > 0.5).unsqueeze(-1)
        opp_num = torch.stack(
            [
                opp_f[..., 0],
                opp_f[..., 1],
                opp_f[..., 2],
                symlog(opp_f[..., 3]),
                symlog(opp_f[..., 4]),
                opp_f[..., 6],
                opp_f[..., 7],
            ],
            dim=-1,
        )
        rel = opps[..., 5].long().clamp(0, NUM_RELATIONS - 1)
        opp_h = self.opp_proj(torch.cat([opp_num, self.rel_emb(rel)], dim=-1))
        opp_mask_f = present.float()
        opp_mean = (opp_h * opp_mask_f).sum(dim=1) / opp_mask_f.sum(dim=1).clamp(min=1.0)
        opp_max = opp_h.masked_fill(~present, -1e4).amax(dim=1)
        opp_max = torch.where(present.any(dim=1), opp_max, torch.zeros_like(opp_max))

        global_ctx = self.global_fuse(torch.cat([self_feat, opp_mean, opp_max], dim=1))

        tile_map = self.tile_stem(tile_in) + self.pos_emb[:, :, :h, :w] + global_ctx[:, :, None, None]
        return tile_map, global_ctx


class SparseCategoricalEnergy:
    """Exact categorical distribution over each row's legal action IDs using energy logits."""

    def __init__(self, energies: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor, temperature: torch.Tensor):
        self.energies = energies
        self.idx = idx
        self.valid = valid
        self.temperature = temperature
        raw_logits = -energies / temperature
        self.logits = raw_logits.masked_fill(~valid, -1e9)
        self.logp = F.log_softmax(self.logits, dim=1)

    def sample(self, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if deterministic:
            pos = self.logits.argmax(dim=1)
        else:
            # Gumbel-max sampling in float32 for numerical stability under AMP
            logits_f = self.logits.float()
            u = torch.rand_like(logits_f).clamp_(1e-10, 1.0)
            pos = (logits_f - torch.log(-torch.log(u))).argmax(dim=1)
        actions = self.idx.gather(1, pos[:, None])[:, 0]
        log_prob = self.logp.gather(1, pos[:, None])[:, 0]
        return actions, log_prob

    def log_prob_of(self, actions: torch.Tensor) -> torch.Tensor:
        """Exact log-prob of `actions` (B,) which must each be present in `idx`."""
        matches = (self.idx == actions[:, None]) & self.valid
        pos = matches.float().argmax(dim=1)
        return self.logp.gather(1, pos[:, None])[:, 0]

    def entropy(self) -> torch.Tensor:
        probs = self.logp.exp() * self.valid
        return -(probs * self.logp).sum(dim=1)


def _build_action_tables(map_width: int) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int], Dict[str, int]
]:
    """Precompute flat lookup tables mapping every ActionCodec id -> factored indices."""
    codec = ActionCodec(map_width)
    order = list(codec.blocks.keys())
    if order != list(TILE_BLOCKS) + list(GLOBAL_BLOCKS):
        raise ValueError(f"unexpected PolyGym action block order: {order}")

    n_tiles = codec.n_tiles
    reach = codec.reach
    span = codec.span
    tile_k = {b: codec.blocks[b][1] // n_tiles for b in TILE_BLOCKS}
    global_k = {b: codec.blocks[b][1] for b in GLOBAL_BLOCKS}
    k_tot = sum(tile_k.values())
    g_tot = sum(global_k.values())

    # Sentinel indices point to trailing zero rows appended to each head tensor.
    tile_idx = torch.full((codec.n,), n_tiles, dtype=torch.long)
    chan_idx = torch.full((codec.n,), k_tot, dtype=torch.long)
    glob_idx = torch.full((codec.n,), g_tot, dtype=torch.long)
    dst_tile_idx = torch.full((codec.n,), n_tiles, dtype=torch.long)
    pair_type = torch.zeros(codec.n, dtype=torch.long)    # 0=none, 1=move, 2=attack
    offset_idx = torch.zeros(codec.n, dtype=torch.long)

    ch0 = 0
    for name in TILE_BLOCKS:
        start, size = codec.blocks[name]
        k = tile_k[name]
        local = torch.arange(size)
        t = local // k
        kk = local % k
        tile_idx[start:start + size] = t
        chan_idx[start:start + size] = ch0 + kk
        if name in ("move", "attack"):
            x = t % map_width
            y = t // map_width
            tx = x + kk % span - reach
            ty = y + kk // span - reach
            on_board = (tx >= 0) & (tx < map_width) & (ty >= 0) & (ty < map_width)
            dst = torch.where(on_board, ty * map_width + tx, torch.full_like(tx, n_tiles))
            dst_tile_idx[start:start + size] = dst
            pair_type[start:start + size] = 1 if name == "move" else 2
            offset_idx[start:start + size] = kk
        ch0 += k

    g0 = 0
    for name in GLOBAL_BLOCKS:
        start, size = codec.blocks[name]
        glob_idx[start:start + size] = g0 + torch.arange(size)
        g0 += size

    return tile_idx, chan_idx, glob_idx, dst_tile_idx, pair_type, offset_idx, tile_k, global_k


class EnergyModel(nn.Module):
    """Sparse Energy-Based Policy + Value network for multi-tribe Polytopia self-play.

    Computes E_theta(s, a) only for legal action IDs `(B, L)`:
      - Tile actions (move, attack, unit_action, upgrade, train, build, destroy):
          source tile feature dot learned action-slot weight + bias
      - Move / Attack pairs:
          + bilinear source->target tile interaction + target value + relative offset bias
      - Global actions (research, diplomacy, city_reward, peace_response, end_turn):
          MLP head from pooled map + global context

    Lower energy means a more preferred action (`logit = -energy / temperature`).
    """

    def __init__(self, config: Optional[EnergyModelConfig] = None, **kwargs: Any):
        super().__init__()
        if config is None:
            config = EnergyModelConfig(**kwargs)
        elif kwargs:
            merged = {**config.to_dict(), **kwargs}
            config = EnergyModelConfig.from_dict(merged)
        self.config = config
        self.map_width = config.map_width
        self.d_model = config.d_model

        codec = ActionCodec(config.map_width)
        self.n_actions = codec.n
        self.n_offsets = codec.n_offsets

        tile_idx, chan_idx, glob_idx, dst_tile_idx, pair_type, offset_idx, tile_k, global_k = _build_action_tables(
            config.map_width
        )
        self.tile_k = tile_k
        self.global_k = global_k
        self.k_tot = sum(tile_k.values())
        self.g_tot = sum(global_k.values())

        self.register_buffer("_tile_idx", tile_idx, persistent=False)
        self.register_buffer("_chan_idx", chan_idx, persistent=False)
        self.register_buffer("_glob_idx", glob_idx, persistent=False)
        self.register_buffer("_dst_tile_idx", dst_tile_idx, persistent=False)
        self.register_buffer("_pair_type", pair_type, persistent=False)
        self.register_buffer("_offset_idx", offset_idx, persistent=False)

        self.encoder = CompactObsEncoder(config.map_width, config.d_model)
        self.cnn_blocks = nn.ModuleList(_ResBlock(config.d_model, d) for d in config.cnn_dilations)

        if config.backbone == "hybrid":
            self.global_token_proj = nn.Linear(config.d_model, config.d_model)
            self.attn_blocks = nn.ModuleList(
                _SpatialTransformerBlock(config.d_model, config.n_heads, config.dropout)
                for _ in range(config.n_attn_layers)
            )
            self.out_norm = nn.LayerNorm(config.d_model)
            pooled_dim = 4 * config.d_model  # global_token + mean + max + global_ctx
        elif config.backbone == "cnn":
            self.global_token_proj = None
            self.attn_blocks = nn.ModuleList()
            self.out_norm = nn.Identity()
            pooled_dim = 3 * config.d_model  # mean + max + global_ctx
        else:
            raise ValueError(f"unknown backbone {config.backbone!r}; expected 'hybrid' or 'cnn'")

        # Tile action weights (one vector per tile-action slot, zero row appended at runtime)
        self.tile_weight = nn.Parameter(torch.empty(self.k_tot, config.d_model))
        self.tile_bias = nn.Parameter(torch.zeros(self.k_tot))
        nn.init.normal_(self.tile_weight, std=0.02)

        # Bilinear source->target projections for move (1) and attack (2)
        d_pair = config.d_pair
        self.pair_scale = 1.0 / math.sqrt(d_pair)
        self.move_src = nn.Linear(config.d_model, d_pair, bias=False)
        self.move_dst = nn.Linear(config.d_model, d_pair, bias=False)
        self.move_dst_bias = nn.Linear(config.d_model, 1)
        self.move_off_bias = nn.Parameter(torch.zeros(self.n_offsets))

        self.atk_src = nn.Linear(config.d_model, d_pair, bias=False)
        self.atk_dst = nn.Linear(config.d_model, d_pair, bias=False)
        self.atk_dst_bias = nn.Linear(config.d_model, 1)
        self.atk_off_bias = nn.Parameter(torch.zeros(self.n_offsets))

        for layer in (self.move_src, self.move_dst, self.move_dst_bias, self.atk_src, self.atk_dst, self.atk_dst_bias):
            nn.init.normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

        # Global action energy head & value head
        self.global_head = nn.Sequential(
            nn.Linear(pooled_dim, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, self.g_tot),
        )
        nn.init.normal_(self.global_head[-1].weight, std=0.01)
        nn.init.zeros_(self.global_head[-1].bias)

        self.value_head = nn.Sequential(
            nn.Linear(pooled_dim, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, 1),
        )

        init_log_t = math.log(max(config.temperature, 1e-3))
        if config.learn_temperature:
            self.log_temperature = nn.Parameter(torch.tensor(init_log_t, dtype=torch.float32))
        else:
            self.register_buffer("log_temperature", torch.tensor(init_log_t, dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(self.config.min_temperature, self.config.max_temperature)

    def forward_trunk(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute spatial tile features (B, N+1, D), global action scores (B, G+1), and value (B,)."""
        x, global_ctx = self.encoder(obs)
        for blk in self.cnn_blocks:
            x = blk(x)

        b, d, _, _ = x.shape
        if self.config.backbone == "hybrid":
            tokens = x.flatten(2).transpose(1, 2)  # (B, N, D)
            g_tok = self.global_token_proj(global_ctx).unsqueeze(1)
            seq = torch.cat([g_tok, tokens], dim=1)
            for blk in self.attn_blocks:
                seq = blk(seq)
            seq = self.out_norm(seq)
            g_out = seq[:, 0]
            tiles = seq[:, 1:]
            pooled = torch.cat([g_out, tiles.mean(dim=1), tiles.amax(dim=1), global_ctx], dim=1)
        else:
            tiles = F.gelu(x).flatten(2).transpose(1, 2)
            pooled = torch.cat([tiles.mean(dim=1), tiles.amax(dim=1), global_ctx], dim=1)

        # Trailing zero row for sentinel/global lookups
        tiles_pad = torch.cat([tiles, tiles.new_zeros(b, 1, d)], dim=1)
        g_scores = self.global_head(pooled)
        g_pad = torch.cat([g_scores, g_scores.new_zeros(b, 1)], dim=1)
        value = self.value_head(pooled).squeeze(-1)
        return tiles_pad, g_pad, value

    def energy_at(self, tiles_pad: torch.Tensor, g_pad: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        """Compute scalar energy E(s, a) for requested `action_ids` (B, L) or (B,).

        Lower energy corresponds to higher probability under the Boltzmann policy.
        """
        squeeze = action_ids.dim() == 1
        if squeeze:
            action_ids = action_ids.unsqueeze(1)
        ids = action_ids.clamp(min=0)

        t_idx = self._tile_idx[ids]          # (B, L)
        c_idx = self._chan_idx[ids]          # (B, L)
        g_idx = self._glob_idx[ids]          # (B, L)
        dst_idx = self._dst_tile_idx[ids]    # (B, L)
        p_type = self._pair_type[ids]        # (B, L) 0=none, 1=move, 2=attack
        off_idx = self._offset_idx[ids]      # (B, L)

        d = tiles_pad.shape[-1]
        h_src = tiles_pad.gather(1, t_idx.unsqueeze(-1).expand(-1, -1, d))
        h_dst = tiles_pad.gather(1, dst_idx.unsqueeze(-1).expand(-1, -1, d))

        w_pad = torch.cat([self.tile_weight, self.tile_weight.new_zeros(1, d)], dim=0)
        b_pad = torch.cat([self.tile_bias, self.tile_bias.new_zeros(1)], dim=0)
        score = (h_src * w_pad[c_idx]).sum(dim=-1) + b_pad[c_idx]
        score = score + g_pad.gather(1, g_idx)

        # Pairwise move / attack bilinear interaction (only computed on relevant positions via mask)
        move_mask = p_type == 1
        if move_mask.any():
            m_src = self.move_src(h_src)
            m_dst = self.move_dst(h_dst)
            m_score = (m_src * m_dst).sum(dim=-1) * self.pair_scale
            m_score = m_score + self.move_dst_bias(h_dst).squeeze(-1) + self.move_off_bias[off_idx]
            score = torch.where(move_mask, score + m_score, score)

        atk_mask = p_type == 2
        if atk_mask.any():
            a_src = self.atk_src(h_src)
            a_dst = self.atk_dst(h_dst)
            a_score = (a_src * a_dst).sum(dim=-1) * self.pair_scale
            a_score = a_score + self.atk_dst_bias(h_dst).squeeze(-1) + self.atk_off_bias[off_idx]
            score = torch.where(atk_mask, score + a_score, score)

        energy = -score
        return energy.squeeze(1) if squeeze else energy

    def distribution(
        self,
        obs: Dict[str, torch.Tensor],
        legal_ids: torch.Tensor,
        legal_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[SparseCategoricalEnergy, torch.Tensor]:
        """Return exact sparse Boltzmann distribution over `legal_ids` and state values (B,)."""
        if legal_valid is None:
            legal_valid = legal_ids >= 0
        tiles_pad, g_pad, value = self.forward_trunk(obs)
        energies = self.energy_at(tiles_pad, g_pad, legal_ids)
        return SparseCategoricalEnergy(energies, legal_ids.clamp(min=0), legal_valid, self.temperature), value

    @torch.no_grad()
    def act(
        self,
        obs: Dict[str, torch.Tensor],
        legal_ids: torch.Tensor,
        legal_valid: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions from the legal Boltzmann distribution.

        Returns (actions, log_probs, values), each of shape (B,).
        """
        dist, values = self.distribution(obs, legal_ids, legal_valid)
        actions, log_probs = dist.sample(deterministic=deterministic)
        return actions, log_probs, values

    def evaluate_actions(
        self,
        obs: Dict[str, torch.Tensor],
        actions: torch.Tensor,
        legal_ids: torch.Tensor,
        legal_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate chosen `actions` under current energy policy.

        Returns (values, log_probs, entropy, mean_energy) each of shape (B,) except mean_energy (scalar).
        """
        if legal_valid is None:
            legal_valid = legal_ids >= 0
        tiles_pad, g_pad, value = self.forward_trunk(obs)
        energies = self.energy_at(tiles_pad, g_pad, legal_ids)
        dist = SparseCategoricalEnergy(energies, legal_ids.clamp(min=0), legal_valid, self.temperature)
        chosen_energy = self.energy_at(tiles_pad, g_pad, actions.long())
        log_prob = (-chosen_energy / self.temperature) - torch.logsumexp(dist.logits, dim=1)
        entropy = dist.entropy()
        return value, log_prob, entropy, chosen_energy.mean()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.to_dict(),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "auto",
    ) -> Tuple["EnergyModel", Dict[str, Any]]:
        dev = resolve_device(device)
        payload = torch.load(path, map_location=dev, weights_only=False)
        config = EnergyModelConfig.from_dict(payload["config"])
        model = cls(config).to(dev)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("extra", {})

# polytopia-bot

Sparse Energy-Based Policy bot for **The Battle of Polytopia** trained with GPU-ready, multi-tribe self-play on [PolyGym](https://github.com/ChinmoyGitPy/PolyGym).

## Architecture

[`EnergyModel`](src/polytopia/model.py) assigns a scalar energy $E_\theta(s, a)$ **only to legal actions** $\mathcal{L}(s)$ returned by PolyGym (typically 50–150 actions out of 94,142 on an 11×11 map), producing an exact Boltzmann policy without allocating a dense 94k-wide output head:

$$\pi_\theta(a \mid s) = \frac{\exp(-E_\theta(s, a) / \tau)}{\sum_{a' \in \mathcal{L}(s)} \exp(-E_\theta(s, a') / \tau)}$$

- **Compact input encoder (`CompactObsEncoder`):** learned embeddings for terrain, resources, improvements, owners, units, passengers, relations, and triggers; bitmask unpacking for tile/unit flags and effects; `symlog` scaling for unbounded scalars; permutation-invariant opponent pooling (works for 2–16 players).
- **Spatial backbone:** dilated residual CNN blocks followed by a spatial Transformer (`backbone="hybrid"`, default) or pure dilated CNN (`backbone="cnn"`).
- **Factored energy head:** per-tile dot-product scoring for tile actions, bilinear source→target + offset bias scoring for `move`/`attack`, and pooled global scoring for `research`, `diplomacy`, `city_reward`, `peace_response`, and `end_turn`.

## Training

Self-play training runs vectorized C++ games via `polygym.engine.vec.VecEngine` with:
- **Multi-tribe games:** `--tribes random_regular` (default), `random`, or a comma-separated list.
- **Snapshot league self-play:** mixes latest-vs-latest games with frozen historical snapshots.
- **Turn-boundary GAE:** discounts by `gamma` only when the turn counter advances (not between commands inside the same turn).
- **GPU & AMP:** `--device auto` automatically selects CUDA (with bfloat16/float16 autocast), MPS, or CPU.

```bash
uv run python -m polytopia.main \
  --tribes random_regular \
  --n-players 2 \
  --width 11 \
  --max-turns 30 \
  --n-games 64 \
  --steps 200000 \
  --device auto
```

Checkpoints (`model.pt`, `snapshot_*.pt`), `metrics.json`, `config.json`, and an evaluation replay (`eval_game.html`) are saved under `--out` (default: `runs/energy_self_play`).

## Evaluation & Tests

```bash
uv run pytest
```

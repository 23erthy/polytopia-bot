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

## Train on Google Colab or Kaggle

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/23erthy/polytopia-bot/blob/main/notebooks/train_colab_kaggle.ipynb)

Use [`notebooks/train_colab_kaggle.ipynb`](notebooks/train_colab_kaggle.ipynb) on either **Google Colab** or **Kaggle** — it auto-detects the runtime, compiles `PolyGym`'s C++ engine with `POLYGYM_REQUIRE_CPP=1` (preserving preinstalled CUDA PyTorch), streams training logs, plots `metrics.json`, and saves checkpoints to Google Drive (Colab) or `/kaggle/working/runs/` (Kaggle).

- **Google Colab:** Select `Runtime → Change runtime type → GPU` (T4 free, or L4/A100 Pro). Keep `MOUNT_DRIVE = True` so checkpoints persist across disconnects.
- **Kaggle:** Select `Settings → Accelerator → GPU T4 x2` (or `P100`) and enable `Internet`. Download outputs or save a version to resume later via `RESUME_FROM = "/kaggle/input/<dataset>/model.pt"`.

## Evaluation & Tests

```bash
uv run pytest
```

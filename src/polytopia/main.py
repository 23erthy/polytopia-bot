import argparse
import os

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from polygym.arena import format_table, tournament
from polygym.envs import OpponentPool, PolytopiaEnv, SB3Policy


class SnapshotCallback(BaseCallback):
    """Every `every` steps: save the model and add it to the opponent pool."""

    def __init__(self, pool, every, folder):
        super().__init__()
        self.pool, self.every, self.folder = pool, every, folder
        self.last = 0
        self.paths = []

    def _on_step(self):
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            path = os.path.join(self.folder, f"snapshot_{self.num_timesteps}.zip")
            self.model.save(path)
            self.pool.add(SB3Policy.load(path, deterministic=False))
            self.paths.append(path)
            if self.verbose:
                print(f"snapshot {path}; pool size {len(self.pool.policies)}")
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tribes", nargs=2, default=["imperius", "bardur"])
    ap.add_argument("--width", type=int, default=11)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--snapshot-every", type=int, default=50_000)
    ap.add_argument("--latest-weight", type=float, default=0.5)
    ap.add_argument("--seed-opponents", nargs="+", default=["random"])
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--eval-games", type=int, default=10)
    ap.add_argument("--out", default=os.path.join("runs", "self_play"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pool = OpponentPool(args.seed_opponents, seed=args.seed, latest_weight=args.latest_weight)

    def make(rank):
        def _init():
            env = PolytopiaEnv(tribes=tuple(args.tribes), map_width=args.width, max_turns=args.max_turns,
                               opponents=pool.spawn(seed=args.seed + rank))    # own draw, shared members
            env.reset(seed=args.seed + rank)
            return Monitor(env)
        return _init

    venv = DummyVecEnv([make(i) for i in range(args.n_envs)])
    model = MaskablePPO("MultiInputPolicy", venv, n_steps=512, batch_size=256, n_epochs=4, gamma=0.995,
                        ent_coef=0.01, seed=args.seed, device="cpu", verbose=1, policy_kwargs=dict(net_arch=[256, 256]))
    snaps = SnapshotCallback(pool, args.snapshot_every, args.out)
    model.learn(total_timesteps=args.timesteps, callback=snaps)
    final = os.path.join(args.out, "model.zip")
    model.save(final)
    print(f"saved {final}")

    players = {"final": "sb3:" + final}
    if snaps.paths:
        players["first_snapshot"] = "sb3:" + snaps.paths[0]
    players.update({"bot:easy": "bot:easy", "bot:normal": "bot:normal", "random": "random"})
    res = tournament(players, n_games=args.eval_games, tribes=tuple(args.tribes), map_width=args.width,
                     max_turns=args.max_turns, seed=50_000)
    print("\nshare of games won or led at the cut-off (row vs column):")
    print(format_table(res["table"]))


if __name__ == "__main__":
    main()
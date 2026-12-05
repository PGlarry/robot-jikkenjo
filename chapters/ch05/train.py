"""リスト5-3　PPO で歩き方を学ばせる。

    uv run python chapters/ch05/train.py --reward swing --steps 5000000

50 万ステップごとに途中経過を表示し、方策を output/ch05/<報酬>/ に保存する。
"""

import argparse
import csv
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from walk_policy import walk_policy

from jikkenjo.plot import output_dir
from jikkenjo.policy import Policy
from jikkenjo.walk_env import REWARDS, WalkEnv, export_policy


class Report(BaseCallback):
    """途中経過を表示して、CSV に書き、その時点の方策を保存する。"""

    def __init__(self, folder, every=500_000):
        super().__init__()
        self.folder, self.every, self.next = folder, every, every
        self.start = time.time()
        self.rows = []

    def _on_step(self):
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        weights = export_policy(self.model)
        name = f"policy_{self.num_timesteps // 10_000:04d}.npz"  # 50 万なら 0050
        np.savez(self.folder / name, **weights)
        # 0.5 m/s の指令で 6 秒歩かせて、実際の速さを調べる
        r = walk_policy(Policy(weights), vx=0.5, seconds=6)
        episodes = self.model.ep_info_buffer  # 最近終わったエピソードの記録
        row = {"steps": self.num_timesteps,
               "minutes": round((time.time() - self.start) / 60, 1),
               "reward": round(np.mean([e["r"] for e in episodes]), 2),
               "seconds": round(np.mean([e["l"] for e in episodes]) * 0.02, 1),
               "speed": "転倒" if r["fell"] else round(r["speed"], 2)}
        self.rows.append(row)
        print(f"{row['steps']:>9,} ステップ {row['minutes']:5.1f} 分  "
              f"報酬 {row['reward']:6.2f}  続いた時間 {row['seconds']:4.1f} 秒  "
              f"0.5 m/s の指令で {row['speed']}", flush=True)
        with open(self.folder / "log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(self.rows)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=REWARDS, default="swing")
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--envs", type=int, default=12)  # 同時に動かす環境の数
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)  # 計算は環境の側に CPU を回す
    folder = output_dir("ch05") / args.reward
    folder.mkdir(exist_ok=True)

    # 環境を別々のプロセスで動かして、CPU のコアを並行に使う
    envs = SubprocVecEnv([lambda i=i: WalkEnv(args.reward, seed=args.seed + i)
                          for i in range(args.envs)])
    model = PPO("MlpPolicy", VecMonitor(envs), seed=args.seed,
                n_steps=1024,  # 1 回の更新の前に、各環境で集める行動の数
                batch_size=4096, n_epochs=5, learning_rate=3e-4,
                gamma=0.99,  # 先の報酬をどれだけ重んじるか
                ent_coef=0.005,  # いろいろな行動を試すように促す強さ
                policy_kwargs={"net_arch": [256, 128], "log_std_init": -1.0})
    model.learn(args.steps, callback=Report(folder))
    model.save(folder / "model")  # 学習を続けるときに使う（PyTorch の形式）
    np.savez(folder / "policy.npz", **export_policy(model))  # 実験場で使う
    print("保存しました:", folder / "policy.npz")
    envs.close()


# Windows では、環境のプロセスがこのファイルを最初から読み直す。この if がないと、
# 読み直したプロセスがまた学習を始めようとして、エラーで止まる
if __name__ == "__main__":
    main()

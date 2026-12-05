"""リスト5-5　NumPy で書いた方策が、学習した PPO と同じ行動を出すか確かめる。"""

import numpy as np
from stable_baselines3 import PPO

from jikkenjo.paths import OUTPUT
from jikkenjo.policy import Policy
from jikkenjo.walk_env import WalkEnv

folder = OUTPUT / "ch05" / "swing"
model = PPO.load(folder / "model")  # 学習を終えた PPO（PyTorch）
policy = Policy(folder / "policy.npz")  # 取り出した重み（NumPy）

env = WalkEnv(reward="swing", cmd=(0.3, 0.0), push=False, seed=0)
obs, _ = env.reset(seed=0)
worst = 0.0
for step in range(500):  # 10 秒歩かせながら、毎回の行動を比べる
    a_ppo, _ = model.predict(obs, deterministic=True)
    a_np = policy(obs)
    worst = max(worst, float(np.abs(a_ppo - a_np).max()))
    obs, *_ = env.step(a_np)
print(f"行動の差の最大: {worst:.1e}")
print(f"歩いた距離: {env.d.qpos[0]:.2f} m")

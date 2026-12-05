"""リスト5-1　Go2 の環境を作り、行動 0（立った姿勢のまま）で 3 秒動かしてみる。"""

import numpy as np
from stable_baselines3.common.env_checker import check_env

from jikkenjo.walk_env import WalkEnv

# 0.5 m/s で前へ進めという指令に固定し、学習中のように押すことはしない
env = WalkEnv(reward="swing", cmd=(0.5, 0.0), push=False, seed=0)
check_env(env)  # Gymnasium の決まりどおりに作れているかを調べる
print("観測の形:", env.observation_space.shape, " 行動の形:", env.action_space.shape)

obs, info = env.reset(seed=0)
total = {}
for step in range(150):  # 150 回 × 0.02 秒 = 3 秒
    action = np.zeros(12)  # 行動 0 = 立った姿勢から動かさない
    obs, reward, terminated, truncated, terms = env.step(action)
    for name, value in terms.items():
        total[name] = total.get(name, 0.0) + value * 0.02
print(f"3 秒後の胴体の高さ: {env.d.qpos[2] * 100:.1f} cm、転倒: {terminated}")
print("報酬の内訳（3 秒分の合計）:")
for name, value in total.items():
    print(f"  {name:7s} {value:+.3f}")
print(f"  合計    {sum(total.values()):+.3f}")

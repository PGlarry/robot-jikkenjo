"""リスト5-2　立っているだけのときと、第4章のトロットで歩いたときの報酬を比べる。"""

import mujoco
import numpy as np

from jikkenjo.policy import ACTION_SCALE, STAND
from jikkenjo.quad import Trot, load_go2, pd_torque, stand_up, support_torque
from jikkenjo.walk_env import REWARDS, reward_terms

CMD = np.array([0.3, 0.0])  # 0.3 m/s で前へ進めという指令


def average_reward(walk, kind, seconds=4.0):
    """第4章の制御で動かして、報酬の各項の平均（1 秒あたり）を返す。"""
    m, d = load_go2()
    stand_up(m, d)
    d.time = 0.0  # 時計を 0 にして、トロットと報酬の手本のリズムをそろえる
    gait, last, sums, n = Trot(), np.zeros(12), {}, 0
    for step in range(round(seconds / m.opt.timestep)):
        if walk:
            q, stance = gait.joints(d.time, *CMD)
        else:
            q, stance = STAND, [True] * 4
        d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, stance)
        mujoco.mj_step(m, d)
        if step % 10 == 9:  # 方策と同じく 0.02 秒ごとに採点する
            action = (q - STAND) / ACTION_SCALE  # 方策の行動に直した値
            for name, value in reward_terms(m, d, CMD, action, last, kind).items():
                sums[name] = sums.get(name, 0.0) + value
            last, n = action, n + 1
    return {name: value / n for name, value in sums.items()}


print("報酬      立っているだけ      トロット")
print("          合計  (rhythm)    合計  (rhythm)")
for kind in REWARDS:
    row = f"{kind:8s}"
    for walk in (False, True):
        r = average_reward(walk, kind)
        rhythm = f"({r['rhythm']:+.2f})" if "rhythm" in r else "   —   "
        row += f"  {sum(r.values()):+.2f}  {rhythm}"
    print(row)

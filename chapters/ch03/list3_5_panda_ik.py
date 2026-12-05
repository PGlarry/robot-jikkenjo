"""リスト3-5　逆運動学で求めた関節角度を位置サーボに渡し、指先を目標へ動かす。"""

import mujoco
import numpy as np

from jikkenjo.arm import down_rotation, gravity_offset, solve_ik, tcp_pose
from jikkenjo.scene import load_model

m = load_model("pick.xml", "franka_emika_panda")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)

goal = np.array([0.5, -0.2, 0.15])  # 指先を動かしたい位置 [m]
work = mujoco.MjData(m)  # 逆運動学の計算用（ロボットを動かすデータとは別にする）
q, error = solve_ik(m, work, d.qpos[:7], goal, down_rotation(0.0))
print("求めた関節角度 [度]:", np.degrees(q).round(1))
print(f"逆運動学で残ったずれ: {error * 1000:.3f} mm")


def move(gravity):
    """関節角度 q を 7 つの位置サーボに渡して 2 秒動かし、目標とのずれ [mm] を返す。"""
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for _ in range(1000):
        d.ctrl[:7] = q + gravity_offset(m, d) if gravity else q
        mujoco.mj_step(m, d)
    p, _ = tcp_pose(m, d)
    return np.linalg.norm(goal - p) * 1000


print(f"角度をそのまま渡す:   2 秒後のずれ {move(False):.1f} mm")
print(f"重力の分を足して渡す: 2 秒後のずれ {move(True):.1f} mm")

"""リスト4-1　PD 制御だけで立たせる場合と、体重を支えるトルク Jᵀ F を足す場合を比べる。"""

import mujoco
import numpy as np

from jikkenjo.quad import load_go2, pd_torque, stand_pose, support_torque

q_target = stand_pose()  # 4 本の足先を、付け根の真下 27 cm に置く関節角度
print("目標の関節角度（1 本の脚）[度]:", np.degrees(q_target[:3]).round(1))


def stand(kp, support):
    """3 秒立たせて、胴体の高さ [cm] と関節のずれの最大 [度] を返す。"""
    m, d = load_go2()
    for _ in range(1500):  # 0.002 秒 × 1500 回 = 3 秒
        tau = pd_torque(d, q_target, kp=kp)
        if support:
            tau += support_torque(m, d, [True] * 4)  # 4 本の脚で体重を等分して支える
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
    error = np.abs(d.qpos[7:19] - q_target).max()
    return d.qpos[2] * 100, np.degrees(error)


for kp, support in [(100, False), (200, False), (200, True)]:
    height, error = stand(kp, support)
    label = f"PD（kp = {kp}）" + (" + Jᵀ F" if support else "")
    print(f"{label}: 胴体の高さ {height:.1f} cm、関節のずれ 最大 {error:.2f} 度")

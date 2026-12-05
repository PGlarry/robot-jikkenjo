"""第5章で共通に使う道具：学習した方策で歩かせながら、様子を記録する。"""

import mujoco
import numpy as np

from jikkenjo.policy import DECIMATION, joint_torque, observe
from jikkenjo.quad import fallen, heading, load_go2, tilt, touching


def walk_policy(policy, vx=0.3, wz=0.0, seconds=8.0, push=None):
    """方策で 1 秒立たせてから seconds 秒歩かせ、結果を辞書で返す。

    第4章の walk() と同じ項目を返すので、手書きの歩き方と比べられる。
    push: (時刻 [s], 速さ [m/s]) を渡すと、歩き始めてからその時刻に左へ押す
    """
    m, d = load_go2()
    action = np.zeros(12)
    for _ in range(50):  # 最初の 1 秒は「止まれ」の指令で立たせる
        action = policy(observe(d, (0.0, 0.0), action))
        for _ in range(DECIMATION):
            d.ctrl[:] = joint_torque(d, action)
            mujoco.mj_step(m, d)
    start, x0 = d.time, d.qpos[:2].copy()
    turned, last = 0.0, heading(d)
    max_tilt, touches, times = 0.0, [], []
    while d.time - start < seconds - 1e-9:
        action = policy(observe(d, (vx, wz), action))
        for _ in range(DECIMATION):
            t = d.time - start
            if push and abs(t - push[0]) < m.opt.timestep / 2:
                d.qvel[1] += push[1]  # 胴体に横向きの速度を一瞬で加える
            d.ctrl[:] = joint_torque(d, action)
            mujoco.mj_step(m, d)
        now = heading(d)
        turned += (now - last + 180) % 360 - 180  # ±180 度で値が飛ばないように
        last = now
        max_tilt = max(max_tilt, tilt(d))
        touches.append(touching(m, d))
        times.append(d.time)
        if fallen(d):
            return {"fell": True, "time": d.time - start, "max_tilt": max_tilt}
    dx, dy = d.qpos[:2] - x0
    return {"fell": False, "speed": dx / seconds, "side": dy, "turned": turned,
            "max_tilt": max_tilt, "touches": np.array(touches), "times": times}

"""第4章で共通に使う道具：トロットで歩かせながら、様子を記録する。"""

import math

import mujoco
import numpy as np

from jikkenjo.quad import (KD, LEGS, Trot, fallen, heading, load_go2, pd_torque,
                           stand_up, support_torque, tilt, touching)


def walk(gait=None, vx=0.3, wz=0.0, seconds=8.0, support=True, kd=KD, push=None):
    """立たせてから seconds 秒歩かせ、結果を辞書で返す。

    support: 体重を支えるトルク Jᵀ F を足すか
    push:    (時刻 [s], 速さ [m/s]) を渡すと、その時刻に胴体を左へ押す
    """
    gait = gait or Trot()
    m, d = load_go2()
    stand_up(m, d)
    start, x0 = d.time, d.qpos[:2].copy()
    # 向きの変化を足し合わせる（±180 度のところで値が飛ばないように）
    turned, last = 0.0, heading(d)
    max_tilt, heights, slips = 0.0, [], []
    while d.time - start < seconds:
        t = d.time - start
        if push and abs(t - push[0]) < m.opt.timestep / 2:
            d.qvel[1] += push[1]  # 胴体に横向きの速度を一瞬で加える
        q, stance = gait.joints(t, vx, wz)
        tau = pd_torque(d, q, kd=kd)
        if support:
            tau += support_torque(m, d, stance)
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)

        now = heading(d)
        turned += (now - last + 180) % 360 - 180
        last = now
        max_tilt = max(max_tilt, tilt(d))
        heights.append(d.qpos[2])
        # 床に触れている足先が、床の上をすべる速さ
        for i in np.flatnonzero(touching(m, d)):
            v = np.zeros(6)
            foot = m.geom(LEGS[i]).id
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, foot, v, 0)
            slips.append(math.hypot(v[3], v[4]))
        if fallen(d):
            return {"fell": True, "time": t, "max_tilt": max_tilt}
    dx, dy = d.qpos[:2] - x0
    return {"fell": False, "speed": dx / seconds, "side": dy, "turned": turned,
            "max_tilt": max_tilt, "height": float(np.mean(heights)),
            "slip": float(np.mean(slips))}

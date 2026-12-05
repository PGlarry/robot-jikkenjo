"""リスト4-2　左前の脚（FL）を上げる。重心が支持三角形の内側にあるかで変わる。"""

import mujoco
import numpy as np

from jikkenjo.quad import (HEIGHT, HIP_OFFSET, SIDE, leg_ik, load_go2, pd_torque,
                           support_torque, tilt, touching)


def margin(d):
    """真上から見た重心が、支持三角形の辺 FR–RL からどれだけ内側にあるか [cm]。"""
    a, b = d.geom("FR").xpos[:2], d.geom("RL").xpos[:2]
    rr = d.geom("RR").xpos[:2]
    com = d.subtree_com[1][:2]  # ロボット全体の重心

    def side(p):  # 点 p が辺 a→b の左にあれば正、右にあれば負（外積で判定）
        e = b - a
        return (e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])) / np.linalg.norm(e)

    return side(com) * np.sign(side(rr)) * 100  # RR のある側を「内側」とする


def lift_test(shift):
    """足先の目標を胴体に対して shift [m] ずらしてから、FL を 8 cm 上げる。

    足先は床に止まったままなので、足先を前と左へずらすと、
    実際には胴体が右後ろ（RR の側）へ動く。
    """
    m, d = load_go2()
    # 付け根から見た足先の位置
    home = np.array([[0, s * HIP_OFFSET, -HEIGHT] for s in SIDE])
    stance = [True] * 4
    for k in range(2000):  # 4 秒
        t = k * m.opt.timestep
        feet = home.copy()
        # 0.5〜1.5 秒で、少しずつ足先をずらす
        feet[:, :2] += min(max(t - 0.5, 0) / 1.0, 1) * np.array(shift)
        if t >= 2.0:  # 2 秒から FL を 0.3 秒かけて上げ、残りの 3 本で支える
            if stance[0]:
                before = margin(d)  # 上げる直前の重心の位置
            stance = [False, True, True, True]
            feet[0, 2] += min((t - 2.0) / 0.3, 1) * 0.08
        q = np.concatenate([leg_ik(feet[i], s) for i, s in enumerate(SIDE)])
        d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, stance)
        mujoco.mj_step(m, d)
    landed = "床についた" if touching(m, d)[0] else "浮いたまま"
    print(f"ずらす量 {shift}: 重心は辺から {before:+.1f} cm、"
          f"4 秒後の傾き {tilt(d):.1f} 度、FL の足先は{landed}")


lift_test((0.0, 0.0))  # 何もせずに上げる
lift_test((0.05, 0.05))  # 足先を前と左へ 5 cm ずつずらしてから上げる

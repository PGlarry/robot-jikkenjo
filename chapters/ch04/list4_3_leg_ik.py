"""リスト4-3　脚の逆運動学を確かめ、胴体の高さを変えて屈伸させる。"""

import mujoco
import numpy as np

from jikkenjo.quad import (leg_fk, leg_ik, load_go2, pd_torque, stand_pose,
                           support_torque)

# (1) 足先の位置 → 逆運動学 → 順運動学 で、もとの位置に戻るか
for p in [(0.0, 0.0955, -0.27), (0.08, 0.12, -0.22), (-0.10, 0.06, -0.30)]:
    q = leg_ik(p, side=1)  # 左の脚
    error = np.linalg.norm(leg_fk(q, side=1) - p)
    print(f"足先 {p} → 関節 {np.degrees(q).round(1)} 度 → ずれ {error:.1e} m")

# (2) 付け根から足先までの高さを変えると、胴体が上下する
m, d = load_go2()
now = 0.27  # いまの高さ [m]
for goal in [0.20, 0.32, 0.27]:
    for k in range(1000):  # 2 秒：最初の 1 秒で高さを変え、残りの 1 秒は止める
        s = min(k / 500, 1.0)
        height = now + (goal - now) * (3 * s**2 - 2 * s**3)  # 第3章の滑らかな補間
        q = stand_pose(height)
        d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, [True] * 4)
        mujoco.mj_step(m, d)
    now = goal
    print(f"足先を付け根の {goal * 100:.0f} cm 下に置く → "
          f"胴体の高さ {d.qpos[2] * 100:.1f} cm")

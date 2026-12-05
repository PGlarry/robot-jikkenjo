"""リスト3-1　順運動学：関節角度から手先の位置を計算し、MuJoCo の計算と比べる。"""

import math

import mujoco

from planar import fk, load

m, d = load()
for deg1, deg2 in [(0, 0), (90, 0), (30, 60), (45, -90)]:
    q = [math.radians(deg1), math.radians(deg2)]
    d.qpos[:2] = q
    mujoco.mj_kinematics(m, d)  # 関節角度から、各部品の位置と向きを計算する
    hand = d.site("hand").xpos  # MuJoCo が計算した手先の位置
    x, y = fk(q)  # 自分の式で計算した手先の位置
    print(f"θ1 = {deg1:3d} 度、θ2 = {deg2:3d} 度:  式 ({x:+.3f}, {y:+.3f})  "
          f"MuJoCo ({hand[0]:+.3f}, {hand[1]:+.3f})")

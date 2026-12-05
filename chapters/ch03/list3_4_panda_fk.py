"""リスト3-4　Panda の指先の位置と向きを、関節角度から求める（順運動学）。"""

import math

import mujoco

from jikkenjo.arm import tcp_pose
from jikkenjo.scene import load_model

m = load_model("pick.xml", "franka_emika_panda")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)  # 初期姿勢 home にする
mujoco.mj_kinematics(m, d)

p, R = tcp_pose(m, d)
print(f"指先の位置: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m")
print("手の向き R（各列が hand の x 軸、y 軸、z 軸の向き）")
print(R.round(3))

d.qpos[0] += math.radians(30)  # 関節 1（根元）だけを 30 度回す
mujoco.mj_kinematics(m, d)
p2, _ = tcp_pose(m, d)
print(f"関節 1 を 30 度回したときの指先: ({p2[0]:.3f}, {p2[1]:.3f}, {p2[2]:.3f}) m")
for name, q in (("回す前", p), ("回した後", p2)):
    r = math.hypot(q[0], q[1])  # 根元からの水平距離
    angle = math.degrees(math.atan2(q[1], q[0]))  # 上から見た向き
    print(f"  {name}: 距離 {r:.3f} m、向き {angle:+.1f} 度、高さ {q[2]:.3f} m")

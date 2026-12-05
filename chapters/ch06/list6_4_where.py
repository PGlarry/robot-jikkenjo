"""リスト6-4　写真から見つけたブロックの位置と向きを、本当の値と比べる。"""

import math

import mujoco

from jikkenjo.scene import load_model
from jikkenjo.sort import BLOCKS, look_pose
from jikkenjo.vision import Camera

m = load_model("sort.xml", "franka_emika_panda")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
d.qpos[:7] = look_pose(m)
mujoco.mj_forward(m, d)
camera = Camera(m)

for b in camera.find_blocks(d, camera.take(d)):
    # 同じ色のブロックのうち、いちばん近いものを「本当の答え」とする
    name = min((n for n in BLOCKS if n.startswith(b.color)),
               key=lambda n: math.dist(d.body(n).xpos[:2], (b.x, b.y)))
    true_x, true_y, _ = d.body(name).xpos
    error = math.dist((true_x, true_y), (b.x, b.y)) * 1000  # 位置のずれ [mm]
    R = d.body(name).xmat.reshape(3, 3)  # ブロックの向き（1 列目が長い辺の向き）
    turn = math.degrees(b.yaw - math.atan2(R[1, 0], R[0, 0]))
    turn = (turn + 90) % 180 - 90  # 180 度回すと同じ形なので、-90〜90 度に直す
    print(f"{name:8s} x {b.x:.3f}  y {b.y:+.3f} m  "
          f"向き {math.degrees(b.yaw):+4.0f} 度  "
          f"{b.length * 100:.1f} × {b.width * 100:.1f} cm  "
          f"ずれ {error:.1f} mm、{turn:+.1f} 度")
camera.close()

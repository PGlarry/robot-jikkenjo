"""リスト3-6　グリッパーでブロックをつかんで持ち上げ、指の開きと高さを記録する。"""

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from jikkenjo.arm import CLOSED, down_rotation, gravity_offset, solve_ik
from jikkenjo.plot import output_dir, use_japanese_font
from jikkenjo.scene import load_model

m = load_model("pick.xml", "franka_emika_panda")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
work = mujoco.MjData(m)
cube = d.body("cube")

# 実験を短くするため、アームを最初から「つかむ位置」に置いておく
grasp = np.array([0.5, 0.0, 0.02])  # ブロックの中心
q_grasp, _ = solve_ik(m, work, d.qpos[:7], grasp, down_rotation(0.0))
q_lift, _ = solve_ik(m, work, q_grasp, grasp + [0, 0, 0.13], down_rotation(0.0))
d.qpos[:7] = q_grasp
mujoco.mj_forward(m, d)

log = {"t": [], "width": [], "cube_z": []}
while d.time < 2.5:
    if d.time >= 0.5:
        d.ctrl[7] = CLOSED  # 0.5 秒でグリッパーを閉じる
    q = q_lift if d.time >= 1.2 else q_grasp  # 1.2 秒で 13 cm 持ち上げる
    d.ctrl[:7] = q + gravity_offset(m, d)
    mujoco.mj_step(m, d)
    log["t"].append(d.time)
    log["width"].append((d.qpos[7] + d.qpos[8]) * 100)  # 2 本の指の開き [cm]
    log["cube_z"].append(cube.xpos[2] * 100)  # ブロックの中心の高さ [cm]
log = {k: np.array(v) for k, v in log.items()}
print(f"閉じた後の指の開き: {log['width'][-1]:.2f} cm（ブロックの幅は 4 cm）")
print(f"ブロックの高さ: {log['cube_z'][0]:.1f} cm → {log['cube_z'][-1]:.1f} cm")

use_japanese_font()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
ax1.plot(log["t"], log["width"])
ax1.set_ylabel("指の開き [cm]")
ax2.plot(log["t"], log["cube_z"])
ax2.set_ylabel("ブロックの高さ [cm]")
ax2.set_xlabel("時刻 [秒]")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
path = output_dir("ch03") / "list3_6.png"
fig.savefig(path, dpi=120)
print(f"グラフを保存しました: {path}")
plt.show()

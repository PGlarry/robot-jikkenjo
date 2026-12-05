"""リスト2-7　Panda の関節 4 の目標角度を変えて、7 つの関節の動きを記録する。"""

import math

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from jikkenjo.paths import robot_dir
from jikkenjo.plot import output_dir, use_japanese_font

m = mujoco.MjModel.from_xml_path(str(robot_dir("franka_emika_panda") / "scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)

times, targets, angles = [], [], []
while d.time < 2.0:
    # 0.5 秒で関節 4 の目標を +0.5 rad（約 29 度）変える
    if d.time >= 0.5 and len(times) == 250:
        d.ctrl[3] += 0.5
    mujoco.mj_step(m, d)
    times.append(d.time)
    targets.append(d.ctrl[3])
    angles.append(d.qpos[:7].copy())

t = np.array(times)
q = np.degrees(np.array(angles))
start = q[249]  # 目標を変える直前の姿勢
print(f"関節 4: 目標 {math.degrees(targets[-1]):.1f} 度、最後 {q[-1, 3]:.1f} 度")
for i in (0, 1, 2, 4, 5, 6):
    print(f"関節 {i + 1} の最大のずれ: {np.abs(q[:, i] - start[i]).max():.2f} 度")

use_japanese_font()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
ax1.plot(t, np.degrees(targets), "--", color="gray", label="目標角度")
ax1.plot(t, q[:, 3], label="実際の角度")
ax1.set_ylabel("関節 4 [度]")
ax1.legend()
ax1.grid(alpha=0.3)
for i in (0, 1, 2, 4, 5, 6):
    ax2.plot(t, q[:, i] - start[i], label=f"関節 {i + 1}")
ax2.set_ylabel("はじめからのずれ [度]")
ax2.set_xlabel("時刻 [秒]")
ax2.legend(ncol=3)
ax2.grid(alpha=0.3)
fig.tight_layout()
path = output_dir("ch02") / "list2_7.png"
fig.savefig(path, dpi=120)
print(f"グラフを保存しました: {path}")
plt.show()

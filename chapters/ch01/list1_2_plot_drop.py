"""リスト1-2　箱の高さを記録して、グラフにする。"""

import matplotlib.pyplot as plt
import mujoco

from jikkenjo.plot import output_dir, use_japanese_font
from jikkenjo.scene import load_model

m = load_model("box_drop.xml")
d = mujoco.MjData(m)

times, heights = [], []  # 記録用の空のリスト
while d.time < 2.0:
    times.append(d.time)  # リストの最後に値を付け足す
    heights.append(d.qpos[2])
    mujoco.mj_step(m, d)
print(f"記録した数: {len(times)}、最後の高さ: {heights[-1]:.3f} m")

use_japanese_font()  # グラフの日本語が「□」にならないようにする
plt.figure(figsize=(6, 3))
plt.plot(times, heights)
plt.xlabel("時間 [s]")
plt.ylabel("箱の中心の高さ [m]")
plt.grid(True)
plt.tight_layout()
path = output_dir("ch01") / "drop_height.png"
plt.savefig(path)
print("グラフを保存しました:", path)

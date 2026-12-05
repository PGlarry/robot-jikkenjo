"""リスト4-4　トロットの足先の軌道（横から見た形と、前後の速さ）をグラフにする。"""

import matplotlib.pyplot as plt
import numpy as np

from jikkenjo.plot import output_dir, use_japanese_font
from jikkenjo.quad import HEIGHT, Trot


class StraightSwing(Trot):
    """比べるための遊脚期：一定の速さでまっすぐ前へ戻す。"""

    def swing(self, u):
        _, up = super().swing(u)
        return u, up


vx = 0.3  # 胴体を進ませたい速さ [m/s]
t = np.arange(0, 0.35, 0.0005)  # 1 周期分の時刻 [s]
use_japanese_font()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
gaits = [(Trot(), "サイクロイド", "-"), (StraightSwing(), "一定の速さ", "--")]
for gait, label, style in gaits:
    feet = np.array([gait.feet(ti, vx, 0.0)[0][0] for ti in t])  # FL の足先
    x = feet[:, 0]
    z = feet[:, 2] + HEIGHT  # 高さは、地面についているときを 0 にする
    speed = np.gradient(x, t)  # 胴体に対する前後の速さ [m/s]
    ax1.plot(x * 100, z * 100, style, label=label)
    ax2.plot(t, speed, style, label=label)
    print(f"{label}: 着地の直前の前後の速さ {speed[-2]:+.2f} m/s")
ax1.set(xlabel="前後の位置 [cm]（胴体に対して）", ylabel="高さ [cm]",
        title="横から見た足先の軌道")
ax2.axvspan(0, 0.35 * 0.6, color="0.9")  # 支持期を灰色にする
ax2.set(xlabel="時刻 [s]", ylabel="前後の速さ [m/s]",
        title="足先の前後の速さ（灰色は支持期）")
for ax in (ax1, ax2):
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
path = output_dir("ch04") / "foot_trajectory.png"
fig.savefig(path, dpi=150)
print("保存しました:", path)

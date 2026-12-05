"""第3章で共通に使う道具：水平面で動く 2 リンクアームの計算と描画。"""

import math

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from jikkenjo.plot import output_dir, use_japanese_font
from jikkenjo.scene import load_model

L1, L2 = 0.30, 0.25  # リンク 1、リンク 2 の長さ [m]（arm2.xml と同じ）


def load():
    """2 リンクアームのモデルとデータを作る。"""
    m = load_model("arm2.xml")
    d = mujoco.MjData(m)
    return m, d


def fk(q):
    """順運動学：関節角度 q = [θ1, θ2] [rad] から、手先の位置 [x, y] [m] を計算する。"""
    t1, t2 = q
    x = L1 * math.cos(t1) + L2 * math.cos(t1 + t2)
    y = L1 * math.sin(t1) + L2 * math.sin(t1 + t2)
    return np.array([x, y])


def jacobian(q):
    """ヤコビアン：関節を少し回したとき、手先がどの向きにどれだけ動くかを表す 2×2 の行列。

    1 列目は θ1 だけ、2 列目は θ2 だけを 1 rad あたり回したときの手先の速度 [m/rad]。
    """
    t1, t2 = q
    s1, c1 = math.sin(t1), math.cos(t1)
    s12, c12 = math.sin(t1 + t2), math.cos(t1 + t2)
    return np.array([
        [-L1 * s1 - L2 * s12, -L2 * s12],
        [L1 * c1 + L2 * c12, L2 * c12],
    ])


def draw_arm(ax, q, color="tab:blue", alpha=1.0, label=None):
    """アームの姿勢を上から見た図として描く。"""
    t1, t2 = q
    elbow = np.array([L1 * math.cos(t1), L1 * math.sin(t1)])
    hand = fk(q)
    ax.plot([0, elbow[0], hand[0]], [0, elbow[1], hand[1]], "-o", color=color, alpha=alpha,
            linewidth=2.5, markersize=5, label=label)


def new_figure(titles):
    """アームを上から見た図を、titles の数だけ横に並べて用意する（縦横の縮尺はそろえる）。"""
    use_japanese_font()
    fig, axes = plt.subplots(1, len(titles), figsize=(4.2 * len(titles), 4.4), squeeze=False)
    for ax, title in zip(axes[0], titles):
        reach = plt.Circle((0, 0), L1 + L2, color="gray", fill=False, linestyle=":")
        ax.add_patch(reach)
        ax.set_aspect("equal")
        ax.set_xlim(-0.3, 0.7)
        ax.set_ylim(-0.3, 0.7)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    return fig, axes[0]


def save(fig, filename):
    """グラフを output/ch03/ に保存して表示する。"""
    fig.tight_layout()
    path = output_dir("ch03") / filename
    fig.savefig(path, dpi=120)
    print(f"グラフを保存しました: {path}")
    plt.show()

"""リスト3-3　逆運動学：ヤコビアンを使って、手先を目標の位置へ少しずつ近づける。"""

import math

import numpy as np

from planar import draw_arm, fk, jacobian, new_figure, save


def solve_ik(target, q, damping=0.0, steps=10):
    """手先が target に来る関節角度を探す。途中の姿勢も記録して返す。"""
    history = [q]
    for _ in range(steps):
        error = target - fk(q)  # 手先の位置のずれ [m]
        J = jacobian(q)
        # 「J × dq = ずれ」となる関節の回し方 dq を求める。damping > 0 なら減衰つき
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(2), error)
        q = q + dq
        history.append(q)
    return q, history


start = np.radians([-20, 100])  # はじめの姿勢
cases = [
    ("(a) 届く目標", np.array([0.15, 0.40]), 0.0),
    ("(b) 届かない目標（減衰なし）", np.array([0.50, 0.40]), 0.0),
    ("(c) 届かない目標（減衰あり）", np.array([0.50, 0.40]), 0.01),
]
fig, axes = new_figure([title for title, _, _ in cases])
for ax, (title, target, damping) in zip(axes, cases):
    q, history = solve_ik(target, start, damping)
    errors = [np.linalg.norm(target - fk(h)) * 1000 for h in history]
    # 1 回ごとに、いちばん大きく回した関節の角度
    jumps = [np.abs(b - a).max() for a, b in zip(history, history[1:])]
    print(title)
    print("  ずれ [mm]: " + " → ".join(f"{e:.0f}" for e in errors[:6])
          + f" … 最後 {errors[-1]:.1f}")
    print(f"  1 回に回した角度の最大: {math.degrees(max(jumps)):.0f} 度")
    for h in history[:-1]:
        draw_arm(ax, h, color="gray", alpha=0.3)
    draw_arm(ax, history[-1], color="tab:blue")
    ax.plot(*target, "*", color="tab:green", markersize=16)
save(fig, "list3_3.png")

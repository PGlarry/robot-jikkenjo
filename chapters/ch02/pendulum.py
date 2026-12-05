"""第2章で共通に使う道具：単振り子を動かして、角度とトルクを記録する。"""

import math

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from jikkenjo.plot import output_dir, use_japanese_font
from jikkenjo.scene import load_model


def load():
    """単振り子のモデルとデータを作る。"""
    m = load_model("pendulum.xml")
    d = mujoco.MjData(m)
    return m, d


def gravity_torque_max(m) -> float:
    """振り子を水平にしたときに重力がかけるトルク [N·m]（= 質量 × g × 重心までの距離）。"""
    arm = m.body("arm")
    mass = arm.mass[0]  # 振り子全体（棒とおもり）の質量
    distance = abs(arm.ipos[2])  # 回転の中心から重心までの距離
    return mass * 9.81 * distance


def simulate(controller, seconds=4.0, theta0_deg=0.0, push=None, torque_limit=None):
    """振り子を seconds 秒だけ動かす。

    controller:   関数 controller(t, theta, omega) -> トルク [N·m]
                  t は時刻 [s]、theta は角度 [rad]、omega は角速度 [rad/s]
    theta0_deg:   はじめの角度 [度]（0 は真下）
    push:         (時刻 [s], 角速度の変化 [rad/s]) を渡すと、その時刻に振り子を押す
    torque_limit: モーターのトルク上限 [N·m]。省略すると XML の値（±40）
    戻り値:       時刻・角度・トルクの記録（NumPy 配列の辞書）
    """
    m, d = load()
    if torque_limit is not None:
        m.actuator_ctrlrange[0] = [-torque_limit, torque_limit]
    d.qpos[0] = math.radians(theta0_deg)
    mujoco.mj_forward(m, d)
    log = {"t": [], "theta_deg": [], "torque_cmd": [], "torque": []}
    pushed = False
    while d.time < seconds:
        if push is not None and not pushed and d.time >= push[0]:
            d.qvel[0] += push[1]
            pushed = True
        tau = controller(d.time, d.qpos[0], d.qvel[0])
        d.ctrl[0] = tau  # モーターへの指令
        mujoco.mj_step(m, d)
        log["t"].append(d.time)
        log["theta_deg"].append(math.degrees(d.qpos[0]))
        log["torque_cmd"].append(tau)  # 指令したトルク
        # 実際に出たトルク（上限で頭打ちになる）
        log["torque"].append(d.actuator_force[0])
    return {k: np.array(v) for k, v in log.items()}


def plot_angles(runs, title, filename, target_deg=60, torque=False):
    """複数の実験結果（{ラベル: 記録}）の角度を1枚のグラフに重ねて描き、保存して表示する。

    torque=True にすると、下にトルクのグラフも描く。
    """
    use_japanese_font()
    rows = 2 if torque else 1
    fig, axes = plt.subplots(rows, 1, figsize=(7, 3.2 * rows), sharex=True, squeeze=False)
    ax = axes[0, 0]
    for label, log in runs.items():
        ax.plot(log["t"], log["theta_deg"], label=label)
    if target_deg is not None:
        ax.axhline(target_deg, color="gray", linestyle="--", label=f"目標 {target_deg} 度")
    ax.set_ylabel("角度 [度]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    if torque:
        ax2 = axes[1, 0]
        for label, log in runs.items():
            ax2.plot(log["t"], log["torque"], label=label)
        ax2.set_ylabel("トルク [N·m]")
        ax2.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("時刻 [秒]")
    fig.tight_layout()
    path = output_dir("ch02") / filename
    fig.savefig(path, dpi=120)
    print(f"グラフを保存しました: {path}")
    plt.show()

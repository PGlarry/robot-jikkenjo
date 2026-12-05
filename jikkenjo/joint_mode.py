"""第2章：関節モード。矢印キーで関節を選び、目標角度を変えて PD 制御で止める。

  ← →  動かす関節を選ぶ
  ↑ ↓  選んだ関節の目標角度を 5 度ずつ変える

ウィンドウを閉じると、目標角度と実際の角度の記録を output/ch02/ に保存する。
"""

import csv
import math

import matplotlib

matplotlib.use("Agg")  # ビューアと衝突しないよう、グラフは画面に出さずファイルに保存する
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import keys  # noqa: E402
from .mode import Mode  # noqa: E402
from .plot import output_dir, use_japanese_font  # noqa: E402

STEP = math.radians(5)  # ↑↓ を1回押したときに変える角度


class JointMode(Mode):
    name = "関節モード"
    help = "Left/Right: select joint  Up/Down: change target"

    def __init__(self, kp: float = 30.0, kd: float = 6.0):
        # トルクで動くモーター（単振り子など）に使う PD ゲイン
        self.kp = kp
        self.kd = kd
        self.selected = 0
        self.log: list[np.ndarray] = []

    def reset(self, m, d):
        # 関節を直接動かすアクチュエータだけを対象にする（Panda のグリッパーは第3章で扱う）
        self.acts = [i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT]
        joints = [m.actuator_trnid[i, 0] for i in self.acts]
        self.names = [m.joint(j).name for j in joints]
        self.qadr = np.array([m.jnt_qposadr[j] for j in joints])
        self.vadr = np.array([m.jnt_dofadr[j] for j in joints])
        self.ranges = [m.jnt_range[j] if m.jnt_limited[j] else None for j in joints]
        # biastype が affine のアクチュエータは、中に PD 制御（位置サーボ）を持っている
        self.servo = np.array([m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE for i in self.acts])
        self.target = d.qpos[self.qadr].copy()  # いまの姿勢を最初の目標にする
        self.selected = min(self.selected, len(self.acts) - 1)
        self.log = []

    def control(self, m, d):
        q = d.qpos[self.qadr]
        qd = d.qvel[self.vadr]
        # 位置サーボを持つアクチュエータ：目標角度をそのまま渡す（中で PD 制御してくれる）
        # トルクで動くモーター：自分で PD 制御を計算し、重力の分（qfrc_bias）を足す
        torque = self.kp * (self.target - q) - self.kd * qd + d.qfrc_bias[self.vadr]
        d.ctrl[self.acts] = np.where(self.servo, self.target, torque)
        self.log.append(np.concatenate([[d.time], self.target, q]))

    def on_key(self, key):
        n = len(self.acts)
        if key in (keys.LEFT, keys.RIGHT):
            self.selected = (self.selected + (1 if key == keys.RIGHT else -1)) % n
        elif key in (keys.UP, keys.DOWN):
            k = self.selected
            self.target[k] += STEP if key == keys.UP else -STEP
            if self.ranges[k] is not None:  # 関節の可動範囲からはみ出さないようにする
                self.target[k] = float(np.clip(self.target[k], *self.ranges[k]))
        else:
            return False
        k = self.selected
        print(f"関節 {k + 1}/{n}（{self.names[k]}）の目標角度: {math.degrees(self.target[k]):.0f} 度")
        return True

    def status(self, m, d):
        k = self.selected
        now = d.qpos[self.qadr[k]]
        return (f"joint {k + 1}/{len(self.acts)} ({self.names[k]})  "
                f"target {math.degrees(self.target[k]):+6.1f} deg  now {math.degrees(now):+6.1f} deg")

    def close(self):
        """記録を CSV とグラフに保存する。目標角度を変えた関節だけをグラフにする。"""
        if not self.log:
            return
        data = np.array(self.log)
        n = len(self.acts)
        t, target, q = data[:, 0], data[:, 1:1 + n], data[:, 1 + n:]
        out = output_dir("ch02")
        with open(out / "joint_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t"] + [f"target_{s}" for s in self.names] + [f"q_{s}" for s in self.names])
            w.writerows(data.round(5).tolist())
        moved = [k for k in range(n) if np.ptp(target[:, k]) > 1e-9]
        if not moved:
            print(f"記録を保存しました: {out / 'joint_log.csv'}")
            return
        use_japanese_font()
        fig, axes = plt.subplots(len(moved), 1, figsize=(7, 2.4 * len(moved)), sharex=True, squeeze=False)
        for ax, k in zip(axes[:, 0], moved):
            ax.plot(t, np.degrees(target[:, k]), "--", color="gray", label="目標角度")
            ax.plot(t, np.degrees(q[:, k]), color="tab:blue", label="実際の角度")
            ax.set_ylabel(f"{self.names[k]} [度]")
            ax.grid(alpha=0.3)
            ax.legend(loc="best")
        axes[-1, 0].set_xlabel("時刻 [秒]")
        fig.tight_layout()
        fig.savefig(out / "joint_response.png", dpi=120)
        plt.close(fig)
        print(f"記録を保存しました: {out / 'joint_log.csv'}、{out / 'joint_response.png'}")

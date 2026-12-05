"""第4章：四足モード。手書きのトロットで Go2 を歩かせ、キーボードで速さと向きを変える。

  ↑ ↓   前に進む速さを 0.1 m/s ずつ上げる / 下げる（下げ続けると後ろへ歩く）
  ← →   左 / 右に回る速さを 0.3 rad/s ずつ変える
  6     止まって、4 本の足で立つ
  7     押す強さを 0.5 → 1.0 → 1.5 m/s の順に切り替える（Enter で押す）

押したあと 3 秒以内に転んだかどうかを記録し、ビューアを閉じるときに
output/ch04/lab_pushes.csv に保存する。
"""

import csv

import numpy as np

from . import keys
from .mode import Mode
from .plot import output_dir
from .quad import Trot, fallen, pd_torque, stand_pose, support_torque, tilt

SPEED_STEP = 0.1  # ↑ ↓ を 1 回押したときに変える速さ [m/s]
TURN_STEP = 0.3  # ← → を 1 回押したときに変える回る速さ [rad/s]
SPEED_MIN, SPEED_MAX = -0.3, 0.6  # 前に進む速さの範囲 [m/s]
TURN_MAX = 1.2  # 回る速さの上限 [rad/s]
# 指令に近づける速さの上限 [m/s²]、[rad/s²]（急に変えて足がすべらないように）
ACCEL, TURN_ACCEL = 1.0, 3.0
PUSHES = (0.5, 1.0, 1.5)  # 押す強さの候補 [m/s]
WATCH = 3.0  # 押してから、この秒数のうちに転んだら「転倒」と記録する [s]


class QuadMode(Mode):
    name = "四足モード"
    track = "base"  # カメラで胴体を追いかける
    log_folder = "ch04"  # 押した結果の保存先（output/ch04）
    # 画面の幅に収まるよう 2 行に分ける
    help = "Up/Down: speed  Left/Right: turn\n6: stop  7: push strength"

    def __init__(self):
        self.log = []  # 押した結果の記録（リセットしても消さない）
        self.push_index = 1  # 押す強さ（PUSHES の何番目か）。最初は 1.0 m/s

    def reset(self, m, d):
        self.gait = Trot()
        self.stand = stand_pose()
        self.cmd_vx = self.cmd_wz = 0.0  # キーで決めた指令
        self.vx = self.wz = 0.0  # いま歩き方に渡している値（指令へ少しずつ近づける）
        self.walking = False
        self.start = 0.0  # 歩き始めた時刻（歩き方の周期の基準）
        self.speed = 0.0  # 実際に前へ進んでいる速さ（表示用）
        self.down = False  # 転倒したか
        self.pending = None  # 押したあと、結果を待っている記録
        self.now = d.time  # いまの時刻（キーを押したときに使う）

    @property
    def push_speed(self):
        """実験場が Enter で押すときの強さ [m/s]。"""
        return PUSHES[self.push_index]

    def control(self, m, d):
        dt = m.opt.timestep
        self.now = d.time
        if not self.down and fallen(d):
            self.down = True
            print("転倒しました。Backspace で立て直します。")
        self.check_push(d)
        if self.down:  # 転んだら力を抜く
            d.ctrl[:] = 0
            return
        # 指令へ、加速度の上限を守って近づける
        self.vx += np.clip(self.cmd_vx - self.vx, -ACCEL * dt, ACCEL * dt)
        self.wz += np.clip(self.cmd_wz - self.wz, -TURN_ACCEL * dt, TURN_ACCEL * dt)
        if self.walking:
            q, stance = self.gait.joints(d.time - self.start, self.vx, self.wz)
            # 止まる指令が出ていて、速さが 0 まで下がり、4 本とも地面についた瞬間に止まる
            stopped = self.cmd_vx == self.cmd_wz == self.vx == self.wz == 0
            if stopped and stance.all():
                self.walking = False
                print("止まりました。")
        if not self.walking:
            q, stance = self.stand, np.ones(4, dtype=bool)
        d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, stance)
        # 胴体の前向きの速さ（世界座標の速度を胴体の前の向きに直し、揺れをならす）
        forward = d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3]
        self.speed += (forward - self.speed) * 0.01

    def on_key(self, key):
        if key in (keys.UP, keys.DOWN):
            step = SPEED_STEP if key == keys.UP else -SPEED_STEP
            vx = np.clip(self.cmd_vx + step, SPEED_MIN, SPEED_MAX)
            self.cmd_vx = round(float(vx), 2)
        elif key in (keys.LEFT, keys.RIGHT):
            step = TURN_STEP if key == keys.LEFT else -TURN_STEP
            wz = np.clip(self.cmd_wz + step, -TURN_MAX, TURN_MAX)
            self.cmd_wz = round(float(wz), 2)
        elif key == keys.KEY_6:
            self.cmd_vx = self.cmd_wz = 0.0
            print("止まります。")
            return True
        elif key == keys.KEY_7:
            self.push_index = (self.push_index + 1) % len(PUSHES)
            print(f"押す強さ: {self.push_speed} m/s（Enter で押す）")
            return True
        else:
            return False
        if not self.walking and not self.down:
            self.walking = True
            self.start = self.now  # 歩き方の周期の 0 秒は、4 本とも地面についている
        print(f"指令: 前へ {self.cmd_vx:+.1f} m/s、"
              f"回る速さ {self.cmd_wz:+.1f} rad/s")
        return True

    def on_push(self, speed, d):
        if not self.down:
            self.pending = {"time": round(d.time, 2), "push": speed,
                            "cmd_vx": self.cmd_vx, "cmd_wz": self.cmd_wz,
                            "max_tilt": 0.0}

    def check_push(self, d):
        """押したあと WATCH 秒のあいだ様子を見て、転んだかどうかを記録する。"""
        p = self.pending
        if p is None:
            return
        p["max_tilt"] = max(p["max_tilt"], round(tilt(d), 1))
        if self.down or d.time - p["time"] > WATCH:
            p["fell"] = self.down
            self.log.append(p)
            self.pending = None
            if self.down:
                result = "転倒"
            else:
                result = f"立ち直った（最大の傾き {p['max_tilt']:.0f} 度）"
            falls = sum(r["fell"] for r in self.log)
            print(f"{p['push']} m/s で押した結果: {result}"
                  f"（これまで {len(self.log)} 回押して {falls} 回転倒）")

    def status(self, m, d):
        if self.down:
            state = "FALLEN (Backspace: reset)"
        else:
            state = "walk" if self.walking else "stand"
        # 画面の幅に収まるよう 2 行に分ける
        return (f"{state}  cmd {self.cmd_vx:+.1f} m/s  turn {self.cmd_wz:+.1f} rad/s\n"
                f"speed {self.speed:+.2f} m/s  tilt {tilt(d):.0f} deg  "
                f"push {self.push_speed} m/s")

    def close(self):
        if not self.log:
            return
        path = output_dir(self.log_folder) / "lab_pushes.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.log[0].keys())
            writer.writeheader()
            writer.writerows(self.log)
        print("押した結果を記録しました:", path)

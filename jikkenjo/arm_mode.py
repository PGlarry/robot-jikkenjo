"""第3章：アームモード。キーボードで指先を動かし、ブロックをつかんで置く。

  ← →          指先を x 方向（画面の左右）に 2 cm 動かす
  ↑ ↓          指先を y 方向（画面の奥と手前）に 2 cm 動かす
  PageUp/Down  指先を 2 cm 上げる / 下げる
  6            グリッパーを開く / 閉じる
  7            ブロックを自動でつかんで、緑の置き場所に置く
  8            ブロックをランダムな位置と向きに置き直す

指先を動かすたびに逆運動学で関節角度を求め、7 つの位置サーボに渡す。
"""

import math

import mujoco
import numpy as np

from . import keys
from .arm import (CLOSED, N_ARM, OPEN, Sequencer, cube_yaw, down_rotation, gravity_offset,
                  pick_and_place, solve_ik, tcp_pose)
from .mode import Mode

MOVE = 0.02  # キーを 1 回押したときに指先を動かす距離 [m]
LIMIT_LO = np.array([0.25, -0.40, 0.02])  # 指先を動かせる範囲（x, y, z の下限）[m]
LIMIT_HI = np.array([0.75, 0.40, 0.60])  # （上限）
MAX_ERROR = 0.005  # 逆運動学のずれがこれより大きい位置へは動かさない [m]
MAX_SPEED = 1.0  # キー操作で関節を動かす速さの上限 [rad/s]（急に動かして物を落とさないように）

# キーと、指先を動かす向き（x, y, z）
DIRECTIONS = {
    keys.RIGHT: (1, 0, 0), keys.LEFT: (-1, 0, 0),
    keys.UP: (0, 1, 0), keys.DOWN: (0, -1, 0),
    keys.PAGE_UP: (0, 0, 1), keys.PAGE_DOWN: (0, 0, -1),
}


class ArmMode(Mode):
    name = "アームモード"
    # 画面の幅に収まるよう 2 行に分ける
    help = "Arrows, PageUp/PageDown: move hand\n6: gripper  7: auto pick & place  8: move block"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, m, d):
        self.cube = m.joint("cube").qposadr[0]  # ブロックの位置と向きが qpos のどこにあるか
        self.cube_v = m.joint("cube").dofadr[0]  # ブロックの速度が qvel のどこにあるか
        self.reset_hand(m, d)

    def reset_hand(self, m, d):
        """指先の目標を、いまの指先の位置にする（第6章の仕分けモードでも使う）。"""
        self.m, self.d = m, d  # キー操作でブロックを置き直すときに使う
        self.work = mujoco.MjData(m)  # 逆運動学の計算用
        mujoco.mj_kinematics(m, d)
        p, _ = tcp_pose(m, d)
        self.yaw = 0.0
        # いまの指先の位置を、真下向きで実現する関節角度を最初の目標にする
        self.q, _ = solve_ik(m, self.work, d.qpos[:N_ARM], p, down_rotation(self.yaw))
        self.q_now = self.q.copy()  # いまサーボに送っている関節角度（self.q へ少しずつ近づける）
        self.target = p.copy()
        self.grip = OPEN
        self.seq: Sequencer | None = None

    def control(self, m, d):
        if self.seq is not None:  # 自動でつかんで置いている最中
            self.q, self.grip = self.seq.command(d.time)
            self.q_now = self.q.copy()
            if self.seq.done:
                last = self.seq.steps[-1]
                self.target, self.yaw = np.array(last.pos), last.yaw
                self.seq = None
                self.report()
        else:  # キー操作で決めた目標 self.q へ、速さの上限を守って近づける
            step = MAX_SPEED * m.opt.timestep
            self.q_now += np.clip(self.q - self.q_now, -step, step)
        # 重力の分を足して位置サーボに渡す
        d.ctrl[:N_ARM] = self.q_now + gravity_offset(m, d)
        d.ctrl[N_ARM] = self.grip

    def on_key(self, key):
        if key == keys.KEY_7:
            self.start_auto()
        elif key == keys.KEY_8:
            self.move_cube()
        elif self.seq is not None and key in (keys.KEY_6, *DIRECTIONS):
            print("自動で動いている最中です。終わるまで待ってください。")
        elif key == keys.KEY_6:
            self.grip = CLOSED if self.grip == OPEN else OPEN
            print("グリッパーを閉じる" if self.grip == CLOSED else "グリッパーを開く")
        elif key in DIRECTIONS:
            self.move_hand(np.array(DIRECTIONS[key]) * MOVE)
        else:
            return False
        return True

    def move_hand(self, delta):
        """指先の目標を delta だけ動かす。届かない位置なら動かさない。"""
        goal = np.clip(self.target + delta, LIMIT_LO, LIMIT_HI)
        if np.allclose(goal, self.target):
            print("これ以上は動かせません（動かせる範囲の端です）。")
            return
        R_goal = down_rotation(self.yaw)  # 指は真下、手の向きは self.yaw
        q, error = solve_ik(self.m, self.work, self.q, goal, R_goal)
        if error > MAX_ERROR:
            print(f"届かない位置です（ずれ {error * 1000:.0f} mm）。動かしません。")
            return
        self.q, self.target = q, goal
        x, y, z = goal
        print(f"指先の目標: x = {x:.2f}, y = {y:.2f}, z = {z:.2f} m")

    def start_auto(self):
        """いまのブロックの位置と向きから手順を作り、自動でつかんで置く。"""
        if self.seq is not None:
            return
        d, a = self.d, self.cube
        goal = d.site("goal").xpos
        steps = pick_and_place(d.qpos[a:a + 3], cube_yaw(d.qpos[a + 3:a + 7]), goal)
        self.seq = Sequencer(self.m, steps, self.q_now, d.time)
        print("自動でつかんで置きます。")

    def move_cube(self):
        """ブロックをランダムな位置と向きに置き直す（置き場所とは重ならない範囲）。"""
        if self.seq is not None:
            print("自動で動いている最中です。終わるまで待ってください。")
            return
        d, a, v = self.d, self.cube, self.cube_v
        yaw = self.rng.uniform(-math.pi / 4, math.pi / 4)
        d.qpos[a:a + 3] = (self.rng.uniform(0.35, 0.65), self.rng.uniform(-0.25, 0.2), 0.02)
        d.qpos[a + 3:a + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        d.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.m, d)
        x, y = d.qpos[a:a + 2]
        print(f"ブロックを置き直しました: x = {x:.2f}, y = {y:.2f} m、向き {math.degrees(yaw):+.0f} 度")

    def report(self):
        """自動の動作が終わったら、ブロックが置き場所の中心からどれだけずれたかを表示する。"""
        cube = self.d.qpos[self.cube:self.cube + 3]
        goal = self.d.site("goal").xpos
        error = math.hypot(cube[0] - goal[0], cube[1] - goal[1])
        result = "成功" if error < 0.02 and cube[2] < 0.03 else "失敗"
        print(f"完了：置き場所の中心からのずれ {error * 1000:.1f} mm（{result}）")

    def status(self, m, d):
        p, _ = tcp_pose(m, d)
        grip = "closed" if self.grip == CLOSED else "open"
        auto = f"  auto: step {self.seq.index + 1}/{len(self.seq.steps)}" if self.seq else ""
        return f"hand x {p[0]:+.2f}  y {p[1]:+.2f}  z {p[2]:.2f} m  gripper {grip}{auto}"

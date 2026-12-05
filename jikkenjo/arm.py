"""第3章：ロボットアーム（Franka Panda）の手先を動かす道具。

  tcp_pose()      順運動学：いまの関節角度から、指先の位置と向きを求める
  solve_ik()      逆運動学：指先を狙った位置と向きにする関節角度を、ヤコビアンで探す
  gravity_offset  位置サーボの指令に足す、重力の分の角度
  pick_and_place  つかんで置く動作の手順（状態）の一覧
  Sequencer       手順を 1 つずつ、なめらかに実行する
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

N_ARM = 7  # アームの関節の数（qpos の先頭 7 個）
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])  # hand から見た TCP の位置 [m]
OPEN, CLOSED = 255.0, 0.0  # グリッパーへの指令（開く・閉じる）


def tcp_pose(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """指先の中心（TCP）の位置 p [m] と、手の向きを表す回転行列 R を返す。"""
    hand = d.body("hand")
    R = hand.xmat.reshape(3, 3)  # 各列が hand の x, y, z 軸の向き
    p = hand.xpos + R @ TCP_OFFSET  # hand の原点から、手の向きに沿って指先まで進む
    return p, R


def gravity_offset(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """位置サーボへの指令に足す角度（第2章の重力補償を、位置サーボ向けに直したもの）。

    サーボの力は Kp ×（指令 − 角度）なので、重力トルク ÷ Kp だけ指令を先にずらしておくと、
    重力と釣り合ったときに、ちょうど狙った角度で止まる。
    """
    return d.qfrc_bias[:N_ARM] / m.actuator_gainprm[:N_ARM, 0]


def down_rotation(yaw: float) -> np.ndarray:
    """指先を真下に向け、z 軸まわりに yaw [rad] だけ回した手の向き（回転行列）。"""
    c, s = math.cos(yaw), math.sin(yaw)
    # 各列が hand の x 軸、y 軸、z 軸の向き。z 軸（指の伸びる向き）は真下
    return np.array([[c, s, 0.0],
                     [s, -c, 0.0],
                     [0.0, 0.0, -1.0]])


def rotation_error(R_goal: np.ndarray, R: np.ndarray) -> np.ndarray:
    """向きのずれ：R から R_goal へ回すときの回転軸の向きで、大きさが回す角度（小さいとき）。"""
    E = R_goal @ R.T
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


def solve_ik(m, work, q_start, p_goal, R_goal, iters=100, damping=1e-3):
    """逆運動学：指先が位置 p_goal、向き R_goal になる関節角度を探す。

    work は計算用の MjData（ロボットを実際に動かすデータとは別に用意する）。
    戻り値は (関節角度 7 個, 残った位置のずれ [m])。
    """
    hand = m.body("hand").id
    jacp = np.zeros((3, m.nv))  # 位置のヤコビアン
    jacr = np.zeros((3, m.nv))  # 向きのヤコビアン
    lo, hi = m.jnt_range[:N_ARM, 0], m.jnt_range[:N_ARM, 1]
    work.qpos[:N_ARM] = q_start
    for _ in range(iters):
        mujoco.mj_kinematics(m, work)  # 関節角度から各部品の位置と向きを計算する
        mujoco.mj_comPos(m, work)  # ヤコビアンの計算に必要な準備
        p, R = tcp_pose(m, work)
        error = np.concatenate([p_goal - p, rotation_error(R_goal, R)])
        if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
            break
        mujoco.mj_jac(m, work, jacp, jacr, p, hand)  # TCP のヤコビアン
        J = np.vstack([jacp[:, :N_ARM], jacr[:, :N_ARM]])  # アームの 7 関節の分
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), error)  # 減衰つき
        # 関節を回し、可動範囲に収める
        work.qpos[:N_ARM] = np.clip(work.qpos[:N_ARM] + dq, lo, hi)
    mujoco.mj_kinematics(m, work)
    p, _ = tcp_pose(m, work)
    return work.qpos[:N_ARM].copy(), float(np.linalg.norm(p_goal - p))


@dataclass
class Step:
    """手順の 1 つ（状態）：指先をどこへ、どの向きで、グリッパーをどうして、何秒で。"""

    name: str
    pos: tuple[float, float, float]  # 指先の目標位置 [m]
    yaw: float  # 手の向き（z 軸まわり）[rad]
    grip: float  # グリッパーの指令（OPEN か CLOSED）
    seconds: float  # この手順にかける時間 [s]


def pick_and_place(cube, cube_yaw, goal, hover=0.15, grasp_z=0.02):
    """ブロックをつかんで、goal の上に置く手順。

    cube, goal: ブロックと置き場所の位置 [x, y]、cube_yaw: ブロックの向き [rad]
    hover: 移動するときの高さ、grasp_z: つかむ高さ [m]（ブロックの中心）
    """
    (cx, cy), (gx, gy) = cube[:2], goal[:2]
    return [
        Step("ブロックの上へ", (cx, cy, hover), cube_yaw, OPEN, 1.5),
        Step("下ろす", (cx, cy, grasp_z), cube_yaw, OPEN, 1.0),
        Step("つかむ", (cx, cy, grasp_z), cube_yaw, CLOSED, 0.6),
        Step("持ち上げる", (cx, cy, hover), cube_yaw, CLOSED, 1.0),
        Step("置き場所の上へ", (gx, gy, hover), 0.0, CLOSED, 1.5),
        Step("下ろす", (gx, gy, grasp_z + 0.005), 0.0, CLOSED, 1.0),
        Step("放す", (gx, gy, grasp_z + 0.005), 0.0, OPEN, 0.6),
        Step("離れる", (gx, gy, hover), 0.0, OPEN, 0.8),
    ]


def cube_yaw(quat) -> float:
    """ブロックの向き（四元数）から、つかむときの手の向き [rad] を求める。

    立方体は 90 度回すと同じ形になるので、-45〜45 度の範囲に直す。
    """
    w, x, y, z = quat
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4


class Sequencer:
    """手順（Step の一覧）を順番に実行する。いまどの手順にいるかが「状態」になる。

    各手順のはじめに逆運動学で目標の関節角度を求め、前の角度から
    なめらかに（はじめと終わりをゆっくり）変えていく。
    """

    def __init__(self, m, steps, q_start, t_start):
        self.m, self.steps = m, steps
        self.work = mujoco.MjData(m)
        self.index = -1  # いまの手順の番号（-1 はまだ始めていない）
        self.q_goal = np.array(q_start, dtype=float)
        self.max_error = 0.0  # 逆運動学で残ったずれの最大値 [m]
        self._next(t_start)

    def _next(self, t):
        """次の手順に進み、その手順の目標の関節角度を求める。"""
        self.index += 1
        self.t0 = t
        self.q_from = self.q_goal
        if self.done:
            return
        step = self.steps[self.index]
        p_goal, R_goal = np.array(step.pos), down_rotation(step.yaw)
        self.q_goal, err = solve_ik(self.m, self.work, self.q_from, p_goal, R_goal)
        self.max_error = max(self.max_error, err)

    @property
    def done(self) -> bool:
        return self.index >= len(self.steps)

    @property
    def name(self) -> str:
        return "完了" if self.done else self.steps[self.index].name

    def command(self, t) -> tuple[np.ndarray, float]:
        """時刻 t でアームに送る関節角度 7 個と、グリッパーの指令を返す。"""
        if self.done:
            return self.q_goal, self.steps[-1].grip
        step = self.steps[self.index]
        s = min((t - self.t0) / step.seconds, 1.0)  # この手順の進み具合（0〜1）
        s = 3 * s**2 - 2 * s**3  # はじめと終わりをゆっくりにする
        q = self.q_from + (self.q_goal - self.q_from) * s
        if t - self.t0 >= step.seconds:
            self._next(t)
        return q, step.grip

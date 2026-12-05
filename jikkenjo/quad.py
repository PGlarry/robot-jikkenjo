"""第4章：四足ロボット Unitree Go2 を立たせて歩かせるための道具。

脚の並びは go2.xml のアクチュエータと同じ FL, FR, RL, RR
（左前、右前、左後ろ、右後ろ）。1 本の脚に関節が 3 つあり、付け根から順に
hip（脚を横に開く）、thigh（太もも）、calf（すね）である。
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .paths import robot_dir
from .scene import load_model

LEGS = ("FL", "FR", "RL", "RR")
# 胴体の中心から見た、各脚の付け根（hip 関節）の位置 [m]
HIP_POS = np.array([[0.1934, 0.0465, 0], [0.1934, -0.0465, 0],
                    [-0.1934, 0.0465, 0], [-0.1934, -0.0465, 0]])
SIDE = (1, -1, 1, -1)  # 左の脚は +1、右の脚は -1
HIP_OFFSET = 0.0955  # hip 関節から太ももの付け根までの、横方向の距離 [m]
THIGH = CALF = 0.213  # 太もも、すねの長さ [m]
HEIGHT = 0.27  # 立っているとき、付け根から足先（の球の中心）までの高さ [m]
KP, KD = 200.0, 1.0  # 関節の PD 制御のゲイン


def load_go2():
    """Go2 のモデルとデータを作り、キーフレーム（立った姿勢）に置く。"""
    m = load_model(robot_dir("unitree_go2") / "scene.xml")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    return m, d


def leg_fk(q, side):
    """脚の順運動学：関節角度 q = (hip, thigh, calf) [rad] から足先の位置 [m]。

    足先の位置は、その脚の付け根から見た値（向きは胴体と同じ）。
    """
    a, t, c = q
    # 太ももとすねが動く縦の平面の中で、足先の前後 x と上下 z を求める
    x = -THIGH * math.sin(t) - CALF * math.sin(t + c)
    z = -THIGH * math.cos(t) - CALF * math.cos(t + c)
    y = side * HIP_OFFSET
    # hip 関節が、その平面ごと x 軸（前後の軸）まわりに a だけ傾ける
    ca, sa = math.cos(a), math.sin(a)
    return np.array([x, y * ca - z * sa, y * sa + z * ca])


def leg_ik(p, side):
    """脚の逆運動学：付け根から見た足先の位置 p [m] から、関節角度 [rad]。"""
    x, y, z = p
    d = side * HIP_OFFSET
    # (1) hip：前から見て、足先が真下からどれだけ横にずれているかで決まる
    h = -math.sqrt(max(y * y + z * z - d * d, 1e-9))  # 縦の平面の中での足先の高さ
    a = math.atan2(z, y) - math.atan2(h, d)
    a = (a + math.pi) % (2 * math.pi) - math.pi  # -π〜π に収める
    # (2) calf：太もも・すね・「付け根と足先を結ぶ線」の三角形に余弦定理を使う
    cos_c = (x * x + h * h - THIGH**2 - CALF**2) / (2 * THIGH * CALF)
    c = -math.acos(min(max(cos_c, -1.0), 1.0))  # 膝は後ろに曲がるので負
    # (3) thigh：付け根から足先への向きから、膝で曲がった分を引く
    bend = math.atan2(CALF * math.sin(c), THIGH + CALF * math.cos(c))
    t = math.atan2(-x, -h) - bend
    return np.array([a, t, c])


def stand_pose(height=HEIGHT):
    """4 本の足先を付け根の真下 height [m] に置く関節角度（12 個）。"""
    feet = [(0, s * HIP_OFFSET, -height) for s in SIDE]
    return np.concatenate([leg_ik(p, s) for p, s in zip(feet, SIDE)])


def pd_torque(d, q_target, kp=KP, kd=KD):
    """関節を q_target に近づけるトルク（第2章の PD 制御）。"""
    return kp * (q_target - d.qpos[7:19]) - kd * d.qvel[6:18]


def support_torque(m, d, stance):
    """地面についている脚で体重を受け持つためのトルク τ = Jᵀ F。

    stance は脚ごとに「地面についているか」を表す 4 つの真偽値。
    体重を、ついている脚で等分して支える。
    """
    tau = np.zeros(12)
    n = int(np.sum(stance))
    if n == 0:
        return tau
    weight = m.body_subtreemass[1] * -m.opt.gravity[2]  # ロボット全体の重さ [N]
    force = np.array([0.0, 0.0, -weight / n])  # 1 本の足先が地面を押す力 [N]
    jac = np.zeros((3, m.nv))
    for i, leg in enumerate(LEGS):
        if stance[i]:
            # 第3章と同じヤコビアンを、足先の球の中心で求める
            calf = m.body(leg + "_calf").id
            mujoco.mj_jac(m, d, jac, None, d.geom(leg).xpos, calf)
            J = jac[:, 6 + 3 * i:9 + 3 * i]  # この脚の 3 つの関節の列だけ使う
            tau[3 * i:3 * i + 3] = J.T @ force
    return tau


def stand_up(m, d, seconds=1.0):
    """その場で seconds 秒立たせて、姿勢を落ち着かせる。"""
    q = stand_pose()
    for _ in range(round(seconds / m.opt.timestep)):
        d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, [True] * 4)
        mujoco.mj_step(m, d)


@dataclass
class Trot:
    """トロット：対角の脚（FL と RR、FR と RL）を組にして、交互に振り出す歩き方。"""

    period: float = 0.35  # 1 周期（4 本の脚がひととおり動く時間）[s]
    duty: float = 0.6  # 1 周期のうち、足が地面についている割合
    lift: float = 0.08  # 振り出すときに足を上げる高さ [m]
    height: float = HEIGHT  # 付け根から足先までの高さ [m]
    phase: tuple = (0.0, 0.5, 0.5, 0.0)  # 脚ごとの開始のずれ（周期に対する割合）

    def foot_velocity(self, home, vx, vy, wz):
        """胴体が (vx, vy, wz) で動くとき、足先のふだんの位置 home が動く速さ。

        旋回すると、足先は胴体の中心のまわりの円に沿って（接線の向きに）動く。
        """
        return np.array([vx - wz * home[1], vy + wz * home[0]])

    def swing(self, u):
        """遊脚期の進み具合 u（0〜1）から、前へ戻した割合と、上げる高さ [m]。"""
        # サイクロイド曲線：動き始めと着地の瞬間に、前後の速さが 0 になる
        forward = u - math.sin(2 * math.pi * u) / (2 * math.pi)
        up = self.lift * (1 - math.cos(2 * math.pi * u)) / 2
        return forward, up

    def feet(self, t, vx, wz, vy=0.0):
        """時刻 t [s] の足先の目標位置（4×3 の配列）と、地面についているか。

        足先の位置は、それぞれの脚の付け根から見た値。
        vx, vy は胴体を進ませたい速さ [m/s]（前、左が正）、
        wz は旋回の速さ [rad/s]（左回りが正）。
        """
        feet = np.zeros((4, 3))
        stance = np.zeros(4, dtype=bool)
        t_stance = self.period * self.duty  # 1 回の支持期の長さ [s]
        for i, s in enumerate(SIDE):
            # 胴体の中心から見た、足先のふだんの位置
            home = HIP_POS[i] + (0, s * HIP_OFFSET, 0)
            # 支持期のあいだに、足先が胴体に対して動く距離
            step = self.foot_velocity(home, vx, vy, wz) * t_stance
            # 周期の中のどこにいるか（0〜1）
            ph = (t / self.period + self.phase[i]) % 1.0
            if ph < self.duty:  # 支持期：足先を後ろへ動かして、胴体を前に進める
                stance[i] = True
                xy = step / 2 - step * (ph / self.duty)
                z = 0.0
            else:  # 遊脚期：足を上げて前へ戻す
                forward, z = self.swing((ph - self.duty) / (1 - self.duty))
                xy = -step / 2 + step * forward
            feet[i] = (xy[0], s * HIP_OFFSET + xy[1], -self.height + z)
        return feet, stance

    def joints(self, t, vx, wz, vy=0.0):
        """時刻 t の関節角度の目標（12 個）と、地面についている脚。"""
        feet, stance = self.feet(t, vx, wz, vy)
        q = np.concatenate([leg_ik(feet[i], s) for i, s in enumerate(SIDE)])
        return q, stance


def touching(m, d):
    """4 本の足先それぞれが、いま床に触れているか。"""
    feet = [m.geom(leg).id for leg in LEGS]
    result = np.zeros(4, dtype=bool)
    for c in d.contact[:d.ncon]:
        for i, g in enumerate(feet):
            if g in (c.geom1, c.geom2):
                result[i] = True
    return result


def tilt(d):
    """胴体の傾き [度]：胴体の上向きの軸が、真上からどれだけずれているか。"""
    return math.degrees(math.acos(min(max(d.xmat[1][8], -1.0), 1.0)))


def heading(d):
    """胴体の向き（真上から見た角度）[度]。左回りが正で、-180〜180 の範囲。"""
    w, x, y, z = d.qpos[3:7]
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def fallen(d):
    """転倒したか：胴体が低すぎるか、大きく傾いた。"""
    return d.qpos[2] < 0.15 or tilt(d) > 60

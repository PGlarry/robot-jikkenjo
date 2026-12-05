"""リスト2-4　重力補償：重力の分のトルクを先に足しておく。"""

import math

from pendulum import gravity_torque_max, load, plot_angles, simulate

TARGET = math.radians(60)
KP, KD = 30, 6

m, _ = load()
MGL = gravity_torque_max(m)  # 水平のときの重力トルク（質量 × g × 重心までの距離）


def pd_control(t, theta, omega):
    return KP * (TARGET - theta) - KD * omega


def pd_gravity(t, theta, omega):
    gravity = MGL * math.sin(theta)  # いまの角度で重力がかけるトルク
    return KP * (TARGET - theta) - KD * omega + gravity  # その分を先に足す


push = (2.0, 3.0)  # 2 秒後に押す
a = simulate(pd_control, seconds=4, push=push)
b = simulate(pd_gravity, seconds=4, push=push)
print(f"PD 制御だけ:       押す前 {a['theta_deg'][900]:.1f} 度、"
      f"最後 {a['theta_deg'][-1]:.1f} 度")
print(f"PD 制御 + 重力補償: 押す前 {b['theta_deg'][900]:.1f} 度、"
      f"最後 {b['theta_deg'][-1]:.1f} 度")

plot_angles({"PD 制御だけ": a, "PD 制御 + 重力補償": b},
            "重力補償の効果（2 秒後に押す）", "list2_4.png")

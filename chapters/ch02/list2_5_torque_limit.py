"""リスト2-5　トルクの上限：モーターが出せる力には限りがある。"""

import math

from pendulum import gravity_torque_max, load, plot_angles, simulate

TARGET = math.radians(60)
KP, KD = 300, 20  # 大きめのゲイン

m, _ = load()
MGL = gravity_torque_max(m)
print(f"60 度で支えるのに必要なトルク: {MGL * math.sin(TARGET):.2f} N·m")


def pd_gravity(t, theta, omega):
    return KP * (TARGET - theta) - KD * omega + MGL * math.sin(theta)


runs = {}
for limit in (40, 10, 4):  # モーターの上限を変える
    log = simulate(pd_gravity, seconds=4, torque_limit=limit)
    runs[f"上限 {limit} N·m"] = log
    tail = log["theta_deg"][-1000:]  # 最後の 2 秒
    print(f"上限 {limit:2d} N·m: 指令の最大 {log['torque_cmd'].max():6.1f} N·m、"
          f"実際の最大 {log['torque'].max():5.1f} N·m、"
          f"最後の 2 秒は {tail.min():.1f}〜{tail.max():.1f} 度")

plot_angles(runs, "トルクの上限を変える", "list2_5.png", torque=True)

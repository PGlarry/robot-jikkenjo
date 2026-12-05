"""リスト2-3　PD 制御：P 制御に「速さに比例したブレーキ」を足す。"""

import math

from pendulum import plot_angles, simulate

TARGET = math.radians(60)
KP = 30


def pd_control(t, theta, omega):
    error = TARGET - theta
    return KP * error - KD * omega  # 速く動いているほど強くブレーキをかける


runs = {}
for KD in (0, 1, 3, 6):  # D ゲインを変えて 4 回試す
    log = simulate(pd_control, seconds=4)
    runs[f"Kd = {KD}"] = log
    print(f"Kd = {KD}: 最大 {log['theta_deg'].max():5.1f} 度、"
          f"最後は {log['theta_deg'][-1]:5.1f} 度")

plot_angles(runs, "PD 制御：Kp = 30 で、ゲイン Kd を変える", "list2_3.png")

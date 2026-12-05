"""リスト2-2　P 制御：目標とのずれに比例したトルクを出す。"""

import math

from pendulum import plot_angles, simulate

TARGET = math.radians(60)


def p_control(t, theta, omega):
    error = TARGET - theta  # 目標とのずれ（偏差）
    return KP * error  # ずれが大きいほど強く押し戻す


runs = {}
for KP in (2, 10, 30):  # P ゲインを変えて 3 回試す
    log = simulate(p_control, seconds=6)
    runs[f"Kp = {KP}"] = log
    tail = log["theta_deg"][-1000:]  # 最後の 2 秒
    print(f"Kp = {KP:2d}: 最後の 2 秒は "
          f"{tail.min():5.1f}〜{tail.max():5.1f} 度で揺れている")

plot_angles(runs, "P 制御：ゲイン Kp を変える", "list2_2.png")

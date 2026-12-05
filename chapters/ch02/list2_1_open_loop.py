"""リスト2-1　開ループ制御：トルクを決め打ちして、振り子を 60 度で止めようとする。"""

import math

from pendulum import gravity_torque_max, load, plot_angles, simulate

TARGET = math.radians(60)  # 目標の角度（ラジアン）

m, _ = load()
TAU = gravity_torque_max(m) * math.sin(TARGET)  # 60 度でちょうど重力とつり合うトルク
print(f"決め打ちトルク: {TAU:.2f} N·m")


def open_loop(t, theta, omega):
    return TAU  # 角度は見ない。いつも同じトルクを出す


a = simulate(open_loop, seconds=3)  # 真下（0 度）から始める
# 60 度から始め、2 秒後に押す
b = simulate(open_loop, seconds=6, theta0_deg=60, push=(2.0, 1.0))
print(f"真下から: 3 秒後の角度 {a['theta_deg'][-1]:.0f} 度")
print(f"60 度から: 押す前 {b['theta_deg'][900]:.1f} 度、最後の 1 秒は "
      f"{b['theta_deg'][-500:].min():.1f}〜{b['theta_deg'][-500:].max():.1f} 度")

plot_angles({"真下から始める": a}, "開ループ制御（真下から）", "list2_1a.png",
            target_deg=60)
plot_angles({"60 度から始め、2 秒後に押す": b}, "開ループ制御（60 度から）",
            "list2_1b.png")

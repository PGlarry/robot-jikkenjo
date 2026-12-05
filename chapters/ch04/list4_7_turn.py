"""リスト4-7　その場で旋回させる。足先を前後だけに動かす場合と、接線の向きに動かす場合。"""

import math

import numpy as np
from walk import walk

from jikkenjo.quad import Trot


class ForwardOnly(Trot):
    """旋回のときも、足先を前後にしか動かさない（最初に考えがちなやり方）。"""

    def foot_velocity(self, home, vx, vy, wz):
        return np.array([vx - wz * home[1], vy])


print("6 秒間その場で旋回させたときに回った角度:")
for wz in [0.4, 0.8, 1.2]:
    target = math.degrees(wz * 6)
    a = walk(ForwardOnly(), vx=0.0, wz=wz, seconds=6)["turned"]
    b = walk(Trot(), vx=0.0, wz=wz, seconds=6)["turned"]
    print(f"  指令 {wz} rad/s（{target:.0f} 度）: "
          f"前後だけ {a:.0f} 度（{a / target:.0%}）、"
          f"接線の向き {b:.0f} 度（{b / target:.0%}）")

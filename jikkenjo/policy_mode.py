"""第5章：方策モード。学習した方策で Go2 を歩かせ、キーボードで速さと向きを変える。

キー操作は第4章の四足モードと同じ（↑ ↓ 速さ、← → 回る速さ、6 止まる、7 押す強さ）。
  8     著者の方策と、自分で学習させた方策を切り替える

自分の方策は、chapters/ch05/train.py が output/ch05/swing/policy.npz に保存したもの。
押した結果は output/ch05/lab_pushes.csv に保存する。
"""

import numpy as np

from . import keys
from .paths import OUTPUT
from .policy import AUTHOR_POLICY, DECIMATION, Policy, joint_torque, observe
from .quad import fallen, tilt
from .quad_mode import QuadMode

OWN_POLICY = OUTPUT / "ch05" / "swing" / "policy.npz"


class PolicyMode(QuadMode):
    name = "方策モード"
    help = "Up/Down: speed  Left/Right: turn\n6: stop  7: push strength  8: policy"
    log_folder = "ch05"  # 押した結果の保存先（output/ch05）

    def __init__(self):
        super().__init__()
        self.own = False  # 自分で学習させた方策を使っているか
        self.policy = Policy(AUTHOR_POLICY)

    def reset(self, m, d):
        super().reset(m, d)
        self.action = np.zeros(12)  # 方策が最後に決めた行動
        self.count = 0  # 物理のステップを数える

    def control(self, m, d):
        self.now = d.time
        if not self.down and fallen(d):
            self.down = True
            print("転倒しました。Backspace で立て直します。")
        self.check_push(d)
        if self.down:  # 転んだら力を抜く
            d.ctrl[:] = 0
            return
        # 学習のときと同じく、物理の 10 ステップ（0.02 秒）に 1 回だけ方策を呼ぶ
        if self.count % DECIMATION == 0:
            cmd = (self.cmd_vx, self.cmd_wz)
            self.action = self.policy(observe(d, cmd, self.action))
        self.count += 1
        d.ctrl[:] = joint_torque(d, self.action)
        forward = d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3]
        self.speed += (forward - self.speed) * 0.01

    def on_key(self, key):
        if key != keys.KEY_8:
            return super().on_key(key)
        if not self.own and not OWN_POLICY.exists():
            print(f"自分の方策がまだありません（{OWN_POLICY}）。")
            print("chapters/ch05/train.py で学習させると作られます。")
            return True
        self.own = not self.own
        self.policy = Policy(OWN_POLICY if self.own else AUTHOR_POLICY)
        print("自分の方策に切り替えました。" if self.own else "著者の方策に切り替えました。")
        return True

    def status(self, m, d):
        state = "FALLEN (Backspace: reset)" if self.down else "policy"
        who = "own" if self.own else "author"
        return (f"{state} ({who})  cmd {self.cmd_vx:+.1f} m/s  "
                f"turn {self.cmd_wz:+.1f} rad/s\n"
                f"speed {self.speed:+.2f} m/s  tilt {tilt(d):.0f} deg  "
                f"push {self.push_speed} m/s")

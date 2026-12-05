"""リスト3-2　ヤコビアン：関節を少しだけ回したときの手先の動きを、ヤコビアンで予想する。"""

import numpy as np

from planar import fk, jacobian

q = np.radians([30, 60])  # いまの関節角度
J = jacobian(q)
print("ヤコビアン J [m/rad]（1 列目: θ1、2 列目: θ2）")
print(J.round(3))

dq = np.radians([1, -2])  # θ1 を +1 度、θ2 を -2 度だけ回す
actual = (fk(q + dq) - fk(q)) * 1000  # 実際の手先の動き [mm]
predicted = J @ dq * 1000  # ヤコビアンから予想した手先の動き [mm]
print(f"実際の動き:      ({actual[0]:+.2f}, {actual[1]:+.2f}) mm")
print(f"J から予想した:  ({predicted[0]:+.2f}, {predicted[1]:+.2f}) mm")

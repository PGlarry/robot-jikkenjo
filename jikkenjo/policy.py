"""第5章：学習した方策（ポリシー）で Go2 を歩かせるための道具。

方策は、観測（ロボットの状態と指令）を受け取って、行動（12 個の関節の目標角度）
を返す関数である。中身は小さなニューラルネットワークで、計算は行列のかけ算と
tanh だけなので、NumPy で書ける。学習に使う環境（walk_env.py）も、実験場の
方策モード（policy_mode.py）も、このファイルの observe() で観測を作る。
"""

import math
from pathlib import Path

import numpy as np

from .quad import Trot, pd_torque, stand_pose

KP, KD = 100.0, 1.0  # 方策が決めた目標角度へ関節を近づける PD 制御のゲイン
ACTION_SCALE = 0.5  # 行動 1.0 が、立った姿勢から何 rad のずれになるか
DECIMATION = 10  # 物理の 10 ステップ（0.02 秒）ごとに、方策を 1 回呼ぶ
STAND = stand_pose()  # 立った姿勢の関節角度（第4章）
CLOCK = Trot()  # 歩くリズムの手本（第4章のトロット：周期 0.35 秒）
OBS_SIZE = 46  # 観測の数
# 著者が学習させた方策（リポジトリに入っている）
AUTHOR_POLICY = Path(__file__).resolve().parent / "policies" / "go2_walk.npz"


def observe(d, cmd, action):
    """方策に渡す観測（46 個の数）を作る。

    cmd は指令（前へ進む速さ [m/s]、回る速さ [rad/s]）、action は前回の行動。
    値の大きさが、だいたい -1〜1 の範囲になるように係数をかけてある。
    """
    R = d.xmat[1].reshape(3, 3)  # 胴体の向き
    phase = 2 * math.pi * (d.time / CLOCK.period % 1.0)
    return np.concatenate([
        d.qvel[3:6] * 0.25,  # 胴体の回る速さ（胴体から見た値）[rad/s]
        -R[2],  # 胴体から見た「真下」の向き。傾くと前後・左右の成分が出る
        np.multiply(cmd, (2.0, 0.5)),  # 指令
        d.qpos[7:19] - STAND,  # 関節角度（立った姿勢からのずれ）[rad]
        d.qvel[6:18] * 0.05,  # 関節の速さ [rad/s]
        action,  # 前回の行動
        (math.sin(phase), math.cos(phase)),  # 歩くリズムの時計
    ]).astype(np.float32)


def joint_torque(d, action):
    """行動から、関節に加えるトルクを決める。"""
    return pd_torque(d, STAND + ACTION_SCALE * action, KP, KD)


def wants_ground(t):
    """時刻 t [s] に、手本のトロットでは足が地面についているはずか（4 本分）。"""
    return np.array([(t / CLOCK.period + p) % 1.0 < CLOCK.duty
                     for p in CLOCK.phase])


class Policy:
    """学習した方策。重みを読み込み、NumPy で計算する。"""

    def __init__(self, weights=AUTHOR_POLICY):
        if isinstance(weights, (str, Path)):  # ファイル名なら読み込む
            weights = np.load(weights)
        n = len(weights) // 2
        self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(n)]

    def __call__(self, obs):
        x = obs
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:  # 最後の層以外は tanh を通す
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)  # 行動は -1〜1 の範囲

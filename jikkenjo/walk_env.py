"""第5章：Go2 を Gymnasium の環境にして、強化学習で歩き方を学ばせる。

    観測：policy.observe() の 46 個の数
    行動：12 個の関節の目標角度（立った姿勢からのずれ。-1〜1 を ±0.5 rad に直す）
    報酬：reward_terms() の各項の合計

使うには uv sync --extra rl で gymnasium などを入れておく。
"""

import gymnasium as gym
import mujoco
import numpy as np

from .policy import (DECIMATION, OBS_SIZE, STAND, joint_torque, observe,
                     wants_ground)
from .quad import fallen, load_go2, touching

EPISODE = 1000  # 1 回の挑戦（エピソード）の長さ：1000 × 0.02 秒 = 20 秒
CMD_EVERY = 250  # 5 秒ごとに指令を変える
PUSH_EVERY = 400  # 8 秒ごとに押す
REWARDS = ("speed", "rhythm", "swing")  # 本文で試す 3 つの報酬


def reward_terms(m, d, cmd, action, last, kind):
    """報酬の各項を辞書で返す。kind は REWARDS のどれか。"""
    R = d.xmat[1].reshape(3, 3)
    v = R.T @ d.qvel[0:3]  # 胴体から見た速度（前、左、上）[m/s]
    w = d.qvel[3:6]  # 胴体から見た回る速さ [rad/s]
    terms = {
        # 指令どおりの速さで進むと 1.5、ずれるほど 0 に近づく（横すべりもずれ）
        "speed": 1.5 * np.exp(-((v[0] - cmd[0]) ** 2 + v[1] ** 2) / 0.25),
        "turn": 0.5 * np.exp(-(w[2] - cmd[1]) ** 2 / 0.25),
        "bounce": -2.0 * v[2] ** 2,  # 上下に弾む
        "wobble": -0.05 * (w[0] ** 2 + w[1] ** 2),  # 前後・左右に揺れる
        "tilt": -1.0 * (R[2, 0] ** 2 + R[2, 1] ** 2),  # 傾く
        "torque": -2e-5 * np.sum(d.ctrl ** 2),  # 大きなトルクを使う
        "jerk": -0.01 * np.sum((action - last) ** 2),  # 行動を急に変える
    }
    if kind != "speed":
        want, touch = wants_ground(d.time), touching(m, d)
        if not np.any(np.abs(cmd) > 0.05):  # 止まれの指令：4 本とも地面に
            terms["rhythm"] = float(touch.all())
        elif kind == "rhythm":  # 支持期に地面についていれば加点
            terms["rhythm"] = float(np.mean(want & touch))
        else:  # さらに、遊脚期に地面についていれば減点、浮いていれば加点
            terms["rhythm"] = float(np.mean(np.where(want, touch, 1 - 2 * touch)))
    return terms


class WalkEnv(gym.Env):
    """指令どおりの速さと向きで歩くことを学ぶ環境。"""

    def __init__(self, reward="swing", cmd=None, push=True, seed=None):
        self.kind = reward  # 使う報酬（REWARDS のどれか）
        self.fixed_cmd = cmd  # 指令を固定するとき（評価用）
        self.push = push  # 学習中に押すか
        self.m, self.d = load_go2()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.rng = np.random.default_rng(seed)

    def sample_cmd(self):
        """指令を決める：10 回に 1 回は止まれ、それ以外は実験場と同じ範囲で乱数。"""
        if self.fixed_cmd is not None:
            return np.array(self.fixed_cmd, dtype=float)
        if self.rng.random() < 0.1:
            return np.zeros(2)
        return np.array([self.rng.uniform(-0.3, 0.6), self.rng.uniform(-1.2, 1.2)])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        # 毎回少し違う姿勢から始める。足が床にめり込まないよう、少し上から落とす
        self.d.qpos[7:19] = STAND + self.rng.uniform(-0.1, 0.1, 12)
        self.d.qpos[2] = 0.30
        mujoco.mj_forward(self.m, self.d)
        self.cmd = self.sample_cmd()
        self.action = np.zeros(12)
        self.steps = 0
        return observe(self.d, self.cmd, self.action), {}

    def step(self, action):
        last, self.action = self.action, np.clip(action, -1.0, 1.0)
        for _ in range(DECIMATION):  # 0.02 秒のあいだ、同じ行動を続ける
            self.d.ctrl[:] = joint_torque(self.d, self.action)
            mujoco.mj_step(self.m, self.d)
        self.steps += 1
        terms = reward_terms(self.m, self.d, self.cmd, self.action, last, self.kind)
        reward = sum(terms.values()) * 0.02  # 1 秒あたりの点数に時間をかける
        if self.push and self.steps % PUSH_EVERY == 0:  # 横から押されても歩けるように
            self.d.qvel[0:2] += self.rng.uniform(-1.0, 1.0, 2)
        if self.steps % CMD_EVERY == 0:
            self.cmd = self.sample_cmd()
        terminated = bool(fallen(self.d))  # 転んだら、その回はおしまい
        truncated = self.steps >= EPISODE  # 20 秒たっても、おしまい
        obs = observe(self.d, self.cmd, self.action)
        return obs, float(reward), terminated, truncated, terms


def export_policy(model):
    """Stable-Baselines3 の PPO から、行動を決める部分の重みを取り出す（Policy 用）。"""
    net = model.policy
    layers = [net.mlp_extractor.policy_net[0], net.mlp_extractor.policy_net[2],
              net.action_net]
    weights = {}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().numpy().copy()
        weights[f"b{i}"] = layer.bias.detach().numpy().copy()
    return weights

"""実験場の「モード」：ロボットをどう動かすかを決める部品。

各章で Mode を継承したクラスを作り、実験場に機能を足していく。
  第2章  JointMode（関節を PD 制御で狙った角度に止める）
  第3章  ArmMode（指先を逆運動学で動かし、物をつかんで置く）
  第4章  四足ロボットを手書きの歩容で歩かせる
  第5章  学習した方策で歩かせる
"""

import mujoco


class Mode:
    """何もしないモード（物理の動きを見るだけ）。これを継承して使う。"""

    name = "見るだけ"
    help = ""  # 画面に出すキー操作の説明（ASCII のみ。ビューアは日本語を表示できない）

    def reset(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        """シーンを最初の状態に戻した直後に呼ばれる。"""

    def control(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        """物理計算の1ステップごとに呼ばれる。ここで d.ctrl を決める。"""

    def on_key(self, key: int) -> bool:
        """実験場の共通キー以外が押されたときに呼ばれる。処理したら True を返す。"""
        return False

    def status(self, m: mujoco.MjModel, d: mujoco.MjData) -> str:
        """画面の左上に出す1行の状態表示（ASCII のみ）。"""
        return ""

    def close(self) -> None:
        """ビューアを閉じたときに呼ばれる。記録の保存などに使う。"""

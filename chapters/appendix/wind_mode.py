"""付録C　自分のモードを作る例。箱に横から風を当て、← → で風の強さを変える。"""

from jikkenjo import keys
from jikkenjo.app import Lab
from jikkenjo.mode import Mode
from jikkenjo.scene import load_model


class WindMode(Mode):
    name = "風モード"
    help = "Left/Right: wind"  # ビューアに出す説明（ASCII のみ）
    track = "box"  # カメラで箱を追いかける

    def reset(self, m, d):
        self.wind = 0.0  # 箱を x 方向に押す力 [N]
        self.box = m.body("box").id

    def control(self, m, d):
        d.xfrc_applied[self.box, 0] = self.wind  # 箱に外から力を加える

    def on_key(self, key):
        if key in (keys.LEFT, keys.RIGHT):
            self.wind += 2.0 if key == keys.RIGHT else -2.0
            print(f"風の強さ: {self.wind:+.0f} N")
            return True
        return False

    def status(self, m, d):
        return f"wind {self.wind:+.0f} N  box x {d.body('box').xpos[0]:+.2f} m"


Lab(load_model("box_drop.xml"), WindMode(), name="wind").run()

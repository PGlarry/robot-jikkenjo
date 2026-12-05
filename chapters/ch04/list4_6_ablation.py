"""リスト4-6　歩き方の工夫を 1 つずつ外して、何が起きるかを確かめる。"""

from walk import walk

from jikkenjo.quad import Trot


class StraightSwing(Trot):
    """遊脚期に、一定の速さでまっすぐ前へ戻す（着地の瞬間も前へ動いている）。"""

    def swing(self, u):
        _, up = super().swing(u)
        return u, up


cases = [
    ("完成版", {}),
    ("足を上げない", {"gait": Trot(lift=0.0)}),
    ("体重を支えるトルクなし", {"support": False}),
    ("一定の速さで振り出す", {"gait": StraightSwing()}),
    ("関節の減衰 kd を 5 に", {"kd": 5.0}),
]
print("指令は前へ 0.3 m/s。8 秒歩かせた結果:")
for name, options in cases:
    r = walk(**options)
    if r["fell"]:
        print(f"  {name}: {r['time']:.1f} 秒で転倒")
        continue
    print(f"  {name}: 速さ {r['speed']:.2f} m/s、高さ {r['height'] * 100:.1f} cm、"
          f"足先のすべり {r['slip'] * 100:.1f} cm/s")

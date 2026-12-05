"""リスト5-4　学習した方策で、いろいろな指令を出して歩かせてみる。"""

import sys

from walk_policy import walk_policy

from jikkenjo.policy import AUTHOR_POLICY, Policy, wants_ground

# 方策のファイルを指定して実行できる。指定しなければ著者の方策を使う
weights = sys.argv[1] if len(sys.argv) > 1 else AUTHOR_POLICY
print("使う方策:", weights)
policy = Policy(weights)

for vx, wz in [(0.0, 0.0), (0.3, 0.0), (0.5, 0.0), (-0.2, 0.0), (0.0, 1.0)]:
    r = walk_policy(policy, vx=vx, wz=wz, seconds=8)
    if r["fell"]:
        print(f"指令 {vx:+.1f} m/s、{wz:+.1f} rad/s: 転倒")
        continue
    # 足が地面についているかどうかが、手本のトロットと合っていた割合
    match = (r["touches"] == [wants_ground(t) for t in r["times"]]).mean()
    print(f"指令 {vx:+.1f} m/s、{wz:+.1f} rad/s: 速さ {r['speed']:+.2f} m/s、"
          f"回った速さ {r['turned'] / 8:+3.0f} 度/秒、リズムの一致 {match:.0%}")

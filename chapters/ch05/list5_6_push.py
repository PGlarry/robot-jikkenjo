"""リスト5-6　第4章と同じ条件で押して、手書きの歩き方と転倒の回数を比べる。"""

import csv
import sys

from walk_policy import walk_policy

from jikkenjo.plot import output_dir
from jikkenjo.policy import AUTHOR_POLICY, Policy

# リスト 5-4 と同じく、方策のファイルを指定して実行できる
weights = sys.argv[1] if len(sys.argv) > 1 else AUTHOR_POLICY
print("使う方策:", weights)
policy = Policy(weights)
# 第4章のリスト4-8が保存した結果を読む
with open(output_dir("ch04") / "push_test.csv", encoding="utf-8") as f:
    hand = list(csv.DictReader(f))

rows = []
for speed in [0.5, 1.0, 1.5, 2.0]:  # 押す強さ [m/s]。第4章より強い 2.0 も試す
    results = []
    for trial in range(5):  # 押すタイミングを 0.07 秒ずつずらして 5 回
        r = walk_policy(policy, vx=0.3, seconds=6, push=(2.0 + 0.07 * trial, speed))
        results.append(r)
        rows.append({"push": speed, "trial": trial, "fell": r["fell"],
                     "max_tilt": round(r["max_tilt"], 1)})
    falls = sum(r["fell"] for r in results)
    tilts = [r["max_tilt"] for r in results if not r["fell"]]
    worst = f"（立ち直ったときの最大の傾き {max(tilts):.0f} 度）" if tilts else ""
    old = [h["fell"] == "True" for h in hand if float(h["push"]) == speed]
    old = f"{sum(old)}/5 回" if old else "試していない"
    print(f"{speed} m/s で押す: 転倒 {falls}/5 回{worst}、第4章 {old}")

path = output_dir("ch05") / "push_test.csv"
with open(path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("記録しました:", path)

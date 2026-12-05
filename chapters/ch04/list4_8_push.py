"""リスト4-8　歩いている途中で横から押す。強さとタイミングを変えて、転倒を記録する。"""

import csv

from walk import walk

from jikkenjo.plot import output_dir

rows = []
for speed in [0.5, 1.0, 1.5]:  # 押す強さ：胴体に加える横向きの速さ [m/s]
    results = []
    # 押すタイミングを 0.07 秒ずつずらして 5 回（歩く周期のあちこちで押す）
    for trial in range(5):
        r = walk(vx=0.3, seconds=6, push=(2.0 + 0.07 * trial, speed))
        results.append(r)
        rows.append({"push": speed, "trial": trial, "fell": r["fell"],
                     "max_tilt": round(r["max_tilt"], 1)})
    falls = sum(r["fell"] for r in results)
    tilts = [r["max_tilt"] for r in results if not r["fell"]]
    worst = f"、立ち直ったときの最大の傾き {max(tilts):.0f} 度" if tilts else ""
    print(f"{speed} m/s で押す: 転倒 {falls}/5 回{worst}")

path = output_dir("ch04") / "push_test.csv"  # 第5章で、学習した歩き方と比べる
with open(path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("記録しました:", path)

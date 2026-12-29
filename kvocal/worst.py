"""k_listen 결과에서 문제가 큰 구절을 곡마다 고르게 골라 표로 쓴다.

    python3 worst.py 결과폴더 표.md [개수]

고르는 기준은 받아쓰기에서 틀린 정도, 연음·받침 틀림, 말 가운데 끊김, 악보의 글자 수 어긋남이다.
자동 받아쓰기의 실수도 섞이므로 최종 판단은 귀로 한다.
"""
import json
import os
import re
import sys

from test01 import SONGS

j = lambda q: ", ".join(q) or "-"


def weight(r):
    return ((100 - r["right"]) / 12 + 2 * len(r["liaison"]) + len(r["coda"]) + 3 * sum(c["inside_word"] for c in r["cuts"])
            + len(r["cuts"]) + 1.5 * len(r["short"]) + 1.5 * bool(r["note_diff"]) + .5 * len(r["score_split"])
            + .3 * (len(r["score_weak"]) + len(r["score_strong_josa"])) + (r["tail"] < .6))


def main(src, out, n=20):
    rows = []
    for song, k in SONGS.items():
        seen = {}
        for r in json.load(open(f"{src}/{k}.json"))["rows"]:
            r["note_diff"] = "score_sec" not in r           # 악보의 음표 수가 글자 수와 달랐던 줄
            r = {"score_split": [], "score_weak": [], "score_strong_josa": [], **r}
            if "자막" in r["heard"] or not re.search("[가-힣]", r["heard"]):
                continue                                         # 받아쓰기 프로그램이 못 듣고 지어낸 줄은 근거로 쓰지 않는다
            if re.search(r"\d", r["heard"]):
                r["liaison"], r["coda"] = [], []                 # "십"을 "10"으로 적은 것은 틀린 발음이 아니다
            r["song"], r["w"] = song, weight(r)
            if r["line"] not in seen or r["w"] > seen[r["line"]]["w"]:
                seen[r["line"]] = r
        rows.append(sorted(seen.values(), key=lambda r: -r["w"]))
    pick = [r for q in rows for r in q[:3]]
    pick += sorted((r for q in rows for r in q[3:]), key=lambda r: -r["w"])[:n - len(pick)]
    t = ["# 문제 구절 20개 분석", "",
         "불합격 6곡의 실제 보컬을 글자마다 재서 골랐습니다. '들린 말'은 자동 받아쓰기라서 기계가 잘못 들은 것도 섞여 있습니다.", "",
         "| 곡 (시각) | 가사 | 표준 발음 | 들린 말 | 연음 틀림 | 받침 틀림 | 음절 길이(초) | 줄 끝(초) | 끊긴 곳 | 강박에 놓인 조사·어미 | 여린 자리에서 시작한 낱말 | 음표 수가 글자 수와 다름 |",
         "|" + "---|" * 12]
    for r in sorted(pick, key=lambda r: -r["w"]):
        cut = [c["at"] + ("(낱말 안)" if c["inside_word"] else "") for c in r["cuts"]]
        s = r["time"][0]
        t.append(f"| {r['song']} ({int(s // 60)}:{int(s % 60):02d}) | {r['line']} | {r['sound']} | {r['heard']} | "
                 f"{j([str(q) for q in r['liaison']])} | {j([str(q) for q in r['coda']])} | {min(r['sung']):.2f}~{max(r['sung']):.2f} | {r['tail']:.2f} | "
                 f"{j(cut)} | {j(r['score_strong_josa'])} | {j(r['score_weak'])} | {'예' if r['note_diff'] else '-'} |")
    open(out, "w").write("\n".join(t) + "\n")
    return pick


if __name__ == "__main__":
    p = main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:4]))
    print(len(p), "개")

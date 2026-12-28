"""TEST 01: 불합격곡의 문제 구절 20개로 K-LYRIC과 K-SCORE를 검사한다(CPU만 사용).

    python3 test01.py <Flash 결과 json 폴더> <결과 폴더>

곡 이름과 결과 파일은 SONGS에 적는다. 정답 발음(test01_lines.json)은 표준 발음법을 보고 손으로 적은 것이다.
음표 길이는 K-SCORE와 따로, 써 낸 ABC와 MIDI를 다시 읽어서 센다.
"""
import json
import os
import re
import sys

import k_lyric
import k_score as K

SONGS = {"돌담에 기대어": "02_2", "내 삶의 한 페이지": "05_2", "그대라는 계절": "06_3", "낙엽이 묻는 말": "08_2",
         "나의 가장 좋은 내일": "09_1", "그대에게 닿는 날": "10_2"}


def read_midi(path):
    """MIDI를 읽어 [(시작틱, 길이틱, 음)]과 가사를 돌려준다."""
    b, i, t, on, notes, text, run = open(path, "rb").read()[22:], 0, 0, {}, [], [], 0
    while i < len(b):
        v = 0
        while True:
            v = v << 7 | b[i] & 127
            i += 1
            if not b[i - 1] & 128:
                break
        t += v
        run = b[i]
        if run == 0xFF:
            kind, n = b[i + 1], b[i + 2]
            if kind == 5:
                text.append(b[i + 3:i + 3 + n].decode())
            i += 3 + n
        else:
            p = b[i + 1]
            if run == 0x90:
                on[p] = t
            else:
                notes.append((on[p], t - on.pop(p), p))
            i += 3
    return sorted(notes), text


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    gold = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test01_lines.json")))
    done, rows, err = {}, [], dict(pron=0, length=0, lyric=0, rest=0)
    for song, n in SONGS.items():
        j = json.load(open(f"{src}/{n}.json"))
        old = K.parse(j["score"])
        new, log = K.fix(j["score"], j["job"]["lyrics"])
        q = K.parse(new)                                     # 마디 길이가 틀리면 여기서 멈춘다
        want = [x for l in log for x in l["after"]]
        bpm = K.tempo(new)
        err["length"] += sum(a != b for a, b in zip(q["notes"], want)) + abs(len(q["notes"]) - len(want))
        err["length"] += sum(a[0] + a[1] > b[0] for a, b in zip(q["notes"], q["notes"][1:]))
        err["length"] += (q["bars"], q["chords"], q["secs"]) != (old["bars"], old["chords"], old["secs"])
        sung = [s["char"] for l in log for s in l["lyric"]["syllables"]]
        err["lyric"] += "".join(sung) != "".join(re.findall("[가-힣]", " ".join(K.lyric_lines(j["job"]["lyrics"]))))
        err["lyric"] += len(sung) != len(q["notes"])
        mid = f"{dst}/{song}_고친악보.mid"
        K.midi(q["notes"], sung, bpm, mid)
        m, text = read_midi(mid)
        err["length"] += m != sorted((a * 60, d * 60, p) for a, d, p in q["notes"])
        err["lyric"] += text != sung
        open(f"{dst}/{song}_고친악보.abc", "w").write(new)
        done[song] = (log, bpm)
    tot = {"전": {}, "후": {}}
    for song, line, g in gold:
        log, bpm = done[song]
        x = next(q for q in log if q["line"] == line)
        L = k_lyric.pronounce(line)
        err["pron"] += L["sound"] != g
        a, b = (K.audit(L, x[k], bpm) for k in ("before", "after"))
        err["rest"] += len(b["split"])
        rows.append(dict(song=song, line=line, sound=L["sound"], expected=g, before=a, after=b,
                         notes_before=x["before"], notes_after=x["after"], bpm=bpm))
        for k, r in (("전", a), ("후", b)):
            for f, v in r.items():
                tot[k][f] = tot[k].get(f, 0) + (int(v != 0) if f == "note_diff" else len(v))
    every = {"전": {}, "후": {}}
    for log, bpm in done.values():
        for x in log:
            for k, s in (("전", "before"), ("후", "after")):
                for f, v in K.audit(x["lyric"], x[s], bpm).items():
                    every[k][f] = every[k].get(f, 0) + (int(v != 0) if f == "note_diff" else len(v))
    r = dict(errors=err, twenty=tot, all_lines=every, n_lines=sum(len(l) for l, _ in done.values()), rows=rows)
    json.dump(r, open(f"{dst}/TEST01_결과.json", "w"), ensure_ascii=False, indent=1)
    return r


if __name__ == "__main__":
    r = main(*sys.argv[1:3])
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, ensure_ascii=False, indent=1))
    sys.exit(any(r["errors"].values()))

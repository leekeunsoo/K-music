"""MIDI와 한글 가사를 음절마다 맞춰 가창 악보로 바꾼다.

    python3 midi_score.py 노래.mid 악보.json --lyrics 가사.txt     맞지 않으면 몇 마디 몇 박인지 알리고 멈춘다
    python3 midi_score.py --example 예시폴더                       형식 예시(예시.mid, 예시_가사.txt)를 만든다

약속은 MIDI_형식.md에 있다. 음표 하나에 한글 한 글자, 앞 글자를 끄는 음표는 '-'.
"""
import argparse
import bisect
import json
import os
import re
import struct

import score as S

HOLD = {"-", "+", "~", "ー", "—", "–"}
NAMES = ("vocal", "보컬", "노래", "가창", "melody vox", "vox")
REST = .25                                          # 가사 파일이 없을 때 이보다 긴 쉼에서 줄을 나눈다
hangul = lambda s: [c for c in s if "가" <= c <= "힣"]


def read(path):
    """트랙마다 이름, 음표(시작 틱, 끝 틱, 음높이, 세기), 가사(틱, 글). 빠르기와 박자표는 곡 전체의 것."""
    d = open(path, "rb").read()
    if d[:4] != b"MThd":
        raise ValueError("MIDI 파일이 아닙니다")
    div = struct.unpack(">H", d[12:14])[0]
    if div & 0x8000 or not div:
        raise ValueError("박자 기준(PPQ) MIDI로 저장해 주세요")
    i, tracks, tempo, sig = 8 + struct.unpack(">I", d[4:8])[0], [], {}, {}
    while i + 8 <= len(d):
        kind, n = d[i:i + 4], struct.unpack(">I", d[i + 4:i + 8])[0]
        j, i = i + 8, i + 8 + n
        if kind != b"MTrk":
            continue
        end, t, st, on = min(i, len(d)), 0, 0, {}
        tr = dict(name="", notes=[], lyrics=[], drum=False)

        def var(j):
            v = 0
            while True:
                v = v << 7 | d[j] & 127; j += 1
                if not d[j - 1] & 128:
                    return v, j
        while j < end:
            q, j = var(j); t += q
            if d[j] & 128:
                st = d[j]; j += 1
            if st == 255:
                m = d[j]; n, j = var(j + 1); b = d[j:j + n]; j += n
                if m == 0x51:
                    tempo[t] = int.from_bytes(b, "big")
                elif m == 0x58:
                    sig[t] = (b[0], 2 ** b[1])
                elif m in (1, 3, 5):
                    for c in ("utf-8", "cp949", "latin-1"):
                        try:
                            s = b.decode(c); break
                        except UnicodeDecodeError:
                            pass
                    if m == 3:
                        tr["name"] = tr["name"] or s.strip()
                    else:
                        tr["lyrics"].append((t, s, m))
            elif st in (240, 247):
                n, j = var(j); j += n
            else:
                h = st >> 4
                if h in (8, 9):
                    a, v = d[j], d[j + 1] if h == 9 else 0
                    if (st & 15, a) in on:
                        t0, v0 = on.pop((st & 15, a)); tr["notes"].append((t0, t, a, v0))
                    if v:
                        on[st & 15, a] = (t, v); tr["drum"] |= st & 15 == 9
                j += 1 if h in (12, 13) else 2
        tr["notes"].sort()
        if any(x[2] == 5 for x in tr["lyrics"]):                # 가사 표시가 있으면 일반 글 표시는 버린다
            tr["lyrics"] = [x for x in tr["lyrics"] if x[2] == 5]
        tracks.append(tr)
    return dict(div=div, tracks=tracks, tempo=sorted({0: 500000, **tempo}.items()), sig=sorted({0: (4, 4), **sig}.items()))


def clock(m):
    """틱을 초로, 틱을 '몇 마디 몇 박'으로 바꾸는 함수 둘."""
    at, sec = [m["tempo"][0][0]], [0.]
    for (a, us), (b, _) in zip(m["tempo"], m["tempo"][1:]):
        at.append(b); sec.append(sec[-1] + (b - a) * us / 1e6 / m["div"])

    def seconds(t):
        k = bisect.bisect_right(at, t) - 1
        return sec[k] + (t - at[k]) * m["tempo"][k][1] / 1e6 / m["div"]

    def where(t):
        bar, sig = 1, m["sig"]
        for k, (a, (n, u)) in enumerate(sig):
            beat = m["div"] * 4 / u
            z = sig[k + 1][0] if k + 1 < len(sig) else None
            if z is None or t < z:
                b = (t - a) / beat
                return f"{bar + int(b // n)}마디 {b % n + 1:.4g}박"
            bar += round((z - a) / beat / n)
    return seconds, where


def pick(m, name=None):
    """노래 트랙을 고른다. 이름, 가사가 든 트랙, 하나뿐인 트랙 순서로 본다."""
    t = [x for x in m["tracks"] if x["notes"] and not x["drum"]]
    for f in ([lambda x: x["name"] == name] if name else
              [lambda x: x["name"].lower().startswith(NAMES), lambda x: any(hangul(s) for _, s, _ in x["lyrics"]), lambda x: True]):
        k = [x for x in t if f(x)]
        if len(k) == 1:
            return k[0]
        if k:
            break
    raise ValueError("노래 트랙을 고를 수 없습니다. 트랙 이름을 Vocal로 하나만 두세요. 있는 트랙: " + ", ".join(x["name"] or "(이름 없음)" for x in t))


def labels(tr, m, where, text):
    """음표마다 붙는 글자. 글자가 없으면 None."""
    ns = tr["notes"]
    if tr["lyrics"]:
        out, near, bad = [None] * len(ns), m["div"] // 8, []
        for t, s, _ in tr["lyrics"]:
            if not s.strip():
                continue
            k = min(range(len(ns)), key=lambda i: abs(ns[i][0] - t))
            if abs(ns[k][0] - t) > near or out[k] is not None:
                bad.append(f"{where(t)}: 가사 '{s.strip()}'에 맞는 음표가 없음")
            else:
                out[k] = s
        return out, bad
    if text is None:
        raise ValueError("MIDI에 가사가 없습니다. 음표마다 가사를 넣거나 가사 파일을 함께 주세요")
    q = [c for ln in text for c in ln if c in HOLD or "가" <= c <= "힣"]
    if len(q) != len(ns):
        return q[:len(ns)] + [None] * (len(ns) - len(q)), [f"음표는 {len(ns)}개, 가사 글자와 끄는 표시는 {len(q)}개로 다름"]
    return q, []


def convert(path, lyrics=None, track=None):
    """(악보, 알림). 고쳐야 할 것이 있으면 모두 모아 ValueError로 알린다."""
    m = read(path)
    sec, where = clock(m)
    tr = pick(m, track)
    ns = tr["notes"]
    if lyrics is not None:                                       # [Verse 1] 같은 제목 줄과 # 뒤의 메모는 가사가 아니다
        lyrics = "\n".join("" if x.lstrip("\ufeff ").startswith("[") else x.split("#")[0] for x in lyrics.splitlines())
    text = [x.strip() for x in lyrics.splitlines() if hangul(x)] if lyrics is not None else None
    lab, bad = labels(tr, m, where, text)
    tell, clean = [], []
    for k, ((a, z, p, v), s) in enumerate(zip(ns, lab)):
        if k + 1 < len(ns) and z > ns[k + 1][0]:
            if sec(z) - sec(ns[k + 1][0]) > .06 or ns[k + 1][0] <= a:
                bad.append(f"{where(a)}: 다음 음표와 겹침. 노래는 한 번에 한 음만")
            z = ns[k + 1][0]
        t = (s or "").strip().strip("/,.!?…\"'").strip()
        if s is None:
            bad.append(f"{where(a)}: 음표에 가사가 없음")
        elif t not in HOLD and (len(t) != 1 or not hangul(t)):
            bad.append(f"{where(a)}: '{s.strip()}'는 한글 한 글자가 아님")
        elif t in HOLD and not clean:
            bad.append(f"{where(a)}: 첫 음표가 끄는 표시임")
        clean.append((a, z, p, v, t, s or ""))
    if bad:
        raise ValueError("\n".join(bad))
    said = [x[4] for x in clean if x[4] not in HOLD]
    if text is None:                                            # 줄과 낱말을 MIDI에서 짐작한다
        text, cur = [], ""
        for k, x in enumerate(clean):
            if k and x[4] not in HOLD and cur and (sec(x[0]) - sec(clean[k - 1][1]) >= REST or re.search(r"[/\n\r]", clean[k - 1][5])):
                text.append(cur.strip()); cur = ""
            if x[4] not in HOLD:
                cur += x[4]
            if x[5].endswith(" "):
                cur += " "
        text.append(cur.strip())
        if not any(" " in x for x in text):
            tell.append("띄어쓰기를 알 수 없어 발음이 틀릴 수 있음. 가사 파일을 함께 주세요")
    else:
        text = ["".join(c for c in x if c not in HOLD) for x in text]
        want = hangul("".join(text))
        if want != said:
            k = next((i for i, (a, b) in enumerate(zip(want, said)) if a != b), min(len(want), len(said)))
            at = [x for x in clean if x[4] not in HOLD]
            pos = where(at[k][0]) if k < len(at) else "끝"
            raise ValueError(f"{pos}: 가사 파일은 '{''.join(want[k:k + 6]) or '(끝)'}', MIDI는 '{''.join(said[k:k + 6]) or '(끝)'}'로 다름")
    lines, i = [], 0
    for x in text:
        n, notes, loud, k = len(hangul(x)), [], [], -1
        while i < len(clean) and (k < n - 1 or clean[i][4] in HOLD):
            a, z, p, v, t, _ = clean[i]
            k += t not in HOLD
            notes.append([round(sec(a), 4), round(sec(z) - sec(a), 4), p, k, ""]); loud.append(v); i += 1
        lines.append(dict(text=x, notes=notes, loud=loud))
    mid = sorted(v for x in lines for v in x["loud"])[sum(len(x["loud"]) for x in lines) // 2]
    for x in lines:
        x["loud"] = [round(max(-5., min(5., (v - mid) / 8)), 2) for v in x["loud"]]     # 세기 8 차이를 1dB로
        for a, b in zip(x["notes"], x["notes"][1:]):              # 연주용으로 조금 짧게 끊긴 음표는 이어 부른다
            if 0 < b[0] - a[0] - a[1] < .08:
                a[1] = round(b[0] - a[0], 4)
    sc = {"lines": lines}
    bad = S.check(sc)
    if bad:
        raise ValueError("\n".join(bad))
    p = [n[2] for x in lines for n in x["notes"]]
    end = lines[-1]["notes"][-1]
    info = dict(트랙=tr["name"], 빠르기=[round(6e7 / u, 2) for _, u in m["tempo"]],
                박자=[f"{a}/{b}" for _, (a, b) in m["sig"]], 소절=len(lines), 글자=len(said), 음표=len(p), 음역=[min(p), max(p)],
                노래구간=[round(lines[0]["notes"][0][0], 2), round(end[0] + end[1], 2)], 알림=tell)
    return sc, info


def write(path, lines, bpm, div=480, name="Vocal"):
    """형식 예시와 시험에 쓰는 MIDI. lines: [(쉼 박, [(박, 음, 글자, 세기)...])...]"""
    def var(n):
        b = [n & 127]
        while n := n >> 7:
            b.append(n & 127 | 128)
        return bytes(reversed(b))
    meta = lambda k, b: bytes([255, k]) + var(len(b)) + b
    ev, t = [(0, 0, meta(3, name.encode()))], 0
    for rest, ns in lines:
        t += round(rest * div)
        for d, p, s, v in ns:
            z = t + round(d * div)
            ev += [(t, 1, meta(5, s.encode())), (t, 2, bytes([0x90, p, v])), (z, 0, bytes([0x80, p, 0]))]
            t = z
    def track(ev):
        b, last = b"", 0
        for t, _, x in sorted(ev, key=lambda e: e[:2]):
            b += var(t - last) + x; last = t
        b += var(0) + meta(0x2F, b"")
        return b"MTrk" + struct.pack(">I", len(b)) + b
    head = [(0, 0, meta(0x51, round(6e7 / bpm).to_bytes(3, "big"))), (0, 0, meta(0x58, bytes([4, 2, 24, 8])))]
    open(path, "wb").write(b"MThd" + struct.pack(">IHHH", 6, 1, 2, div) + track(head) + track(ev))


EXAMPLE = ["바람 부는 언덕에", "꽃잎이 날리네"]
EXAMPLE_NOTES = [(4, [(.5, 55, "바", 80), (1, 57, "람", 88), (.5, 60, "부", 76), (.5, 60, "는", 76), (.5, 57, "언", 80), (.5, 55, "덕", 80), (1, 57, "에", 84), (.5, 55, "-", 72)]),
                 (1, [(1, 60, "꽃", 96), (.5, 62, "잎", 84), (.5, 60, "이", 80), (.5, 57, "날", 84), (.5, 55, "리", 76), (2, 55, "네", 80)])]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("midi", nargs="?"); p.add_argument("out", nargs="?")
    p.add_argument("--lyrics"); p.add_argument("--track"); p.add_argument("--example")
    a = p.parse_args()
    if a.example:
        os.makedirs(a.example, exist_ok=True)
        write(os.path.join(a.example, "예시.mid"), EXAMPLE_NOTES, 76)
        open(os.path.join(a.example, "예시_가사.txt"), "w", encoding="utf-8").write("\n".join(EXAMPLE) + "\n")
    else:
        if not a.midi or not a.out:
            p.error("MIDI와 만들 악보의 이름을 적어 주세요")
        try:
            sc, info = convert(a.midi, open(a.lyrics, encoding="utf-8-sig").read() if a.lyrics else None, a.track)
        except ValueError as e:
            raise SystemExit(f"고쳐야 할 곳이 있습니다\n{e}")
        json.dump(sc, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(info, ensure_ascii=False, indent=1))

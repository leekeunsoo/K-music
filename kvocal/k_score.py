"""K-SCORE: 엔진이 쓴 악보의 가락과 화음은 두고, 가사의 말 리듬에 맞게 보컬 음표의 길이와 자리를 다시 정한다.

    python3 k_score.py 원래악보.json 고친악보.json [smooth|speech]   # json은 job.lyrics와 score를 담은 Flash 결과

원칙
- 한 글자에 한 음표. 모자란 음은 나누고 남는 음은 합친다.
- 낱말 첫 글자는 센박이나 반 박 앞에, 조사는 여린 박에 둔다.
- 받침이 있는 글자와 낱말 끝, 줄 끝은 길게 잡는다. 최소 길이(초)를 둔다.
- 낱말 가운데와 K-LYRIC이 이으라고 한 자리에서는 쉬지 않는다.
단위는 32분음표(32가 한 마디, 4/4 박자만 지원).
"""
import json
import math
import re
import struct
import sys

import k_lyric

BAR = 32
BASE = dict(zip("CDEFGAB", (60, 62, 64, 65, 67, 69, 71)))
MAJ = {k: i - 7 for i, k in enumerate("Cb Gb Db Ab Eb Bb F C G D A E B F# C#".split())}
MIN = {k: i - 7 for i, k in enumerate("Ab Eb Bb F C G D A E B F# C# G# D# A#".split())}
TOK = re.compile(r'"([^"]*)"|([\^_=]*)([A-Ga-gzZ])([,\']*)(\d*)(/?\d*)(-?)')


def keysig(abc):
    k = re.search(r"^K:\s*(\S+)", abc, re.M).group(1)
    n = MIN[k[:-1]] if k.endswith("m") else MAJ[k]
    return {c: 1 for c in "FCGDAEB"[:n]} if n >= 0 else {c: -1 for c in "BEADGCF"[:-n]}


def unit(abc):
    return BAR // int(re.search(r"^L:1/(\d+)", abc, re.M).group(1))


def tempo(abc):
    return float(re.search(r"^Q:.*?(\d+)\s*$", abc, re.M).group(1))


def parse(abc):
    """보컬 음표 [시작, 길이, 음높이], 화음 [자리, 이름], 부분 이름 [자리, 이름]과 마디 수."""
    if not re.search(r"^M:4/4", abc, re.M):
        raise ValueError("4/4 박자 악보만 고칠 수 있다")
    sig, U = keysig(abc), unit(abc)
    notes, chords, secs, bar, voice, tie = [], [], [], 0, None, False
    for l in abc.split("K:", 1)[1].split("\n")[1:]:
        if l.startswith("%"):
            secs.append((bar * BAR, l[1:].strip()))
        elif l.startswith("V:"):
            voice = l[2:].split()[0]
        elif voice == "Vocal" and l.strip():
            for b in l.strip().rstrip("|").split("|"):
                pos, acc = 0, {}
                for m in TOK.finditer(b):
                    ch, x, n, o, d, sl, t = m.groups()
                    if ch is not None:
                        chords.append((bar * BAR + pos, ch))
                        continue
                    ln = (int(d) if d else 1) * U
                    if sl:
                        ln //= int(sl[1:] or 2)
                    if n == "Z":
                        bar += (int(d) if d else 1) - 1
                        pos = BAR
                        continue
                    if n != "z":
                        N = n.upper()
                        if x:
                            acc[N] = x.count("^") - x.count("_")
                        p = BASE[N] + 12 * n.islower() + 12 * (o.count("'") - o.count(",")) + acc.get(N, sig.get(N, 0))
                        if tie and notes[-1][2] == p:
                            notes[-1][1] += ln
                        else:
                            notes.append([bar * BAR + pos, ln, p])
                        tie = bool(t)
                    pos += ln
                if pos != BAR:
                    raise ValueError(f"{bar + 1}번째 마디 길이가 {pos}/{BAR}")
                bar += 1
    return dict(notes=notes, chords=chords, secs=secs, bars=bar)


def lyric_lines(text):
    return [l.strip() for l in text.split("\n") if l.strip() and not l.strip().startswith("[")]


def assign(notes, counts):
    """줄마다 이어진 음표 묶음을 나눠 준다. 쉼표에서 나누는 것과 글자 수가 맞는 것을 좋게 본다."""
    n, INF = len(notes), 1e9
    rest = [True] + [notes[i][0] > notes[i - 1][0] + notes[i - 1][1] for i in range(1, n)] + [True]
    D = [[INF] * (n + 1) for _ in range(len(counts) + 1)]
    B = [[0] * (n + 1) for _ in D]
    D[0][0] = 0
    for i, c in enumerate(counts):
        for a in range(n):
            if D[i][a] >= INF:
                continue
            for b in range(a + 1, min(n, a + c + 9) + 1):
                cut = 0 if rest[b] else 2.5
                inner = .25 * sum(notes[j][0] - notes[j - 1][0] - notes[j - 1][1] >= 8 for j in range(a + 1, b))
                v = D[i][a] + abs(b - a - c) + cut + inner
                if v < D[i + 1][b]:
                    D[i + 1][b], B[i + 1][b] = v, a
    if D[-1][n] >= INF:
        raise ValueError("가사 줄과 악보를 맞출 수 없다")
    r, b = [], n
    for i in range(len(counts), 0, -1):
        r.append((B[i][b], b))
        b = B[i][b]
    return r[::-1]


def melody(ns, k):
    """음표 묶음의 가락을 음절 k개로. 모자라면 가장 긴 음을 나누고, 남으면 가장 짧은 음을 앞 음에 합친다."""
    x = [list(q) for q in ns]
    while len(x) < k:
        i = max(range(len(x)), key=lambda j: x[j][1] - .1 * j)
        s, d, p = x[i]
        h = max(1, d // 2)
        x[i:i + 1] = [[s, h, p], [s + h, d - h, p]]
    while len(x) > k:
        i = min(range(1, len(x)), key=lambda j: x[j][1] + (6 if j == len(x) - 1 else 0))
        x[i - 1][1] = x[i][0] + x[i][1] - x[i - 1][0]
        del x[i]
    return x


def rhythm(L, mel, end, bpm, step=2, limit=None):
    """음절마다 시작 자리를 정한다. mel은 원래 가락(시작 자리 참고), end는 마지막 음이 끝날 수 있는 자리."""
    S, N = L["syllables"], len(L["syllables"])
    sec = 60 / bpm / 8
    start, W = mel[0][0], end - mel[0][0]
    w = []
    for i, s in enumerate(S):
        v = 1 + (.35 if s["coda"] in list("ㄴㅁㅇㄹ") and s["coda"] else .25 if s["coda"] else 0) + .1 * (s["onset"] in list("ㄲㄸㅃㅆㅉㅋㅌㅍㅊ") and s["onset"] != "")
        v *= .85 if s.get("particle") and not s["word_last"] else 1
        if s["word_last"] and i < N - 1:
            v += {0: .9, 1: .35, 2: .2, 3: 0}[L["gaps"][s["word"]]]
        w.append(v)
    span = max(sum(w[:-1]), 1)
    pace = (mel[-1][0] - mel[0][0]) / span                 # 원래 악보의 빠르기를 따르되 0.2~0.45초 안에서
    u = min(max(pace, .2 / sec), .45 / sec, max(W - 8, W * .72) / span)
    mins = [max(step, math.ceil((.20 if s["coda"] else .15) / sec / step) * step) for s in S]
    if sum(mins) > W:
        mins = [step] * N
    if sum(mins) > W:
        step, mins = 1, [1] * N
    if sum(mins) > W:
        raise ValueError(f"자리가 모자란다: {L['text']}")

    def at(i, pos):
        s, b, c = S[i], pos % BAR, 0
        strong = b % 16 == 0
        if s["word_first"]:
            c -= .9 if strong else .6 if b % 8 == 0 else .45 if b % 8 == 4 else 0
            c += 1.6 * (b % 4 != 0)
        else:
            c += (1.4 if s.get("particle") else 1.1) * strong + .15 * (b % 8 == 0)
        return c + .035 * abs(pos - mel[i][0]) ** 1.15
    st = {start: (at(0, start), None)}
    T = [st]
    for i in range(1, N):
        nx = {}
        for p, (c, _) in st.items():
            for d in range(mins[i - 1], min(24, end - p - sum(mins[i:])) + 1, step):
                v = c + 2.2 * math.log2(d / (w[i - 1] * u)) ** 2 + .25 * (d not in (2, 4, 6, 8, 12, 16)) + at(i, p + d)
                if p + d not in nx or v < nx[p + d][0]:
                    nx[p + d] = (v, p)
        st = nx
        T.append(st)
    p = min(st, key=lambda q: st[q][0] + 1.5 * max(0, 8 - (end - q)) / 4)
    on = [p]
    for i in range(N - 1, 0, -1):
        p = T[i][p][1]
        on.append(p)
    on = on[::-1]
    out = [[a, b - a, m[2]] for a, b, m in zip(on, on[1:] + [end], mel)]
    # 줄 안의 쉼: 이어도 되는 자리(gap 0)에서만 짧게
    for i, s in enumerate(S[:-1]):
        if s["word_last"] and L["gaps"][s["word"]] == 0 and out[i][1] * sec >= .55 and N >= 7:
            out[i][1] -= max(step, min(4, round(.12 / sec / step) * step))
    return out


def smooth(L, mel, end, bpm, begin=None):
    """원래 리듬을 되도록 지키고, 말을 끊거나 뭉개는 곳만 고친다.

    - 어절 안과 이어야 하는 어절 사이의 쉼은 앞 글자를 늘려 메운다.
    - 받침 글자나 낱말 끝이 너무 짧으면 바로 뒤나 앞 글자에서 16분음표씩 빌린다. 빌려준 글자도 최소 길이는 지킨다.
    - 받침 있는 첫 글자가 너무 짧으면 뒤 글자와 길이를 바꾸거나, begin(앞 줄이 끝나고 숨 쉰 자리)을 넘지 않게 일찍 시작한다.
    - 줄 끝 글자는 다음 줄 숨 쉴 자리 앞까지 이어 부른다. 이미 두 박 넘게 끄는 음은 그대로 두고, 세 박까지만 늘린다.
    """
    S, sec = L["syllables"], 60 / bpm / 8
    x = [list(m) for m in mel]
    for i in range(len(x) - 1):
        hole = x[i + 1][0] - x[i][0] - x[i][1]
        free = S[i]["word_last"] and L["gaps"][S[i]["word"]] == 0
        if hole > 0 and not (free and hole * sec >= .15):
            x[i][1] += hole
    need = [(.24 if s["coda"] else .17) + (.06 if s["word_last"] else 0) for s in S]
    keep = lambda i, to: not S[i]["word_first"] or to % 4 == 0 or x[i][0] % 4      # 낱말 첫 글자를 반 박 자리에서 밀어내지 않는다
    for _ in range(3):
        for i in range(len(x) - 1):
            while x[i][1] * sec < need[i] and keep(i + 1, x[i + 1][0] + 2) and x[i + 1][0] == x[i][0] + x[i][1] and (x[i + 1][1] - 2) * sec >= max(need[i + 1], x[i][1] * sec):
                x[i][1] += 2
                x[i + 1][0] += 2
                x[i + 1][1] -= 2
        for i in range(1, len(x)):
            while x[i][1] * sec < need[i] and keep(i, x[i][0] - 2) and x[i][0] == x[i - 1][0] + x[i - 1][1] and (x[i - 1][1] - 2) * sec >= max(need[i - 1], x[i][1] * sec):
                x[i - 1][1] -= 2
                x[i][0] -= 2
                x[i][1] += 2
    if x[0][1] * sec < need[0] and S[0]["coda"]:
        if len(x) > 1 and not S[1]["coda"] and not S[1]["word_first"] and x[1][0] == x[0][0] + x[0][1] and (x[1][1] - 2) * sec >= .17:
            x[0][1] += 2                                       # 짧고 긴 두 음을 길고 짧게
            x[1][0] += 2
            x[1][1] -= 2
        elif begin is not None:
            d = 2 if x[0][0] % 4 else 4
            if x[0][0] - d >= begin:
                x[0][0] -= d
                x[0][1] += d
    if x[-1][1] < 16:
        x[-1][1] = max(x[-1][1], min(end - x[-1][0], x[-1][1] + 16, 24))
    return x


def spell(p, sig, acc):
    """음높이를 ABC 글자로. 조표와 마디 안의 임시표를 따라 필요한 때만 임시표를 붙인다."""
    best = None
    for N, b in BASE.items():
        for a in (0, 1, -1):
            q = p - b - a
            if q % 12:
                continue
            cur = acc.get(N, sig.get(N, 0))
            cost = (cur != a) * 2 + (sig.get(N, 0) != a) + abs(a) * .1
            if best is None or cost < best[0]:
                best = (cost, N, a, q // 12, cur)
    _, N, a, o, cur = best
    x = "" if cur == a else {0: "=", 1: "^", -1: "_"}[a]
    acc[N] = a
    return x + (N + "," * -o if o <= 0 else N.lower() + "'" * (o - 1))


def write(abc, notes):
    """원래 악보에서 보컬 줄의 음표만 바꿔 넣는다. 반주, 화음, 부분 이름은 그대로 둔다."""
    sig, U = keysig(abc), unit(abc)
    if any(q % U for n in notes for q in n[:2]):       # 16분음표 악보에 32분음표가 필요하면 단위를 바꾼다
        abc = refine(abc)
        U = 1
    ev = {}
    for s, d, p in notes:
        while d:
            k = min(d, BAR - s % BAR)
            ev.setdefault(s // BAR, []).append((s % BAR, k, p, d > k))
            s, d = s + k, d - k
    chords = {}
    for q, c in parse(abc)["chords"]:
        chords.setdefault(q // BAR, []).append((q % BAR, c))
    head, body = abc.split("K:", 1)
    out, bar, voice = [], 0, None
    lines = body.split("\n")
    for l in lines[1:]:
        if l.startswith("V:"):
            voice = l[2:].split()[0]
        if voice != "Vocal" or not l.strip() or l.startswith(("V:", "%")):
            out.append(l)
            continue
        nb = sum(int(re.fullmatch(r"\s*Z(\d*)\s*", b).group(1) or 1) if re.fullmatch(r"\s*Z\d*\s*", b) else 1
                 for b in l.strip().rstrip("|").split("|"))
        r = ""
        for b in range(bar, bar + nb):
            acc, pos, t = {}, 0, ""
            cuts = dict(chords.get(b, []))
            fill = []
            for s, d, p, tie in sorted(ev.get(b, [])):
                if s > pos:
                    fill.append((pos, s - pos, None, False))
                fill.append((s, d, p, tie))
                pos = s + d
            if pos < BAR:
                fill.append((pos, BAR - pos, None, False))
            for s, d, p, tie in fill:
                at = [s] + [q for q in sorted(cuts) if s < q < s + d] + [s + d]
                for i, (x, y) in enumerate(zip(at, at[1:])):
                    if x in cuts:
                        t += f'"{cuts[x]}"'
                    ln = "" if (y - x) == U else str((y - x) // U)
                    t += "z" + ln if p is None else spell(p, sig, acc) + ln + ("-" if tie or i < len(at) - 2 else "")
            r += t + "|"
        out.append(r)
        bar += nb
    return head + "K:" + lines[0] + "\n" + "\n".join(out)


def refine(abc):
    """L:1/16 악보를 L:1/32로 바꾼다(소리는 같다)."""
    U, head, body, v = unit(abc), *abc.split("K:", 1), None
    def f(m):
        ch, x, n, o, d, sl, t = m.groups()
        if ch is not None or n == "Z":
            return m.group(0)
        q = (int(d) if d else 1) * U
        if sl:
            q //= int(sl[1:] or 2)
        return x + n + o + (str(q) if q != 1 else "") + t
    b = [l if i == 0 or l.startswith(("V:", "%")) else TOK.sub(f, l) for i, l in enumerate(body.split("\n"))]
    return re.sub(r"^L:1/\d+", "L:1/32", head, flags=re.M) + "K:" + "\n".join(b)


def fix(abc, lyrics, only=None, way="smooth"):
    """악보 전체를 고친다. way가 "smooth"면 원래 리듬을 지키며 끊긴 곳만, "speech"면 말 리듬으로 새로 짠다. only에 줄 번호를 주면 그 줄만 고친다. (새 악보, 줄마다의 기록)을 돌려준다."""
    P, T = parse(abc), tempo(abc)
    lines = lyric_lines(lyrics)
    Ls = [k_lyric.pronounce(l) for l in lines]
    A = assign(P["notes"], [len(l["syllables"]) for l in Ls])
    sec, new, log, same = 60 / T / 8, [], [], {}
    for i, (L, (a, b)) in enumerate(zip(Ls, A)):
        ns = P["notes"][a:b]
        if only is not None and i not in only:
            new += ns
            log.append(None)
            continue
        nxt = P["notes"][A[i + 1][0]][0] if i + 1 < len(A) else P["bars"] * BAR
        breath = max(2, math.ceil((.3 if way == "smooth" else .15) / sec / 2) * 2)
        end = nxt - breath - 2 if way == "smooth" else min(max(ns[-1][0] + ns[-1][1], ns[0][0] + 8), nxt - breath)
        mel = melody(ns, len(L["syllables"]))
        key = (L["text"], tuple((s - ns[0][0], d, p) for s, d, p in ns), ns[0][0] % BAR, end - ns[0][0])
        if key not in same:         # 되풀이되는 줄은 똑같이 고친다
            if way == "smooth":
                prev = P["notes"][a - 1] if a else [ns[0][0] - BAR, 0, 0]
                line = smooth(L, mel, end, T, prev[0] + prev[1] + breath)
            else:
                line = rhythm(L, mel, end, T)
            same[key] = [[s - ns[0][0], d, p] for s, d, p in line]
        r = [[s + ns[0][0], d, p] for s, d, p in same[key]]
        new += r
        log.append(dict(line=L["text"], before=ns, after=r, lyric=L))
    return write(abc, new), log


def lead_in(abc, lyrics, lines, breath=.5):
    """고른 줄의 첫 글자만 16분음표 하나 일찍 시작해 길게 한다. 나머지 음표는 하나도 건드리지 않는다. (새 악보, 고친 줄)"""
    P, sec = parse(abc), 60 / tempo(abc) / 8
    text = lyric_lines(lyrics)
    A = assign(P["notes"], [len(k_lyric.pronounce(l)["syllables"]) for l in text])
    done = []
    for i, (l, (a, _)) in enumerate(zip(text, A)):
        x = P["notes"][a]
        gap = x[0] - (sum(P["notes"][a - 1][:2]) if a else 0)
        if l in lines and x[1] * sec < .2 and (gap - 2) * sec >= breath:
            x[0], x[1] = x[0] - 2, x[1] + 2
            done.append(l)
    return write(abc, P["notes"]), done


def midi(notes, syl, bpm, path):
    """가사가 붙은 MIDI 파일(한 마디 1920틱)."""
    def var(n):
        b = [n & 127]
        while n := n >> 7:
            b.append(n & 127 | 128)
        return bytes(b[::-1])
    ev = []
    for (s, d, p), t in zip(notes, syl):
        x = t.encode()
        ev += [(s * 60, 1, b"\xff\x05" + var(len(x)) + x), (s * 60, 2, bytes([0x90, p, 90])), ((s + d) * 60, 0, bytes([0x80, p, 0]))]
    tr, last = b"\0\xff\x51\x03" + int(6e7 / bpm).to_bytes(3, "big"), 0
    for t, _, m in sorted(ev):
        tr += var(t - last) + m
        last = t
    tr += b"\0\xff\x2f\0"
    open(path, "wb").write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(tr)) + tr)


def audit(L, ns, bpm):
    """한 줄의 악보에서 말 리듬을 어긴 곳을 센다."""
    S, sec, r = L["syllables"], 60 / bpm / 8, dict(note_diff=len(ns) - len(L["syllables"]), split=[], short=[], nonfirst_strong=[], weak_word=[])
    if r["note_diff"]:
        return r
    for i, (s, (a, d, _)) in enumerate(zip(S, ns)):
        if i and a > ns[i - 1][0] + ns[i - 1][1]:
            q = S[i - 1]
            if not q["word_last"] or L["gaps"][q["word"]] >= 2:
                r["split"].append(q["char"] + "/" + s["char"])
        if d * sec < (.18 if s["coda"] else .14):
            r["short"].append(s["char"])
        if a % 16 == 0 and not s["word_first"]:
            r["nonfirst_strong"].append(s["char"])
        if s["word_first"] and a % 4:
            r["weak_word"].append(s["char"])
    return r


if __name__ == "__main__":
    j = json.load(open(sys.argv[1]))
    score, log = fix(j["score"], j["job"]["lyrics"], way=(sys.argv[3:] or ["smooth"])[0])
    j["job"]["score"], j["score"] = score, score
    json.dump(j, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
    print(sum(x is not None for x in log), "줄을 고쳤다")

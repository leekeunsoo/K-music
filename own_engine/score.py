"""악보와 가사를 엔진이 읽는 음소 열로 바꾼다. 표준 라이브러리만 쓴다.

악보 JSON (시간은 초, 음높이는 MIDI 번호):
    {"lines": [{"text": "항구 끝에 등대 불빛이",
                "notes": [[시작, 길이, 음높이, 글자 번호, "창법"], ...]}]}
한 글자에 음표가 여럿이면 끄는 음(멜리스마)이다. 창법은 빼도 되며 TECH 가운데 하나다.
"""
import k_lyric

TECH = ["", "꺾기", "떨림", "밀어올림", "여리게", "세게", "가성"]
ONSET = [c for c in k_lyric.CHO if c != "ㅇ"]
CODA = list("ㄱㄴㄷㄹㅁㅂㅇ")
PHONES = ["<pad>", "SP", "AP"] + ["o" + c for c in ONSET] + ["v" + c for c in k_lyric.JUNG] + ["c" + c for c in CODA]
PID = {p: i for i, p in enumerate(PHONES)}
KIND = {"SP": 0, "AP": 0, "o": 1, "v": 2, "c": 3}
BREATH = .25   # 이보다 긴 쉼의 끝에는 숨(AP)을 둔다


def kind(p):
    """0 쉼과 숨, 1 첫소리, 2 모음, 3 받침, 4 모음 앞의 미끄럼소리(ㅑ의 앞부분). 음소 dict를 주면 적힌 값을 먼저 본다."""
    if isinstance(p, dict):
        return p["k"] if "k" in p else kind(p["p"])
    return KIND[p] if p in KIND else KIND[p[0]]


def check(score):
    """틀린 악보를 부르기 전에 거른다. 문제 목록을 돌려준다."""
    bad, end = [], 0.
    for k, ln in enumerate(score["lines"], 1):
        n = len(k_lyric.pronounce(ln["text"])["syllables"])
        used = [x[3] for x in ln["notes"]]
        if sorted(set(used)) != list(range(n)):
            bad.append(f"{k}번째 줄: 글자 {n}개와 음표의 글자 번호가 맞지 않음")
        if used != sorted(used):
            bad.append(f"{k}번째 줄: 글자 차례가 뒤바뀜")
        for x in ln["notes"]:
            if x[0] < end - 1e-3:
                bad.append(f"{k}번째 줄: {x[0]:.2f}초 음표가 앞 음표와 겹침")
            if x[1] < .06:
                bad.append(f"{k}번째 줄: {x[0]:.2f}초 음표가 너무 짧음")
            if not 36 <= x[2] <= 84:
                bad.append(f"{k}번째 줄: 음높이 {x[2]}이 범위를 벗어남")
            if len(x) > 4 and x[4] not in TECH:
                bad.append(f"{k}번째 줄: 모르는 창법 {x[4]}")
            end = x[0] + x[1]
    return bad


def tokens(score):
    """음소 목록. 각 음소는 소리, 속한 글자의 시작과 끝(초), 낱말 첫/끝 여부를 가진다."""
    out, t = [], 0.
    for ln in score["lines"]:
        syl = k_lyric.pronounce(ln["text"])["syllables"]
        for i, s in enumerate(syl):
            ns = [n for n in ln["notes"] if n[3] == i]
            a, b = ns[0][0], ns[-1][0] + ns[-1][1]
            if a - t > .02:
                if a - t > BREATH:
                    h = min(.35, (a - t) * .6)
                    if a - h - t > .02:
                        out.append(dict(p="SP", a=t, b=a - h))
                    out.append(dict(p="AP", a=a - h, b=a))
                else:
                    out.append(dict(p="SP", a=t, b=a))
            f = dict(a=a, b=b, first=s["word_first"], last=s["word_last"], char=s["char"])
            if s["onset"]:
                out.append(dict(p="o" + s["onset"], **f))
            out.append(dict(p="v" + s["nucleus"], **f))
            if s["coda"]:
                out.append(dict(p="c" + s["coda"], **f))
            t = b
    out.append(dict(p="SP", a=t, b=t + .3))
    return out


def notes(score):
    return [(n[0], n[1], float(n[2]), n[4] if len(n) > 4 else "") for ln in score["lines"] for n in ln["notes"]]


def place(tok, want, fps, total=None):
    """음소마다 프레임 수를 정한다. 모음은 음표가 시작할 때 시작하고, 첫소리는 그 앞에서, 받침은 끝에서 시간을 얻는다.

    want: 음소마다 바라는 길이(초). 자음과 받침에만 쓰이고 모음과 쉼은 남는 시간을 채운다.
    """
    start = []
    for i, x in enumerate(tok):
        if kind(x) == 1:
            room = x["a"] - (tok[i - 1]["a"] if i else 0)       # 앞 소리에서 빌려 올 수 있는 시간
            start.append(x["a"] - min(want[i], max(0., room) * .45))
        elif kind(x) == 2 and i and kind(tok[i - 1]) == 4:         # 미끄럼소리가 음표를 열고 모음이 잇는다
            start.append(x["a"] + min(want[i - 1], (x["b"] - x["a"]) * .3))
        elif kind(x) == 3:
            start.append(x["b"] - min(want[i], (x["b"] - x["a"]) * .4))
        else:
            start.append(x["a"])
    # 받침이 다음 첫소리에 자리를 내준다
    for i in range(len(tok) - 1):
        if kind(tok[i]) == 3 and kind(tok[i + 1]) == 1:
            start[i] -= tok[i + 1]["a"] - start[i + 1]
        start[i] = max(start[i], start[i - 1] + 1 / fps if i else 0.)
    f = [int(round(s * fps)) for s in start]
    f[0] = 0
    T = total or int(round(tok[-1]["b"] * fps))
    f.append(T)
    for i in range(1, len(tok)):
        f[i] = max(f[i], f[i - 1] + 1)
    for i in range(len(tok) - 1, 0, -1):
        f[i] = min(f[i], f[i + 1] - 1)
    if f[1] < 1:
        raise ValueError("음소를 넣을 시간이 모자란다")
    return [b - a for a, b in zip(f, f[1:])]

"""소절마다 감정과 창법을 정해 음높이, 세기, 숨소리의 곡선으로 바꾼다.

악보의 줄에 적는다: {"text": ..., "notes": ..., "emotion": "그리움", "control": {"vib": 45}}
emotion은 아래 표에서 고르고, control은 그중 일부만 바꿀 때 쓴다. 음표마다 적는 창법(꺾기, 떨림 등)은 그대로 살아 있다.
값은 귀로 듣고 고칠 출발점이며 합격 기준이 아니다. 창법을 배울 자료가 생기면 모델이 배운 곡선으로 바꾼다.
"""
import numpy as np

import audio

FPS = audio.FPS
# db 전체 세기, arc 소절 안의 강약 폭(dB), breath 숨소리 더하기, vib 떨림 깊이(센트), hz 떨림 빠르기, wait 떨림이 시작되는 자리(음 길이의 비율),
# scoop 첫 음을 아래에서 밀어 올리는 깊이(반음), fall 끝 음을 놓을 때 내려가는 깊이(반음), late 뒤로 미루는 시간(초), glide 음과 음을 잇는 시간(초)
BASE = dict(db=0., arc=2.5, breath=0., vib=38., hz=5.3, wait=.42, scoop=.45, fall=.35, late=0., glide=.085)
EMOTION = {
    "담담": {},
    "그리움": dict(db=-1.5, arc=3.5, breath=.05, vib=34., hz=5., wait=.5, scoop=.6, fall=.6, late=.02, glide=.11),
    "슬픔": dict(db=-2.5, arc=4., breath=.09, vib=30., hz=4.8, wait=.55, scoop=.7, fall=.9, late=.03, glide=.12),
    "속삭임": dict(db=-5., arc=2., breath=.2, vib=16., hz=4.9, wait=.65, scoop=.3, fall=.4, late=.01, glide=.1),
    "벅참": dict(db=2., arc=3., breath=-.02, vib=48., hz=5.6, wait=.32, scoop=.4, fall=.15, glide=.07),
    "흥겨움": dict(db=1., arc=2., vib=36., hz=5.8, wait=.3, scoop=.3, fall=.2, late=-.01, glide=.06),
}
LIMIT = dict(db=(-8, 5), arc=(0, 8), breath=(-.1, .4), vib=(0, 110), hz=(3.5, 7.5), wait=(0, 1), scoop=(0, 2), fall=(0, 3), late=(-.05, .08),
             glide=(.03, .25))


def knobs(line):
    """줄에 적힌 감정과 조절값을 읽는다. 모르는 이름이나 지나친 값은 부르기 전에 알린다."""
    e, c = line.get("emotion", "담담"), line.get("control", {})
    if e not in EMOTION:
        raise ValueError(f"모르는 감정 {e}. 쓸 수 있는 것: {', '.join(EMOTION)}")
    for k, v in c.items():
        if k not in LIMIT or not LIMIT[k][0] <= v <= LIMIT[k][1]:
            raise ValueError(f"조절값 {k}={v}은 쓸 수 없음. " + (f"{LIMIT[k][0]}~{LIMIT[k][1]} 사이" if k in LIMIT else f"이름: {', '.join(LIMIT)}"))
    return {**BASE, **EMOTION[e], **c}


def slow(g, T, sec):
    """sec초쯤 되는 느린 무작위 흔들림(평균 0, 크기 1). 사람 목소리는 같은 음에서도 조금씩 떠다닌다."""
    n = max(2, int(T / FPS / sec) + 3)
    x = np.interp(np.arange(T), np.linspace(0, T, n), g.standard_normal(n))
    w = np.hanning(max(3, int(sec * FPS)) | 1)
    return np.convolve(np.pad(x, len(w) // 2, "edge"), w / w.sum(), "valid")[:T]


def ease(n):
    x = np.linspace(0, 1, max(2, n))
    return x * x * x * (10 - 15 * x + 6 * x * x)


def curves(line, T, seed=0):
    """(음높이 MIDI, 세기 더하기, 숨소리 더하기). 셋 다 프레임 T개."""
    k, ns, g = knobs(line), line["notes"], np.random.default_rng(seed)
    fr = lambda s: int(round(np.clip(s * FPS, 0, T)))
    p = np.full(T, float(ns[0][2]))
    for a, b in zip(ns, ns[1:]):
        d = b[2] - a[2]
        t = b[0]
        n = max(3, int(k["glide"] * FPS * min(1.4, .8 + abs(d) / 20) * g.uniform(.85, 1.15)))
        n = min(n, max(3, int(.45 * min(a[1], b[1]) * FPS)))
        i = max(0, min(T - 1, fr(t) - int(n * .6)))                # 새 음은 모음이 시작할 무렵 거의 다 와 있다
        e = ease(n)[:T - i]
        p[i:i + len(e)] = a[2] + d * e
        p[i + len(e):] = b[2]
        if abs(d) >= 2 and b[1] > .25 and not (len(b) > 4 and b[4]):   # 도약하면 살짝 넘쳤다가 자리 잡는다
            m = int(.14 * FPS); j = i + len(e); x = np.linspace(0, 1, m)[:max(0, T - j)]
            p[j:j + len(x)] += np.sign(d) * min(.22, .05 * abs(d)) * np.sin(np.pi * x) * (1 - x)
    db, br = np.full(T, k["db"]), np.full(T, k["breath"])
    a0, z0 = ns[0][0], ns[-1][0] + ns[-1][1]
    x = np.clip((np.arange(T) / FPS - a0) / max(.1, z0 - a0), 0, 1)
    db += k["arc"] * np.interp(x, [0, .2, .6, .85, 1], [-.35, 0, .45, .15, -.6])
    mid = np.median([n[2] for n in ns])
    for i, n in enumerate(ns):
        a, d, m, _, *te = n
        te = te[0] if te else ""
        end = i == len(ns) - 1 or ns[i + 1][0] - (a + d) > .12         # 뒤에 쉼이 있는 음
        u, v = fr(a), fr(a + d)
        L = v - u
        if L < 3:
            continue
        db[u:v] += line["loud"][i] if "loud" in line else 0.            # MIDI의 음표마다 적힌 세기
        db[u:v] += np.clip((m - mid) * .25, -1.2, 1.8)                  # 높은 음은 자연히 더 단단하다
        depth, wait = k["vib"], k["wait"]
        if te == "떨림":
            depth, wait = max(55., depth * 1.6), min(wait, .25)
        if d >= .5 and te not in ("여리게",) or te == "떨림":
            j = u + int(L * wait * g.uniform(.9, 1.1))
            q = np.arange(max(0, v - j))
            if len(q) > 8:
                hz = k["hz"] * g.uniform(.95, 1.05) * (1 + .05 * slow(g, len(q), .3)) * np.linspace(.96, 1.05, len(q))
                am = np.clip(q / max(1, len(q) * .5), 0, 1) * np.clip((len(q) - q) / (.09 * FPS), 0, 1) * (1 + .18 * slow(g, len(q), .35))
                s = np.sin(2 * np.pi * np.cumsum(hz) / FPS)
                p[j:v] += depth / 100 * am * s * min(1, d / .8)
                db[j:v] += .5 * am * s
        if te == "꺾기":                                                # 음을 잡은 뒤 위로 살짝 넘겼다가 아래를 스쳐 돌아온다
            n2 = int(min(.2, d * .5) * FPS); j = u + int(min(.14, d * .25) * FPS)
            y = np.interp(np.linspace(0, 1, n2), [0, .3, .62, 1], [0, 1.7, -.55, 0])
            y = np.convolve(np.pad(y, 2, "edge"), np.ones(5) / 5, "valid")[:max(0, T - j)]
            p[j:j + len(y)] += y; db[j:j + len(y)] -= .9 * np.abs(y); br[j:j + len(y)] += .03 * np.abs(y)
        if te == "밀어올림" or i == 0 and d >= .25 or i and m - ns[i - 1][2] >= 4 and d >= .35:
            dep = max(1., k["scoop"] * 1.8) if te == "밀어올림" else k["scoop"] * g.uniform(.6, 1.1)
            h = int(min(.13, d * .4) * FPS); y = 1 - ease(h)
            y = y[:max(0, T - u)]; p[u:u + len(y)] -= dep * y
            if i == 0:
                p[:u] -= dep
        if te == "여리게":
            db[u:v] -= 3; br[u:v] += .08
        if te == "세게":
            db[u:v] += 2.5; br[u:v] -= .03
        if te == "가성":
            db[u:v] -= 3.; br[u:v] += .16
        if end:                                                       # 숨 쉬기 전 마지막 음을 놓아 준다
            h = min(L // 2, int(.22 * FPS)); y = np.linspace(0, 1, h) ** 2
            if h > 3:
                db[v - h:v] -= 3.5 * y
                if d > .35:
                    p[v - h:v] -= k["fall"] * y * g.uniform(.6, 1.1); p[v:] -= k["fall"] * .8 if i == len(ns) - 1 else 0
    p += .045 * slow(g, T, .5) + .02 * slow(g, T, .12)
    db += .5 * slow(g, T, .4)
    w = np.hanning(9)[1:-1]; w /= w.sum()
    sm = lambda y: np.convolve(np.pad(y, 3, "edge"), w, "valid")
    return p.astype("float32"), (sm(db) * .1151).astype("float32"), sm(br).astype("float32")


def shift(line):
    """감정에 따라 조금 앞이나 뒤로. 줄의 첫 음은 늦추고 끝은 맞춘다."""
    k, ns = knobs(line), [list(n) for n in line["notes"]]
    for i, n in enumerate(ns):
        s = k["late"] * (1 if i == 0 else .6)
        z = n[0] + n[1]
        n[0] = max(0., n[0] + min(s, n[1] * .2))
        n[1] = z - n[0]
        if i:                                                         # 붙어 있던 음은 계속 붙어 있게
            q = ns[i - 1]
            if abs(line["notes"][i - 1][0] + line["notes"][i - 1][1] - line["notes"][i][0]) < .02 or q[0] + q[1] > n[0]:
                q[1] = n[0] - q[0]
    return {**line, "notes": ns}

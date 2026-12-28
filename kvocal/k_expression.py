"""K-EXPRESSION: 꺾기, 밀어 올리기, 떨림, 강약을 음높이와 발성 곡선에 넣는다.

모든 음절에 넣지 않는다. 어디에 넣을지는 plan()이 가사와 음표 길이를 보고 정하며, 직접 적어 줄 수도 있다.
값은 초기 실험값이고 합격 기준이 아니다.
"""
import numpy as np

DEFAULT = dict(kkeok_semitones=2., kkeok_ms=130, scoop_semitones=1.2, scoop_ms=110, vib_hz=5.4, vib_cents=35, vib_start=.55,
               tension=1.2, breath=0., phrase_db=3.)


def plan(notes, syl, trot=.5):
    """창법을 넣을 음절 번호: 꺾기는 긴 음으로 끝나는 낱말 끝, 밀어 올리기는 도약해 올라간 센 첫 글자, 떨림은 0.6초 이상."""
    n = len(notes)
    vib = [i for i in range(n) if notes[i][1] >= .6]
    k = [i for i in range(1, n) if syl[i]["word_last"] and notes[i][1] >= .45 and notes[i][2] <= notes[i - 1][2] and not syl[i]["coda"]]
    k = k[-max(1, round(len(k) * trot)):] if k else []
    s = [i for i in range(n) if syl[i]["word_first"] and notes[i][1] >= .3 and (i == 0 or notes[i][2] - notes[i - 1][2] >= 2)][:1]
    return dict(kkeok=k, scoop=s, vib=vib)


def apply(pitch, notes, syl, fr, fps, st):
    """음높이 곡선(반음)에 창법을 더하고, 발성 긴장도와 숨소리, 크기(dB)의 변화 곡선을 돌려준다."""
    T = len(pitch)
    p, ten, bre, db = pitch.astype(float).copy(), np.zeros(T), np.zeros(T), np.zeros(T)
    if not st or not st.get("on"):
        return p, ten, bre, db
    c = {**DEFAULT, **st}
    pl = st.get("plan") or plan(notes, syl, c.get("trot", .5))
    ms = lambda x: max(2, int(round(x / 1000 * fps)))
    for i in pl["scoop"]:
        a, n = fr(notes[i][0]), ms(c["scoop_ms"])
        p[a:a + n] -= c["scoop_semitones"] * np.cos(np.linspace(0, np.pi / 2, n))[:max(0, T - a)] ** 2
    for i in pl["vib"]:
        a, d = notes[i][:2]
        u, v = fr(a + d * c["vib_start"]), fr(a + d)
        q = np.arange(max(0, v - u))
        seg = p[u:v].copy()
        w = max(3, int(fps / c["vib_hz"])) | 1
        # 모델이 만든 떨림을 고르게 편 뒤 정해진 떨림을 넣는다
        flat = np.convolve(np.pad(seg, w // 2, "edge"), np.ones(w) / w, "valid")
        up = np.clip(q / max(1, len(q) * .4), 0, 1)
        p[u:v] = seg * (1 - up) + up * (flat + c["vib_cents"] / 100 * np.sin(2 * np.pi * c["vib_hz"] * q / fps))
    for i in pl["kkeok"]:
        # 음이 자리 잡은 뒤 위로 살짝 치고 바로 떨어져 제 음으로 돌아온다
        a, n = fr(notes[i][0] + min(.16, notes[i][1] * .3)), ms(c["kkeok_ms"])
        x = np.linspace(0, 1, n)
        p[a:a + n] += (c["kkeok_semitones"] * np.sin(2 * np.pi * x) * (1 - .5 * x))[:max(0, T - a)]
    # 구절 강약: 가운데로 가며 세지고 끝에서 여려진다. 높은 음은 더 단단하게
    a, b = fr(notes[0][0]), fr(notes[-1][0] + notes[-1][1])
    x = np.clip((np.arange(T) - a) / max(1, b - a), 0, 1)
    arc = np.interp(x, [0, .15, .6, .85, 1], [-.5, 0, .5, .2, -.5])
    db += c["phrase_db"] * arc
    ten += c["tension"] * (.6 + .8 * arc)
    bre += c["breath"]
    for s, (t, d, _) in zip(syl, notes):               # 조사는 조금 여리게
        if s.get("particle"):
            db[fr(t):fr(t + d)] -= .8
    k = np.hanning(ms(120) | 1)
    f = lambda y: np.convolve(np.pad(y, len(k) // 2, "edge"), k / k.sum(), "valid")[:T]
    return p, f(ten), f(bre), f(db)

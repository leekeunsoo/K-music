"""믹싱과 마스터링. 울림·효과음까지 모두 여기서 계산해 만든다(외부 음원 없음)."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyloudnorm
from scipy import signal
from .render import SR

# 트랙: (크기 LUFS, 좌우 -1~1, 울림 보내기, 저음 자르기 Hz, [(종류, Hz, dB, Q)], 압축비)
MIX = {
    "trot": {
        "kick": (-19.5, 0, .0, 38, [("pk", 62, 4, 1), ("pk", 330, -5, 1), ("pk", 3600, 5, 1)], 3),
        "snare": (-18.5, 0, .16, 110, [("pk", 200, 2.5, 1), ("pk", 4800, 4, .8)], 3),
        "clap": (-27, 0, .2, 300, [], 1), "hat": (-28, .4, .03, 350, [("hs", 9000, 2, .7)], 1),
        "cymbal": (-24, 0, .1, 300, [], 1), "perc": (-30, -.35, .06, 500, [], 1),
        "glock": (-27.5, .5, .3, 500, [], 1), "flute": (-26, -.35, .25, 400, [], 1.5), "harp": (-24, .4, .3, 200, [], 1),
        "toms": (-21, 0, .18, 60, [("pk", 110, 3, 1), ("pk", 400, -4, 1), ("pk", 4000, 3, 1)], 2.5),
        "bass": (-13.6, 0, .0, 36, [("pk", 90, 2, 1), ("pk", 260, -2, 1), ("pk", 900, 4, 1)], 4),
        "piano": (-24.5, -.2, .1, 160, [("hs", 5000, 3, .7)], 2.5),
        "chop": (-25, .45, .1, 200, [("pk", 2600, 3, 1)], 2), "mute": (-26, -.5, .1, 150, [("pk", 2000, 3, 1)], 2),
        "strumL": (-25, -.8, .05, 220, [("hs", 6000, 3, .7)], 2), "strumR": (-25, .8, .05, 220, [("hs", 6000, 3, .7)], 2),
        "accordion": (-18, .08, .17, 180, [("pk", 1800, 2, .8), ("hs", 6000, 2, .7)], 2.5),
        "trumpet": (-26, -.12, .2, 200, [], 2), "brass": (-18, -.15, .18, 150, [("pk", 2400, 3, .8)], 2.5),
        "trombones": (-24, .3, .18, 90, [("pk", 1500, 2, 1)], 2),
        "violins": (-22, -.45, .28, 250, [("hs", 6500, 2, .7)], 2), "violins2": (-23, .45, .28, 200, [("hs", 6500, 2, .7)], 2),
        "violas": (-26, .3, .25, 150, [], 1.5), "celli": (-27, .2, .2, 80, [], 1.5), "basses": (-30, .1, .1, 40, [], 1.5)},
    "ballad": {
        "kick": (-19, 0, .02, 32, [("pk", 60, 4, 1), ("pk", 330, -5, 1), ("pk", 3200, 4, 1)], 3),
        "snare": (-16.5, 0, .32, 110, [("pk", 190, 3, 1), ("pk", 4500, 3, .8)], 3),
        "hat": (-27, .25, .05, 350, [], 1), "cymbal": (-23, 0, .2, 300, [], 1), "perc": (-30, -.35, .1, 500, [], 1),
        "glock": (-27.5, .5, .45, 500, [], 1), "flute": (-23, -.35, .45, 400, [], 1.5), "harp": (-24, .55, .35, 180, [("hs", 5000, 3, .7)], 1),
        "toms": (-19, 0, .3, 55, [("pk", 100, 3, 1), ("pk", 400, -4, 1), ("pk", 3800, 3, 1)], 2.5),
        "bass": (-15, 0, .0, 34, [("pk", 85, 2, 1), ("pk", 260, -2, 1), ("pk", 800, 3, 1)], 4),
        "piano": (-22.5, 0, .2, 70, [("pk", 350, -2, 1), ("hs", 5000, 3, .7)], 2),
        "piano_lead": (-21, .05, .3, 150, [("hs", 4500, 3, .7)], 2),
        "nylon": (-23.5, .3, .2, 110, [("pk", 220, -2, 1), ("hs", 4500, 4, .7)], 2),
        "strumL": (-24, -.75, .1, 200, [("hs", 6000, 3, .7)], 2), "strumR": (-24, .75, .1, 200, [("hs", 6000, 3, .7)], 2),
        "brass": (-23, -.1, .3, 150, [("pk", 2200, 2, .8)], 2), "horns": (-24.5, -.25, .4, 110, [("pk", 1200, 2, 1)], 1.5), "trombones": (-28, .3, .35, 80, [], 1.5),
        "cello": (-23.5, .25, .35, 90, [("pk", 1500, 2, 1)], 1.5),
        "violins": (-20.5, -.3, .4, 220, [("hs", 6500, 2, .7)], 1.5), "violins2": (-22, .3, .4, 180, [("hs", 6500, 2, .7)], 1.5),
        "violas": (-23.5, .3, .35, 130, [], 1.5), "celli": (-24.5, .2, .3, 70, [], 1.5), "basses": (-28, .1, .2, 38, [], 1.5)},
}
ROOM = {"trot": (1.5, .018), "ballad": (2.7, .032)}
STRINGS = ("violins", "violins2", "violas", "celli", "basses")


def biquad(kind, f, db, q):
    a, w = 10 ** (db / 40), 2 * np.pi * f / SR
    al, c = np.sin(w) / (2 * q), np.cos(w)
    if kind == "pk":
        b, d = [1 + al * a, -2 * c, 1 - al * a], [1 + al / a, -2 * c, 1 - al / a]
    else:  # 고음 선반
        s = 2 * np.sqrt(a) * al
        b = [a * (a + 1 + (a - 1) * c + s), -2 * a * (a - 1 + (a + 1) * c), a * (a + 1 + (a - 1) * c - s)]
        d = [a + 1 - (a - 1) * c + s, 2 * (a - 1 - (a + 1) * c), a + 1 - (a - 1) * c - s]
    return np.array([*b, *d]) / d[0]


def envelope(x, attack, release):
    """1ms 단위 크기 곡선."""
    h = SR // 1000
    m = np.abs(x).max(1)
    m = np.pad(m, (0, -len(m) % h)).reshape(-1, h).max(1)
    out, y = np.empty_like(m), 0.0
    ka, kr = np.exp(-1 / attack), np.exp(-1 / release)
    for i, v in enumerate(m):
        k = ka if v > y else kr
        y = k * y + (1 - k) * v
        out[i] = y
    return np.interp(np.arange(len(x)) / h, np.arange(len(out)) + .5, out)


def compress(x, ratio, attack=12, release=120, over=9):
    """평소 큰 소리보다 over dB 아래부터 누른다."""
    e = envelope(x, attack, release) + 1e-9
    top = np.percentile(e[e > e.max() * .02], 95)
    db = 20 * np.log10(e / top) + over
    return x * 10 ** (-np.maximum(db, 0) * (1 - 1 / ratio) / 20)[:, None]


def loud(x):
    return pyloudnorm.Meter(SR).integrated_loudness(x)


def pan(x, p):
    """음악적인 폭은 남기고 좌우로 옮긴다."""
    a = (p + 1) * np.pi / 4
    m, s = x.mean(1), (x[:, 0] - x[:, 1]) / 2 * (1 - abs(p))
    return np.stack([m * np.cos(a) + s * .7, m * np.sin(a) - s * .7], 1) * np.sqrt(2)


def reverb_ir(seconds, predelay, rng):
    n = int(seconds * 1.2 * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for lo, hi, rt in ((180, 700, 1.05), (700, 3000, 1.0), (3000, 9000, .55)):
        band = signal.sosfilt(signal.butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal((n, 2)), axis=0)
        ir += band * (10 ** (-3 * t / (seconds * rt)))[:, None]
    ir *= np.minimum(1, t / .012)[:, None]
    ir = np.pad(ir, ((int(predelay * SR), 0), (0, 0)))
    return ir / np.sqrt((ir ** 2).sum(0))


def effects(song, fx, n, rng):
    """직접 합성한 효과음: 후렴 앞 상승음, 후렴 첫 박 저음 타격."""
    out, beat = np.zeros((n, 2)), 60 / song.bpm
    for kind, b, d in fx:
        a, m = int(b * beat * SR), int(d * beat * SR)
        t = np.arange(m) / SR
        if kind == "riser":
            u, y = np.linspace(0, 1, m), np.zeros((m, 2))
            noise = rng.standard_normal((m, 2))
            for f in (600, 1500, 3500, 8000):              # 점점 밝아지는 바람 소리
                band = signal.sosfilt(signal.butter(2, [f, f * 2], "band", fs=SR, output="sos"), noise, axis=0)
                y += band * np.exp(-((u - np.log2(f / 400) / 4.6) / .3) ** 2)[:, None]
            y *= (u ** 2.2)[:, None] * .16
        else:
            f = 42 + 70 * np.exp(-t * 22)
            y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4.2) * .34
            y = np.stack([y, y], 1)
        z = min(n, a + m)
        out[a:z] += y[:z - a]
    return out


def limit(x, ceiling_db=-2.4):
    """4배 촘촘하게 본 최고점으로 미리 눌러 깨짐을 막는다."""
    c = 10 ** (ceiling_db / 20)
    pk = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(1).reshape(-1, 4).max(1)
    need = np.minimum(1, c / np.maximum(pk, 1e-9))
    w = int(.004 * SR) | 1
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, 2 * w + 1)
    h = SR // 1000
    m = np.pad(g, (0, -len(g) % h), constant_values=1).reshape(-1, h).min(1)
    y, k = 1.0, np.exp(-1 / 70)
    for i, v in enumerate(m):                              # 풀릴 때는 천천히
        y = v if v < y else k * y + (1 - k) * v
        m[i] = y
    g = np.minimum(g, np.repeat(m, h)[:len(g)])
    win = np.hanning(w + 2)[1:-1]
    g = signal.fftconvolve(np.pad(g, w // 2, mode="edge"), win / win.sum(), "valid")
    return x * np.minimum(g, 1)[:, None]


def heavy_bass(x):
    """묵직한 베이스: 낮은 울림은 가운데로 모아 고르게 누르고, 작은 스피커용 배음을 덧댄다."""
    x = np.repeat(x.mean(1, keepdims=True), 2, 1)
    low = signal.sosfilt(signal.butter(2, 160, "low", fs=SR, output="sos"), x, axis=0)
    low = compress(low, 4, 15, 160, 12)
    k = 3.5 / np.percentile(np.abs(x), 99.5)
    grit = np.tanh(x * k + .35) - np.tanh(.35)               # 비대칭으로 눌러 짝수·홀수 배음을 만든다
    grit = signal.sosfilt(signal.butter(2, [130, 1100], "band", fs=SR, output="sos"), grit, axis=0)
    rms = lambda a: np.sqrt((a ** 2).mean())
    return x + low * .8 * rms(x) / rms(low) + grit * .75 * rms(x) / rms(grit)


TOP = {"trot": (4.5,), "ballad": (6,)}
RIDE = {"trot": 8.0, "ballad": 10.0}
WIDE = {"trot": 1.35, "ballad": 1.0}


def ride(song, n):
    """구간 세기에 따라 전체 볼륨을 여닫아 절과 후렴의 차이를 살린다."""
    beat = 60 / song.bpm * SR
    xs, ys = [], []
    for b in song.bars:
        db = -RIDE[song.style] * (1 - min(1, b.energy))
        xs += [b.t * beat, (b.t + 3.9) * beat]
        ys += [db, db]
    return 10 ** (np.interp(np.arange(n), xs, ys) / 20)[:, None]


def gate(song, name, n):
    """악보의 edits에 적힌 대로 그 악기만, 그 구간만 키우거나 줄이거나 끈다."""
    beat, xs, ys = 60 / song.bpm * SR, [], []
    for b in song.bars:
        db = 0.0
        for e in song.edits:
            if e["track"] in (name, "*") and b.sec in e.get("sections", [b.sec]):
                db += -90 if e.get("mute") else e.get("gain", 0)
        xs += [b.t * beat - .02 * SR, (b.t + 4) * beat - .03 * SR]
        ys += [db, db]
    return None if not any(ys) else (10 ** (np.interp(np.arange(n), xs, ys) / 20))[:, None].astype("f4")


def strip(a):
    """악기 하나의 음색, 압축, 자리, 크기."""
    song, name, path = a
    x = np.load(path).astype(float)
    lufs, p, _, hp, eq, ratio = MIX[song.style][name]
    x = signal.sosfilt(signal.butter(2, hp, "high", fs=SR, output="sos"), x, axis=0)
    if eq:
        x = signal.sosfilt(np.array([biquad(*q) for q in eq]), x, axis=0)
    if ratio > 1:
        slow = name in STRINGS
        x = compress(x, ratio, 30 if slow else 8 if name != "snare" else 14, 250 if slow else 110)
    x = heavy_bass(x) if name == "bass" else pan(x, p)
    x *= 10 ** ((lufs - loud(x)) / 20)
    if name in ("brass", "snare", "accordion"):              # 따뜻한 배음
        k = 2.2 / np.percentile(np.abs(x), 99.9)
        x = .72 * x + .28 * np.tanh(x * k) / k * 1.35
    g = gate(song, name, len(x))
    if g is not None:
        x *= g
    out = path.with_name(name + ".dry.npy")
    np.save(out, x.astype("f4"))
    return name, out


TARGET = {"trot": -11.0, "ballad": -12.5}
UNDER_VOICE = {"piano": 2.5, "strumL": 2, "strumR": 2, "nylon": 2, "chop": 2, "accordion": 3, "violins": 3, "violins2": 3, "violas": 2,
               "flute": 3, "brass": 2.5, "horns": 2, "trumpet": 3, "harp": 2, "glock": 2, "mute": 2}      # 노래하는 동안 비켜 주는 dB


def mix(song, stems, fx, voice=None, workers=4):
    """stems는 {트랙: npy 경로}. voice는 (샘플, 2) 배열이며 곡의 처음에 맞춰 둔다."""
    rng = np.random.default_rng(song.seed)
    table = MIX[song.style]
    with ProcessPoolExecutor(workers) as ex:
        dry = dict(ex.map(strip, [(song, k, f) for k, f in stems.items()]))
    n = len(np.load(next(iter(dry.values())), mmap_mode="r"))
    y, drums, send = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    duck = envelope(np.load(dry["kick"]), 2, 90)
    duck = 1 - .4 * np.minimum(1, duck / np.percentile(duck[duck > duck.max() * .02], 97))
    away = None
    if voice is not None:
        v = np.zeros((n, 2))
        v[:min(n, len(voice))] = voice[:n]
        v = signal.sosfilt(signal.butter(2, 90, "high", fs=SR, output="sos"), v, axis=0)
        v = compress(v, 3, 6, 120, 10)
        v *= 10 ** ((TARGET[song.style] - 3.5 - loud(v)) / 20)
        e = envelope(v, 40, 350)
        away = np.clip(e / (np.percentile(e, 90) * .3 + 1e-9), 0, 1)
        y += v
        send += v * .22
    for name, f in dry.items():
        x = np.load(f).astype(float)
        if name in ("bass", *STRINGS):                       # 킥 자리를 비켜 준다
            x *= (duck if name == "bass" else .5 + duck / 2)[:, None]
        if away is not None and name in UNDER_VOICE:
            x *= 10 ** (-UNDER_VOICE[name] * away / 20)[:, None]
        y += x
        send += x * table[name][2]
        if name in ("kick", "snare", "toms", "hat", "cymbal", "clap"):
            drums += x
    ir = reverb_ir(*ROOM[song.style], rng)
    y += 1.5 * np.stack([signal.fftconvolve(send[:, c], ir[:, c])[:n] for c in (0, 1)], 1) + effects(song, fx, n, rng)
    y += .35 * compress(drums, 8, 3, 70, 22) * 1.6              # 드럼을 눌러 덧대 힘을 더한다
    # 250Hz 위쪽만 좌우로 벌린다. 낮은 소리는 가운데에 단단히 둔다
    side = (y[:, 0] - y[:, 1]) / 2
    side += (WIDE[song.style] - 1) * signal.sosfilt(signal.butter(1, 250, "high", fs=SR, output="sos"), side)
    y = np.stack([y.mean(1) + side, y.mean(1) - side], 1)
    # 마스터: 가벼운 묶음 압축 → 밝기 → 부드러운 포화 → 크기 맞춤 → 제한기
    y = signal.sosfilt(signal.butter(2, 28, "high", fs=SR, output="sos"), y, axis=0)
    y = signal.sosfilt(np.array([biquad("pk", 300, -1.5, .8), biquad("hs", 7000, *TOP[song.style], .7)]), y, axis=0)
    y = compress(y, 1.6, 25, 180, 5) * ride(song, n)
    target = TARGET[song.style]
    y *= 10 ** ((target - loud(y)) / 20)
    for _ in range(2):                                       # 누른 뒤 줄어든 크기를 한 번 더 맞춘다
        z = limit(np.tanh(y * .9) / .9)
        y *= 10 ** ((target - loud(z)) / 20)
    fade = int(1.5 * SR)
    z[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    return z, dry

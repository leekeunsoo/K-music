"""실제로 녹음한 악기 소리를 음마다 불러 연주한다. 가락 악기는 음 사이를 미끄러지게 잇는다.

권리는 sampled_instruments.json에 '허용'으로 적힌 저장소의 그 커밋만 쓴다.
"""
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from .render import SR
from .rights import RightsError

LEDGER = Path(__file__).parent.parent / "sampled_instruments.json"
SEMI = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def cleared_repo(name, path):
    e = json.load(open(LEDGER, encoding="utf-8")).get(name)
    if not e or e["status"] != "allowed":
        raise RightsError(f"권리 확인이 끝나지 않은 악기: {name}")
    git = lambda *a: subprocess.run(["git", "-C", str(path), *a], capture_output=True, text=True, check=True).stdout.strip()
    if git("rev-parse", "HEAD") != e["commit"] or git("diff", "--name-only", "--diff-filter=M", "HEAD"):
        raise RightsError(f"장부에 적힌 것과 다른 악기 폴더: {path}")
    return Path(path)


@lru_cache(None)
def sample(path):
    """48kHz로 읽고 앞의 빈 곳을 자른다."""
    x, sr = sf.read(path, always_2d=True)
    x = x if x.shape[1] == 2 else np.repeat(x, 2, 1)
    if sr != SR:
        x = signal.resample_poly(x, SR // 300, sr // 300, axis=0)
    a = np.abs(x).max(1)
    on = int(np.argmax(a > a.max() * .03))
    return x[max(0, on - 96):]


def sfz(repo, name):
    """[(낮은 음, 높은 음, 기준 음(소수), 여린 쪽, 센 쪽, dB, 파일)]"""
    f = next(repo.glob(name))
    t = re.sub(r"//.*", "", f.read_text(encoding="utf-8", errors="replace").replace("\r", ""))
    base, group, out = "", {}, []
    for tag, body in re.findall(r"<(\w+)>([^<]*)", t):
        g = dict(re.findall(r"(\w+)=(\S+)", re.sub(r"(?m)(sample|default_path)=.*$", "", body)))
        for k, v in re.findall(r"(?m)(sample|default_path)=(.*?)\s*$", body):
            g[k] = v.replace("\\", "/")
        base = g.get("default_path", base)
        if tag in ("global", "group"):
            group = {**(group if tag == "group" and "sample" not in group else {}), **g}
        elif tag == "region":
            g = {**group, **g}
            c = int(g.get("pitch_keycenter", g.get("key", 60))) - float(g.get("tune", 0)) / 100
            out.append((int(g.get("lokey", g.get("key", 0))), int(g.get("hikey", g.get("key", 127))), c,
                        int(g.get("lovel", 0)), int(g.get("hivel", 127)), float(g.get("volume", 0)), repo / (base + g["sample"])))
    return out


def salamander(repo):
    out = []
    for p in sorted((repo / "Samples").glob("*v*.flac")):
        m = re.fullmatch(r"([A-G])(#?)(\d)v(\d+)", p.stem)
        if m:
            k = SEMI[m[1]] + bool(m[2]) + 12 * (int(m[3]) + 1)
            layer = {3: (0, 55), 7: (56, 84), 11: (85, 108), 14: (109, 127)}.get(int(m[4]))
            if layer:
                out.append((k - 1, k + 1, k, *layer, 0, p))
    return out


def pick(zones, p, v):
    ok = [z for z in zones if z[3] <= v <= z[4]] or zones
    return min(ok, key=lambda z: (not z[0] <= p <= z[1], abs(z[2] - p)))


def read(x, pos):
    i = pos.astype(int)
    f = (pos - i)[:, None]
    ok = i < len(x) - 2
    i = np.minimum(i, len(x) - 2)
    return (x[i] * (1 - f) + x[i + 1] * f) * ok[:, None]


def keys(zones, notes, pedal, bpm, n):
    """피아노: 페달을 밟은 동안 울림이 남는다. notes는 (박, 길이, 음, 세기)."""
    y, beat = np.zeros((n, 2)), 60 / bpm * SR
    ups = sorted(t for t, c, v in pedal if c == 64 and v == 0)
    downs = sorted(t for t, c, v in pedal if c == 64 and v > 0)
    for t, d, p, v in notes:
        end = t + d
        down = max([q for q in downs if q <= end], default=None)
        up = min([q for q in ups if q > end - .02], default=None)
        if down is not None and up is not None and not any(down < q <= end - .02 for q in ups):
            end = max(end, up)
        z = pick(zones, p, v)
        x, a = sample(z[6]), int(t * beat)
        m = min(int((end - t) * beat) + int(.25 * SR), n - a)
        if m <= 0:
            continue
        s = read(x, np.arange(m) * 2 ** ((p - z[2]) / 12))
        r = min(m, int(.25 * SR))
        s[-r:] *= np.linspace(1, 0, r)[:, None] ** 2
        lo, hi = z[3], z[4]
        y[a:a + m] += s * 10 ** (((v - (lo + hi) / 2) * .16) / 20)      # 층 안에서도 세기를 잇는다
    return y


def sing(zones, notes, bpm, n, seed=1, glide=.09, scoop=.6):
    """가락 악기 하나로 사람이 부르듯 잇는다: 이어지는 음은 미끄러지고, 쉰 뒤의 첫 음은 아래에서 밀어 올린다."""
    r, y, beat = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm * SR
    for k, (t, d, p, v) in enumerate(notes):
        prev = notes[k - 1] if k else None
        nxt = notes[k + 1] if k + 1 < len(notes) else None
        tied = prev and t - prev[0] - prev[1] < .05
        on = nxt and nxt[0] - t - d < .05
        same = tied and prev[2] == p
        lead, tail = int((.045 if tied else .02) * SR), int((.07 if on else .3) * SR)
        a = int((t + r.normal(0, .008)) * beat) - lead
        m = int(d * beat) + lead + tail
        if a < 0 or a + m > n:
            continue
        s = np.arange(m) / SR
        start = np.clip(prev[2] - p, -4, 4) if tied and not same else 0 if same else -scoop
        g = (glide if tied else .12) * (1 + .3 * min(abs(start), 4) / 4)
        bend = start * (1 - 1 / (1 + np.exp(-(s - g * .7) / (g * .16))))
        bend = bend + .04 * np.cumsum(r.normal(0, 1, m)) / np.sqrt(np.arange(1, m + 1) + SR)
        z = pick(zones, p, v)
        skip = .16 * SR if tied else .02 * SR                     # 이어지는 음은 활을 새로 긋는 앞머리를 건너뛴다
        pos = skip + np.cumsum(2 ** ((p + bend - z[2]) / 12))
        x = read(sample(z[6]), pos)
        long = d * 60 / bpm
        arc = np.interp(s, [0, .12, max(.2, long * .6), max(.3, long + .1)], [.72, .92, 1.08 if long > .7 else 1, .8])
        env = np.minimum(1, s / (lead / SR + (.0 if tied else .05))) * np.minimum(1, (m - np.arange(m)) / tail)
        dip = .75 if same else 1
        e = np.sin(np.pi / 2 * np.clip(env, 0, 1)) * arc
        if same:
            e *= 1 - (1 - dip) * np.exp(-((s - .03) / .035) ** 2)
        lv = np.sqrt((x[int(.1 * SR):int(.5 * SR) + 4800] ** 2).mean()) + 1e-6      # 녹음마다 다른 크기를 맞춘다
        y[a:a + m] += x * (e * v / 100 * .1 / lv)[:, None]
    return y


def pluck(zones, notes, bpm, n, human, seed=1, rel=.12, mute=0):
    """기타와 베이스. human이면 줄마다 다른 시차와 세기, 가끔 옆 음의 녹음을 써서 같은 소리가 되풀이되지 않게 한다."""
    r, y, beat = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm * SR
    old = {}
    for t, d, p, v in sorted(notes):
        z = pick(zones, p, v)
        if human:
            near = [q for q in zones if q[3] <= v <= q[4] and abs(q[2] - p) <= 1.2]
            if old.get(p) == z[6] and len(near) > 1:              # 같은 음을 이어 칠 때 다른 녹음으로 바꾼다
                z = [q for q in near if q[6] != z[6]][int(r.integers(len(near) - 1))]
            old[p] = z[6]
            d *= r.uniform(.86, 1.02)
        x, a = sample(z[6]), int(t * beat)
        k = int(rel * SR)
        m = min(int(d * beat) + k, n - a)
        if m <= k:
            continue
        s = read(x, np.arange(m) * 2 ** ((p - z[2] + (r.normal(0, .04) if human else 0)) / 12))
        if human:                                                 # 여리게 치면 어둡고, 세게 치면 밝다
            f = np.clip(900 * 2 ** (v / 26), 1200, 14000)
            s = signal.sosfilt(signal.butter(1, f, fs=SR, output="sos"), s, axis=0)
            if mute and d * 60 / bpm < .4:                        # 짧은 음은 손으로 덮어 뮤트한다
                s *= np.exp(-np.arange(m) / SR / .16)[:, None]
        s[-k:] *= np.linspace(1, 0, k)[:, None]
        y[a:a + m] += s * (v / 100) ** (1.7 if human else 1.2)
    return y


HITS = {36: ("kick", "kick_snon"), 38: ("snare", "snare_center"), 37: ("snare", "snare_crossstick"), 42: ("hh", "hh_closed"),
        44: ("hh", "hh_pedal"), 46: ("hh", "hh_half"), 49: ("crash", "crash_crash"), 57: ("crash", "crash_crash"), 51: ("ride", "ride_ride"),
        50: ("htom", "htom_center"), 48: ("htom", "htom_center"), 47: ("htom", "htom_center"), 45: ("ltom", "ltom_center"),
        43: ("ltom", "ltom_center"), 41: ("ltom", "ltom_center")}
TUNE = {50: 1, 48: -1, 47: -3, 45: 0, 43: -2, 41: -4, 57: 1.5}
MICS = {"kick": (("kickmic", 1), ("oh", .5), ("room", .5)), "snare": (("snaremic", 1), ("oh", .9), ("room", .6)),
        "hh": (("oh", 1), ("room", .25)), "crash": (("oh", 1), ("room", .5)), "ride": (("oh", 1), ("room", .3)),
        "htom": (("mid", 1), ("oh", .7), ("room", .5)), "ltom": (("mid", 1), ("oh", .7), ("room", .5))}


def drums(repo, notes, bpm, n, human, seed=1):
    """실제 드럼 녹음. human이면 세기마다 다른 층과 번갈아 치는 녹음을 쓰고, 아니면 한 층만 되풀이한다."""
    r, y, beat, turn = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm * SR, {}
    for t, d, p, v in sorted(notes):
        kind, name = HITS[p]
        files = {}
        for f in sorted((repo / "Samples/oh" / kind).glob(f"oh_{name}_vl*.flac")):
            q = re.search(r"_vl(\d+)", f.stem)
            files.setdefault(int(q[1]), []).append(f.name[3:])
        lv = sorted(files)
        i = min(len(lv) - 1, int(v / 128 * len(lv)))
        if human:
            pool = files[lv[i]] if len(files[lv[i]]) > 1 else sum((files[k] for k in lv[max(0, i - 1):i + 2]), [])
            turn[p] = turn.get(p, -1) + 1
            f = pool[turn[p] % len(pool)]
        else:
            f = files[lv[int(len(lv) * .75)]][0]
        a = int(t * beat)
        for mic, g in MICS[kind]:
            path = repo / "Samples" / mic / kind / f"{mic}_{f}"
            if not path.exists():
                continue
            x = sample_raw(path)
            m = min(len(x), n - a)
            s = read(x, np.arange(m) * 2 ** (TUNE.get(p, 0) / 12))
            y[a:a + m] += s * g * ((v / 110) ** (.5 if human else 1.3))
    return y


@lru_cache(400)
def sample_raw(path):
    """여러 마이크의 시차를 지키려고 앞을 자르지 않는다."""
    x, sr = sf.read(path, always_2d=True)
    assert sr == SR
    return x if x.shape[1] == 2 else np.repeat(x, 2, 1)

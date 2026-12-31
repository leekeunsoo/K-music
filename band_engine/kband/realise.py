"""트랙마다 알맞은 녹음 악기로 연주해 저장한다. 연주가 그대로인 트랙은 다시 만들지 않는다."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import players as P, sampler as S
from .render import DRUMS, SR, TAIL, render

REPO = {"piano": ("SalamanderGrandPiano", "sal"), "bass": ("FingerBassYR", "ebass"), "nylon": ("SpanishClassicalGuitar", "nylon"),
        "steel": ("MetaSteelGuitar", "metar"), "electric": ("Emilyguitar", "emily"), "drums": ("VirtuosityDrums", "drums"),
        "vsco": ("VSCO2_CE", "vsco"), "vcsl": ("VCSL", "vcsl"), "accordion": ("ButtonAccordionHN", "hn")}
SECTION = {  # 트랙: (긴 소리, 짧은 소리, 자리 수, 금관인지)
    "violins": ("ViolinEnsSusVib", "ViolinEnsSpic", 2, False), "violins2": ("ViolinEnsSusVib", "ViolinEnsSpic", 2, False),
    "violas": ("ViolaEnsSusVib", "ViolaEnsSpic", 2, False), "celli": ("CelloEnsSusVib", "CelloEnsSpic", 2, False),
    "cello": ("CelloEnsSusVib", "CelloEnsSpic", 1, False), "basses": ("ContrabassSusVB", "ContrabassSpic", 2, False),
    "horns": ("FHornSus", "FHornStac", 3, True), "trombones": ("TromboneSus", "TromboneStac", 2, True)}
CODE = hashlib.sha256(b"".join((Path(__file__).parent / f).read_bytes() for f in ("players.py", "sampler.py", "realise.py", "render.py"))).hexdigest()
BASE = {"kick", "snare", "toms"}                       # 실제 드럼 아래에 계산한 몸통 울림을 옅게 깔아 무게를 더한다


def kind_of(name, style):
    if name in ("piano", "piano_lead"):
        return "piano"
    if name in ("bass", "nylon"):
        return name
    if name in ("strumL", "strumR"):
        return "steel"
    if name in ("chop", "mute"):
        return "electric"
    if name in ("kick", "snare", "hat", "cymbal", "toms"):
        return "drums"
    if name in SECTION or name in ("brass", "trumpet", "flute", "harp", "glock"):
        return "vsco"
    if name in ("lead", "clap", "perc"):
        return "vcsl"
    return "accordion" if name == "accordion" else None    # None이면 기존 악기(MuseScore General)


def norm(x):
    return x / (np.sqrt((x[np.abs(x).max(1) > np.abs(x).max() * .05] ** 2).mean()) + 1e-9)


def play(song, name, part, inst, work):
    kind, bpm, n = kind_of(name, song.style), song.bpm, int((song.seconds + TAIL) * SR)
    notes, seed = sorted(part.notes), sum(map(ord, name))
    if kind is None:
        return render(song, {name: part}, work)[name]
    r = S.cleared_repo(REPO[kind][0], Path(inst) / REPO[kind][1] / "r")
    z = lambda f: S.sfz(r, f + ".sfz")
    if kind == "drums":
        y = S.drums(r, notes, bpm, n, True, seed)
        return norm(y) + .45 * norm(P.body(notes, bpm, n)) if name in BASE else y
    if kind == "piano":
        out = []
        for t, d, p, v in notes:                           # 화음의 맨 위 음은 또렷하게, 안쪽은 여리게
            top = max(q for a, _, q, _ in notes if abs(a - t) < .04) if len(notes) < 400 else None
            out.append((t, d, p, int(min(127, v * (1.06 if top is None or p == top or p < 50 else .86)))))
        return S.keys(S.salamander(r), out, part.cc, bpm, n)
    if kind == "bass":
        return S.pluck(S.sfz(r, "Finger*.sfz"), notes, bpm, n, True, seed, mute=0)
    if kind == "nylon":
        return S.pluck(S.sfz(r, "*.sfz"), notes, bpm, n, True, seed, rel=.35)
    if kind == "steel":
        return P.strum(P.steel_bank(r), part.strokes, bpm, n, seed, 0 if name == "strumL" else 1)
    if kind == "electric":
        return P.amp(S.pluck(P.electric_zones(r), notes, bpm, n, True, seed, rel=.05, mute=name == "mute"))
    if kind == "accordion":
        return P.accordion(r, notes, part.cc, bpm, n, seed)
    if name == "lead":
        return P.solo(P.sax_zones(r, "Vibrato"), P.sax_zones(r, "Non-Vibrato"), notes, part.bend, part.cc, bpm, n, seed)
    if kind == "vcsl":
        return P.hands(r, notes, bpm, n, seed)
    if name == "glock":                                    # 이 녹음은 적힌 건반보다 한 옥타브 높게 울린다
        notes = [(t, d, p - 12.14, v) for t, d, p, v in notes]
    if name in ("harp", "glock"):
        return S.pluck(z("Harp" if name == "harp" else "Glockenspiel"), notes, bpm, n, False, seed, rel=1.2)
    if name in ("flute", "trumpet"):
        f = {"flute": "PiccoloSus" if song.style == "trot" else "FluteSusVib", "trumpet": "TrumpetSusVib"}[name]
        zones = z(f)
        top = max(q[1] for q in zones) + 2
        down = 12 if f == "PiccoloSus" else 0              # 피콜로도 한 옥타브 높게 울린다
        line = [(t, d, p - down if p - down <= top else p - down - 12, v) for t, d, p, v in notes]
        return S.sing(zones, line, bpm, n, seed, glide=.05, scoop=.25) * (P.curve(part.cc, bpm, n) / 110)[:, None]
    if name == "brass":                                    # 위는 트럼펫, 아래는 트롬본이 나눠 분다
        hi = [q for q in notes if q[2] >= 62]
        lo = [q for q in notes if q[2] < 62]
        y = P.section(z("TrumpetSus"), z("TrumpetStac"), hi, part.cc, bpm, n, seed, 2, brass=True) if hi else 0
        return y + (P.section(z("TromboneSus"), z("TromboneStac"), lo, part.cc, bpm, n, seed + 1, 2, brass=True) if lo else 0)
    long, short, seats, brass = SECTION[name]
    return P.section(z(long), z(short), notes, part.cc, bpm, n, seed, seats, brass=brass)


def job(a):
    song, name, part, inst, work = a
    key = hashlib.sha256(json.dumps([CODE, name, song.style, song.bpm, song.seconds, part.notes, part.cc, part.bend,
                                     [(t, c.name, c.tones, v, d, g) for t, c, v, d, g in part.strokes]]).encode()).hexdigest()[:20]
    f = work / f"{name}_{key}.npy"
    if not f.exists():
        x = play(song, name, part, inst, work / "midi")
        if not np.isfinite(x).all() or np.abs(x).max() < 1e-4:
            raise RuntimeError(f"{name} 트랙에서 소리가 나지 않음")
        for old in work.glob(f"{name}_*.npy"):
            if len(old.stem) == len(name) + 21:
                old.unlink()
        np.save(f, x.astype("f4"))
    return name, f


def realise(song, parts, inst, work, workers=4):
    work.mkdir(parents=True, exist_ok=True)
    todo = [(song, k, p, inst, work) for k, p in parts.items() if p.notes or p.strokes]
    todo.sort(key=lambda a: -len(a[2].notes) - 3 * len(a[2].strokes))
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(job, todo))

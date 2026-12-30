"""우리 반주 엔진(band_engine)으로 반주와, 바이올린이 노래 가락을 부르는 판을 만든다.

    python3 songs/하늘에닿는길/반주만들기.py 결과폴더 악기폴더 [mix | 악기 이름들]

A는 기존 악기(MuseScore General), B는 새 녹음 악기, C는 새 악기에 연주 표현까지 넣은 판이다. 가락, 편곡, 음량은 같다.
악기폴더 아래 vsco/r, sal/r, ebass/r, nylon/r, drums/r에 sampled_instruments.json의 저장소를 그 커밋으로 받아 둔다.
"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = ["band_engine", "kvocal"]
import numpy as np
import soundfile as sf
import k_score
from kband import check, mix as M, render as R, sampler as S
from kband.arrange import Arranger
from kband.song import Song
from kband.theory import voice

here, out = Path(__file__).parent, Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
song = Song(here / "반주악보.json")
abc = json.load(open("flash_engine/jobs/하늘에닿는길_1절_2026-12-30.json"))[0]["job"]["score"]
LATE = 2 * 4                                               # 반주는 전주가 두 마디 더 길다
score = k_score.parse(abc)
tune = [(s / 8 + LATE, d / 8, p) for s, d, p in score["notes"]]
for q, c in score["chords"]:                               # 두 악보의 화음이 같은지
    b = song.bars[q // 32 + 2]
    if 2 <= q // 32 < 36 and b.at(q % 32 / 8).name != c:
        raise ValueError(f"화음이 다름: {b.i + 1}마디 {c} {b.at(q % 32 / 8).name}")
for t, d, p in tune:                                       # 긴 음이 화음과 반음으로 부딪히는지
    c = song.bars[int(t // 4)].at(t % 4)
    if d >= .75 and p % 12 not in c.tones and (p - 1) % 12 in c.tones:
        print("가락 충돌", int(t // 4) + 1, t % 4 + 1, p, c.name)

R.PATCH["ballad"].update(mid=(25, 48), midlow=(30, 48), choir=(0, 52), lead=(0, 40), harm=(0, 40))
T = M.MIX["ballad"]
T.update(lead=(-15.5, 0, .3, 180, [("pk", 3000, 1.5, 1), ("hs", 7000, -2, .7)], 2.2),
         harm=(-23, .25, .4, 200, [("hs", 7000, -3, .7)], 2),
         mid=(-21, -.25, .4, 260, [("pk", 1100, 2.5, .7)], 1.5), midlow=(-21.5, .12, .4, 200, [("pk", 900, 2.5, .7)], 1.5),
         choir=(-25, 0, .5, 220, [("pk", 1000, 2, .7)], 1.5))
T["bass"] = (-14.8, 0, 0, 38, [("pk", 95, 2, 1), ("pk", 260, -1, 1), ("pk", 800, 4, 1)], 4)
T["piano"] = (-20.5, -.12, .22, 60, [("pk", 1200, 1.5, .8)], 1.8)
T["piano_lead"] = (-20, -.06, .3, 120, [], 1.6)
T["kick"] = (-18.5, *T["kick"][1:])
PAN = dict(nylon=.18, cello=-.1, celli=-.1, violas=.12, violins=-.25, violins2=.25, strumL=-.5, strumR=.5, hat=.15, flute=-.15, harp=.3)
for k, v in PAN.items():
    T[k] = (T[k][0], v, *T[k][2:])
M.WIDE["ballad"] = 0.75                                    # 옆으로 벌리지 않고 가운데부터 채운다

arr = Arranger(song)
mid = low = None
for b in song.bars:                                        # 가운데를 채우는 현 여섯 성부와 후렴 합창
    if b.energy < .55 or b.n == 1:
        continue
    for s, d, c in b.chords:
        mid = voice(c, 74, 3, mid)
        low = voice(c, 65, 3, low)
        for p in mid:
            arr.note("mid", b.t + s, d * 1.02, p, 70 + 26 * b.energy, 9)
        for p in low:
            arr.note("midlow", b.t + s, d * 1.02, p, 70 + 26 * b.energy, 9)
        if b.energy >= .95:
            for p in voice(c, 69, 4):
                arr.note("choir", b.t + s, d * 1.02, p, 92, 12)
    for tr in ("mid", "midlow"):
        arr.swell(tr, b.t, 4, 62 + 50 * b.energy, 74 + 52 * b.energy)
arr.run()

harm = []                                                  # 후렴 뒤쪽 절반에서 가락 아래를 받치는 화음
half = next(b for b in song.bars if b.sec == "후렴2").t
for t, d, p in tune:
    if t >= half:
        c = song.bars[int(t // 4)].at(t % 4)
        q = next(x for x in range(p - 3, p - 12, -1) if x % 12 in c.tones)
        harm.append((t, d, q, 78))
lead = [(t, d, p, 104 if t >= half - 32 else 84) for t, d, p in tune]
I = Path(sys.argv[2])
repo = lambda name, d: S.cleared_repo(name, I / d / "r")
n = int((song.seconds + R.TAIL) * R.SR)
for name, notes in (("lead", lead), ("harm", harm)):
    for t, d, p, v in notes:
        arr.note(name, t, d * .98, p, v, 4)
KIT = ("kick", "snare", "hat", "cymbal", "toms")
NEW = ("piano", "piano_lead", "bass", "nylon", "flute", "lead", "harm", *KIT)
LEGATO = {"violins": "ViolinEnsSusVib.sfz", "violins2": "ViolinEnsSusVib.sfz", "cello": "CelloEnsSusVib.sfz"}
ALL = [k for k in arr.p if arr.p[k].notes]


def touch(notes):
    """피아노 화음에서 맨 위 음은 또렷하게, 안쪽 음은 여리게 친다."""
    out = []
    for t, d, p, v in notes:
        top = max(q for a, _, q, _ in notes if abs(a - t) < .04)
        out.append((t, d, p, int(min(127, v * (1.08 if p == top or p < 50 else .84)))))
    return out


def written(track):
    return sorted((t, d, p - (12 if track == "violins2" else 0), l[1]) for l in song.lines if track in l[0] for t, d, p, _ in l[2] if p)


def swell(name, y):
    cc = sorted((t, v) for t, c, v in arr.p[name].cc if c == 11)
    beat = 60 / song.bpm * R.SR
    return y * ((np.interp(np.arange(n), [t * beat for t, _ in cc], [v for _, v in cc]) / 110) ** 1.6)[:, None]


def play(name, human):
    """새 악기. human이면 연주 표현까지 넣는다."""
    notes, bpm = sorted(arr.p[name].notes), song.bpm
    if name in KIT:
        return S.drums(repo("VirtuosityDrums", "drums"), notes, bpm, n, human)
    if name in ("piano", "piano_lead"):
        return S.keys(S.salamander(repo("SalamanderGrandPiano", "sal")), touch(notes) if human else notes, arr.p[name].cc, bpm, n)
    if name == "bass":
        return S.pluck(S.sfz(repo("FingerBassYR", "ebass"), "Finger*.sfz"), notes, bpm, n, human, 4, mute=1)
    if name == "nylon":
        return S.pluck(S.sfz(repo("SpanishClassicalGuitar", "nylon"), "*.sfz"), notes, bpm, n, human, 5, rel=.35)
    vs = repo("VSCO2_CE", "vsco")
    if name in LEGATO:
        return swell(name, S.sing(S.sfz(vs, LEGATO[name]), written(name), bpm, n, len(name), glide=.05, scoop=0))
    v = S.sfz(vs, "FluteExpVib.sfz" if name == "flute" else "SViolinVib.sfz")
    line = written("flute") if name == "flute" else lead if name == "lead" else harm
    if not human:
        return S.sing(v, [(t, d * .94, p, q) for t, d, p, q in line], bpm, n, 3, glide=.01, scoop=0)
    return S.sing(v, line, bpm, n, 1, scoop=.3 if name == "flute" else .6)


def make(job):
    """악기 하나씩 소리를 내어 저장한다(메모리를 아끼려고 한꺼번에 들고 있지 않는다)."""
    name, ver = job
    if ver == "A" and (out / f"{name}@A.npy").exists() and "처음부터" not in sys.argv:
        return
    x = R.render(song, {name: arr.p[name]}, out / "tracks")[name] if ver == "A" else play(name, ver == "C")
    np.save(out / f"{name}@{ver}.npy", x.astype("f4"))


def stem(name, ver):
    if ver == "C" and (name in NEW or name in LEGATO):
        return f"{name}@C.npy"
    return f"{name}@B.npy" if ver == "B" and name in NEW else f"{name}@A.npy"


def finish(job):
    ver, sung = job
    name = f"{ver}_" + {"A": "기존악기", "B": "새악기", "C": "새악기와_연주표현"}[ver] + ("" if sung else "_반주만")
    stems = {k: np.load(out / stem(k, ver), mmap_mode="r") for k in ALL if sung or k not in ("lead", "harm")}
    y, _ = M.mix(song, stems, arr.fx)
    wav, mp3 = out / f"{name}.wav", out / f"하늘에닿는길_2차_{name}.mp3"
    sf.write(wav, y, R.SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", "-metadata", f"title={song.title} {name}", mp3], check=True)
    return name, check.report(song, arr.p, y, mp3)


if __name__ == "__main__":
    what = sys.argv[3:]                                    # 비우면 전부. 악기 이름을 적으면 그 악기만 다시 낸다. mix면 섞기만
    jobs = [(k, "A") for k in ALL] + [(k, v) for v in "BC" for k in NEW] + [(k, "C") for k in LEGATO]
    if what != ["mix"]:
        with ProcessPoolExecutor(3) as ex:
            print(len(list(ex.map(make, [j for j in jobs if not what or j[0] in what]))), "악기 소리")
    with ProcessPoolExecutor(3) as ex:
        for name, rep in ex.map(finish, [("C", True), ("B", True), ("A", True), ("C", False)]):
            print(name, json.dumps(rep, ensure_ascii=False), flush=True)

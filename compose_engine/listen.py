"""가락을 악기로 연주하고 자체 반주 엔진(K-BAND)의 반주와 섞어 MP3로 만든다. 사람 목소리는 내지 않는다."""
import json
import shutil
import subprocess
import sys

import numpy as np

LEAD = {"남": (66, "테너 색소폰"), "여": (40, "바이올린(실제 녹음)")}
LEVEL = {"trot": -11.5, "ballad": -12.0}


def lead(arr, tune):
    """가락 연주: 음 사이를 미끄러지고, 긴 음은 떨고, 꺾기 표시가 있는 음은 윗음을 스쳐 되돌아온다."""
    part, ms, end = arr.p["lead"], arr.ms, None
    for t, d, p, _, _, _, tech in tune.notes():
        t, d = t / 4, d / 4
        tied = end is not None and t - end[0] < .05
        base = {"여리게": 80, "세게": 112}.get(tech, 98)
        arr.note("lead", t, d * (1.01 if tied else .97), p, base, 4)
        start = 0
        if tied and end[1] != p:
            start = max(-1.6, min(1.6, (end[1] - p) * .5))
        elif not tied or tech == "밀어올림":
            start = -.9
        n = 5
        for i in range(n + 1):
            part.bend.append((t - 6 * ms + 90 * ms * i / n, start * (1 - i / n) ** 1.5))
        if tech == "꺾기" and d >= .45:
            a = t + d * .45
            for x, b in ((0, 0), (25, 1.0), (60, 1.7), (95, 1.0), (125, 0), (165, -.35), (210, 0)):
                part.bend.append((a + x * ms, b))
        part.cc += [(t, 1, 0)]
        if tech == "떨림" or d >= 1.5:
            for i in range(5):
                part.cc.append((t + d * (.3 + .12 * i), 1, 18 + 13 * i))
        if d >= 1:
            arr.swell("lead", t, d, 98, 122)
            part.cc.append((t + d * .99, 11, 104))
        else:
            part.cc.append((t - .01, 11, 110))
        end = (t + d, p)


def make(tune, folder, band_dir, instruments):
    """instruments는 K-BAND의 get_instruments.sh로 받은 악기 폴더."""
    sys.path.insert(0, str(band_dir.resolve()))
    import soundfile as sf
    from kband import mix as BM, render as R, sampler as S
    from kband.arrange import Arranger
    from kband.check import clashes
    from kband.realise import realise
    from kband.song import Song
    from make import credits
    song = Song(folder / "반주악보.json")
    loud = [s.name for s in tune.secs if s.kind in ("후렴", "맺음")]
    song.edits.append(dict(track="lead", sections=loud, gain=2.5))   # 후렴에서 반주가 커지는 만큼 가락도 키운다
    arr = Arranger(song).run()
    prog, inst = LEAD[tune.voice]
    lead(arr, tune)
    R.PATCH[tune.style]["lead"] = (0, prog)
    BM.MIX[tune.style]["lead"] = (LEVEL[tune.style], 0, .22, 110, [("pk", 2600, 2, .9)], 2)
    work = folder / "tracks"
    stems = realise(song, {k: p for k, p in arr.p.items() if k != "lead" or tune.voice == "남"}, instruments, work)
    if tune.voice == "여":                                   # 바이올린은 실제 녹음으로, 음 사이를 미끄러지며 잇는다
        repo = S.cleared_repo("VSCO2_CE", instruments / "vsco" / "r")
        line = [(t / 4, d / 4, p, {"여리게": 80, "세게": 112}.get(tech, 98)) for t, d, p, _, _, _, tech in tune.notes()]
        x = S.sing(S.sfz(repo, "SViolinVib.sfz"), line, song.bpm, int((song.seconds + R.TAIL) * R.SR), 1)
        stems["lead"] = work / "lead_take.npy"
        np.save(stems["lead"], x.astype("f4"))
    y, dry = BM.mix(song, stems, arr.fx)
    mp3 = folder / f"{tune.title}.mp3"
    sf.write(folder / "mix.wav", y, R.SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", folder / "mix.wav", "-b:a", "192k", "-metadata", f"title={tune.title}",
                    "-metadata", "comment=" + credits(tune.style, list(stems) + ["glock"]), mp3], check=True)
    beat = 60 / song.bpm * R.SR
    span = {s.name: (int(s.bar * 4 * beat), int((s.bar + s.bars) * 4 * beat)) for s in tune.secs}
    top, rest = np.load(dry["lead"], mmap_mode="r"), np.zeros((len(y), 2), "f4")
    for k, f in dry.items():
        if k != "lead":
            rest += np.load(f, mmap_mode="r")
    level = {k: round(BM.loud(y[a:z]), 1) for k, (a, z) in span.items()}
    gap = {s.name: round(BM.loud(np.array(top[slice(*span[s.name])], float)) - BM.loud(rest[slice(*span[s.name])].astype(float)), 1)
           for s in tune.secs if s.lines}
    hit = clashes(song, arr.p)
    rep = dict(가락악기=inst, 전체크기=round(BM.loud(y), 1), 최고점=round(20 * np.log10(np.abs(y).max()), 2), 부분별크기=level,
               가락이_반주보다_큰_정도=gap, 화음충돌=[c for c in hit if c[0] != "lead"], 가락충돌=[c for c in hit if c[0] == "lead"])
    (folder / "소리점검.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(work)
    (folder / "mix.wav").unlink()
    return rep

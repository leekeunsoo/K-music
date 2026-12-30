"""가락을 악기로 연주하고 자체 반주 엔진(K-BAND)의 반주와 섞어 MP3로 만든다. 사람 목소리는 내지 않는다."""
import json
import subprocess
import sys

import numpy as np

LEAD = {"남": (66, "테너 색소폰"), "여": (40, "바이올린")}
KEEP = False                                                 # 시험할 때 가락만 따로 남긴다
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


def make(tune, folder, band_dir):
    sys.path.insert(0, str(band_dir.resolve()))
    import soundfile as sf
    from kband import mix as BM, render as R
    from kband.arrange import Arranger
    from kband.check import clashes
    from kband.song import Song
    from kband.theory import pc
    path = folder / "반주악보.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    song = Song(path)
    kind = {s["name"]: s["kind"] for s in spec["sections"]}
    key = {s["name"]: pc(s["key"]) for s in spec["sections"]}
    names = [b.sec for b in song.bars]
    for b in song.bars:                                      # K-BAND는 번호 없는 이름으로 편성을 고른다
        b.sec, b.next_sec = kind[b.sec], kind.get(b.next_sec)

    class Mine(Arranger):
        def gliss(self, t, *a, **k):                         # 전조한 뒤에는 새 조의 음계로 훑는다
            keep, self.s.key = self.s.key, key[names[min(len(names) - 1, int(t // 4) + 1)]]
            super().gliss(t, *a, **k)
            self.s.key = keep

    arr = Mine(song).run()
    band = [k for k in arr.p if arr.p[k].notes]
    prog, inst = LEAD[tune.voice]
    lead(arr, tune)
    R.PATCH[tune.style]["lead"] = (0, prog)
    BM.MIX[tune.style]["lead"] = (LEVEL[tune.style], 0, .22, 110, [("pk", 2600, 2, .9)], 2)
    stems = {}
    for k in [k for k in arr.p if arr.p[k].notes]:            # 긴 곡은 악기 소리를 디스크에 두고 읽어 메모리를 아낀다
        np.save(folder / "tracks.npy", R.render(song, {k: arr.p[k]}, folder / "tracks")[k].astype("f4"))
        (folder / "tracks.npy").rename(folder / "tracks" / f"{k}.npy")
        stems[k] = np.load(folder / "tracks" / f"{k}.npy", mmap_mode="r")
    env = np.full(len(stems["lead"]), 1.0)                    # 후렴에서 반주가 커지는 만큼 가락도 키운다
    for s in tune.secs:
        if s.kind in ("후렴", "맺음"):
            a, z = (int(x * 4 * 60 / song.bpm * R.SR) for x in (s.bar, s.bar + s.bars))
            env[a:z] = 10 ** (2.5 / 20)
    if KEEP:
        sf.write(folder / "lead.wav", stems["lead"], R.SR)
    stems["lead"] = stems["lead"] * env[:, None]
    y, done = BM.mix(song, stems, arr.fx)
    mp3 = folder / f"{tune.title}.mp3"
    sf.write(folder / "mix.wav", y, R.SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", folder / "mix.wav", "-b:a", "192k", "-metadata", f"title={tune.title}", mp3], check=True)
    beat = 60 / song.bpm * R.SR
    level = {}
    for s in tune.secs:
        level[s.name] = round(BM.loud(y[int(s.bar * 4 * beat):int((s.bar + s.bars) * 4 * beat)]), 1)
    rest = sum(v for k, v in done.items() if k != "lead")
    gap = {}
    for s in tune.secs:
        if s.lines:
            a, z = int(s.bar * 4 * beat), int((s.bar + s.bars) * 4 * beat)
            gap[s.name] = round(BM.loud(done["lead"][a:z]) - BM.loud(rest[a:z]), 1)
    rep = dict(가락악기=inst, 전체크기=round(BM.loud(y), 1), 최고점=round(20 * np.log10(np.abs(y).max()), 2), 부분별크기=level,
               가락이_반주보다_큰_정도=gap, 화음충돌=[c for c in clashes(song, {k: arr.p[k] for k in band})], 가락충돌=clashes(song, {"lead": arr.p["lead"]}))
    (folder / "소리점검.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    import shutil
    shutil.rmtree(folder / "tracks")
    (folder / "mix.wav").unlink()
    return rep

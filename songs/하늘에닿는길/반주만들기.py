"""우리 반주 엔진(band_engine)으로 반주와, 피아노·플루트로 노래 가락을 얹은 판을 만든다.

    python3 songs/하늘에닿는길/반주만들기.py 결과폴더      (저장소 맨 위에서)
"""
import json, subprocess, sys
from pathlib import Path
sys.path[:0] = ["band_engine", "kvocal"]
import numpy as np
import soundfile as sf
import k_score
from kband import check, mix as M, render as R
from kband.arrange import Arranger
from kband.song import Song

here, out = Path(__file__).parent, Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
song = Song(here / "반주악보.json")
abc = json.load(open("flash_engine/jobs/하늘에닿는길_1절_2026-12-30.json"))[0]["job"]["score"]
LATE = 2 * 4                                               # 반주는 전주가 두 마디 더 길다
tune = [(s / 8 + LATE, d / 8, p, False) for s, d, p in k_score.parse(abc)["notes"]]
R.PATCH["ballad"].update(guide_piano=(0, 0), guide_flute=(0, 73))
M.MIX["ballad"].update(guide_piano=(-17.5, 0, .2, 150, [("pk", 2500, 3, 1)], 2), guide_flute=(-18.5, 0, .3, 200, [("pk", 2500, 2, 1)], 2))
song.lines += [(["guide_piano"], 100, tune), (["guide_flute"], 100, tune)]

# 가락과 화음이 긴 음에서 반음으로 부딪히는지 본다
for t, d, p, _ in tune:
    c = song.bars[int(t // 4)].at(t % 4)
    if d >= .75 and p % 12 not in c.tones and (p - 1) % 12 in c.tones:
        print("가락 충돌", t // 4 + 1, t % 4 + 1, p, c.name)

arr = Arranger(song).run()
stems = R.render(song, arr.p, out / "tracks")
for name, use in (("반주만", False), ("가락을_얹은_판", True)):
    y, _ = M.mix(song, {k: v for k, v in stems.items() if use or not k.startswith("guide")}, arr.fx)
    wav, mp3 = out / f"{name}.wav", out / f"하늘에닿는길_{name}.mp3"
    sf.write(wav, y, R.SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", "-metadata", f"title={song.title} {name}", mp3], check=True)
    rep = check.report(song, {k: v for k, v in arr.p.items() if use or not k.startswith("guide")}, y, mp3)
    print(name, json.dumps(rep, ensure_ascii=False))

"""가사가 들리는지 검사한다. 한 줄씩 잘라 따로 받아 적어, 앞뒤 문맥으로 넘겨짚는 것을 줄인다.

    python3 hear_lines.py 보컬만.wav 줄시각.json     # [["가사", 시작초, 끝초], ...]

faster-whisper가 필요하다. 90%보다 낮으면 사용자에게 들려주지 않는다. 최종 합격은 사람의 귀로 정한다.
"""
import difflib
import json
import re
import sys


def main(path, times):
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    m = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu", compute_type="int8")
    y, r = decode_audio(path, sampling_rate=16000), []
    for line, a, b in json.load(open(times)):
        x = y[int(max(0, a - .4) * 16000):int((b + .4) * 16000)]
        h = "".join(g.text for g in m.transcribe(x, language="ko", beam_size=5, temperature=0)[0])
        p, q = (re.sub("[^가-힣]", "", t) for t in (line, h))
        s = sum(k.size for k in difflib.SequenceMatcher(None, p, q, autojunk=False).get_matching_blocks()) / len(p)
        r.append(s)
        print(f"{s:4.0%} {line} → {h.strip()}")
    print(f"평균 {sum(r) / len(r):.0%}")
    return sum(r) / len(r)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]) < .9)

"""지은 부분 하나를 악보만 보고 채점한다(낮을수록 좋음). 귀로 듣는 평가가 아니며, 뻔히 나쁜 가락을 거르는 자이다."""
import numpy as np


def away(x, lo, hi):
    return max(0., lo - x, x - hi)


def judge(kind, lines, sp):
    """항목별 벌점."""
    ps = [np.array(ln.pitch) for ln in lines]
    iv = np.concatenate([np.diff(p) for p in ps if len(p) > 1])
    allp = np.concatenate(ps)
    w = np.concatenate([np.array(ln.dur, float) for ln in lines])
    top = allp.max()
    tops = [i for i, p in enumerate(ps) if p.max() == top]
    turn = np.mean([np.sum(np.diff(np.sign(np.diff(p)[np.diff(p) != 0])) != 0) / max(1, len(p) - 2) for p in ps])
    share = max(np.bincount(allp - allp.min(), weights=w)) / w.sum()
    r = {
        "같은 음 읊기": 6 * away(float(np.mean(iv == 0)), 0, .24),
        "걷는 음의 비율": 4 * away(float(np.mean((np.abs(iv) <= 2) & (iv != 0))), .42, .72),
        "음의 가짓수": .5 * away(len(set(allp.tolist())), 6 if len(lines) > 2 else 4, 9),
        "음역": .35 * away(int(top - allp.min()), 9 if len(lines) > 2 else 6, 14),
        "굴곡": 5 * away(float(turn), .25, .6),
        "한 음에 머묾": 6 * away(float(share), 0, .3),
    }
    if kind == "후렴":
        first = np.diff(ps[0])
        r["첫 줄의 도약"] = 1.2 * (np.abs(first).max() < 5) + .6 * (np.abs(first).max() > 9)
        r["절정의 자리"] = .8 * (len(tops) > 2) + 1.2 * (tops[0] == 0)
        r["절정의 길이"] = .8 * (max(ln.dur[k] for ln in lines for k in range(len(ln.pitch)) if ln.pitch[k] == top) < 4)
        r["첫 음의 높이"] = .25 * away(float(np.mean(ps[0])), float(np.mean(allp)) - 1.5, 99)
    return r


def contrast(verse, chorus):
    """후렴이 절보다 넉넉히 높은지."""
    m = lambda ls: float(np.average(np.concatenate([l.pitch for l in ls]), weights=np.concatenate([l.dur for l in ls])))
    return 1.0 * away(m(chorus) - m(verse), 4.5, 9)

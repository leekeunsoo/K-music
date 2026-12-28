"""줄 끝 꺾기와 쉼 줄이기: 고친 악보의 보컬에 꾸밈음을 더한다. 음은 C장조·A단조의 5음 음계 안에서만 더한다.

    from ornament import add
    새악보 = add(악보, 가사)

합격곡과 기준곡은 1분에 꺾기 9~27번, k_score로 고친 악보는 5번이어서 너무 밋밋했다. 이 처리를 넣은 노래는 17~22번이었다.
"""
import k_lyric
import k_score as K

PENTA = {0, 2, 4, 7, 9}


def step(p, d):
    p += d
    while p % 12 not in PENTA:
        p += d
    return p


def add(abc, lyrics):
    P = K.parse(abc)
    N = [list(n) for n in P["notes"]]
    spans = K.assign(N, [len(k_lyric.pronounce(l)["syllables"]) for l in K.lyric_lines(lyrics)])
    out = []
    for i, (a, b) in enumerate(spans):
        ns = [list(n) for n in N[a:b]]
        gap = (N[b][0] if b < len(N) else P["bars"] * K.BAR) - ns[-1][0] - ns[-1][1]
        if gap > 16:                                    # 쉼이 길면 끝 음을 조금 더 끈다
            ns[-1][1] += min(6, gap - 12) // 2 * 2
        s, d, p = ns[-1]
        if d >= 10:                                     # 줄 끝: 본음, 이웃음 살짝, 본음
            m = max(4, d // 4 * 2)
            ns[-1:] = [[s, m, p], [s + m, 2, step(p, -1 if i % 2 else 1)], [s + m + 2, d - m - 2, p]]
        if i % 2 and len(ns) > 5:                       # 두 줄에 한 번, 가운데 긴 음 끝도 살짝 올린다
            k = max(range(1, len(ns) - 3), key=lambda q: ns[q][1])
            s, d, p = ns[k]
            if d >= 6:
                ns[k:k + 1] = [[s, d - 2, p], [s + d - 2, 2, step(p, 1)]]
        out += ns
    return K.write(abc, out)

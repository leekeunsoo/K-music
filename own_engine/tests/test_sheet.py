import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import midi_score as M, sheet


def test_sheet_keeps_every_note(tmp_path):
    f = str(tmp_path / "a.mid"); M.write(f, M.EXAMPLE_NOTES, 76)
    ns = M.pick(M.read(f))["notes"]
    got = []
    for b, items in enumerate(sheet.bars(ns, [dict(text="가", end=False)] * len(ns), 8)):
        assert sum(i["d"] for i in items) == 16
        for i in items:
            if i["p"] is not None and i["t1"]:
                got[-1][1] += i["d"]
            elif i["p"] is not None:
                got.append([b * 16 + i["a"], i["d"], i["p"]])
    assert [(g[0] * 120, g[2]) for g in got] == [(n[0], n[2]) for n in ns]
    assert all(abs((g[0] + g[1]) * 120 - n[1]) <= 60 for g, n in zip(got, ns))

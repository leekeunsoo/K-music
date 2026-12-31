import sys;sys.path.insert(0,'/root/run/band/band_engine')
from pathlib import Path
import json,time
from kband.song import Song
from kband.arrange import Arranger
from kband import realise as R
from kband.theory import near
from kband.mix import strip
if __name__=='__main__':
    t0=time.time();s=Song('/root/run/song.json');a=Arranger(s).run();p=a.p
    # 후렴의 높은 현: 노래를 가리지 않게 화음의 한 음을 길게 끌며 마디마다 가까운 음으로 옮긴다
    last=79
    for b in s.bars:
        if b.energy<.62 or b.kind in('전주','맺음'):continue
        for q,d,c in b.chords:
            last=min((near(x,last) for x in c.tones[:3] if 72<=near(x,last)<=84),key=lambda k:(k==last and .5)+abs(k-79)*.3+abs(k-last),default=79)
            a.note('violins',b.t+q,d*1.01,last,88,7);a.note('violins2',b.t+q,d*1.01,near(c.tones[1],last-5),84,7)
        for t in('violins','violins2'):a.swell(t,b.t,4,80 if b.energy<.9 else 96,100 if b.energy<.9 else 116)
    keep=('strumL','strumR','nylon','piano','violins','violins2','violas','celli')
    P={k:p[k] for k in keep}
    if len(sys.argv)>1: print({k:(len(v.notes),len(v.strokes)) for k,v in P.items()});sys.exit()
    st=R.realise(s,P,'/root/run/inst',Path('/root/run/bandout'));print(time.time()-t0)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: print(list(ex.map(strip,[(s,k,f) for k,f in st.items()])))
    print(time.time()-t0)

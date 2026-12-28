"""엔진이 쓴 악보(ABC)를 부르게 하기 전에 채점한다. 엇박, 말하듯 짧은 음, 음역, 글자 수, 첫 소절을 본다.

사용: from melody_select import rate; 점수, 옮길_반음, 특징 = rate(abc, "m" 또는 "f", 가사_글자수, 첫_소절_글자수)
악보의 노래 음은 남녀 모두 실제보다 한 옥타브 높게 적혀 있어 12를 빼고 본다.
hook(abc)는 후렴이 1절보다 얼마나 올라가는지(lift, top 반음)와 가락 되풀이(rep)를 잰다.
점수는 거르는 용도이며, 합격은 사람이 듣고 정한다.
"""
import re,statistics as st
B={'C':60,'D':62,'E':64,'F':65,'G':67,'A':69,'B':71}
M={'C':0,'G':1,'D':2,'A':3,'E':4,'B':5,'F#':6,'C#':7,'F':-1,'Bb':-2,'Eb':-3,'Ab':-4,'Db':-5,'Gb':-6,'Cb':-7}
m={'A':0,'E':1,'B':2,'F#':3,'C#':4,'G#':5,'D#':6,'A#':7,'D':-1,'G':-2,'C':-3,'F':-4,'Bb':-5,'Eb':-6,'Ab':-7}
def sig(k):
    minor=k.endswith('m');t=k[:-1] if minor else k;n=(m if minor else M).get(t,0)
    return {c:1 for c in 'FCGDAEB'[:n]} if n>=0 else {c:-1 for c in 'BEADGCF'[:-n]}
def parse(abc):
    k=re.search(r'^K:\s*(\S+)',abc,re.M).group(1);acc=sig(k);U=32/int(re.search(r'^L:1/(\d+)',abc,re.M).group(1));sec='';v=None;out=[];nb=0;first=True
    for l in abc.split('K:',1)[1].split('\n')[1:]:
        if l.startswith('%'):sec=l[1:].strip();continue
        if l.startswith('V:'):v=l[2:].strip().split()[0];continue
        if re.match(r'^[A-Z]:',l) or v!='Vocal':continue
        l=re.sub(r'"[^"]*"','',l)
        for bar in l.strip().strip('|').split('|'):
            pos=0;a={}
            for q in re.finditer(r"([\^_=]*)([A-Ga-gzZ])([,']*)(\d*)(/?\d*)(-?)",bar):
                x,n,o,d,sl,t=q.groups();ln=(int(d) if d else 1)*U
                if sl:ln/=int(sl[1:] or 2)
                if n=='Z':nb+=(int(d) if d else 1)-1;continue
                if n!='z':
                    N=n.upper()
                    if x:a[N]=x.count('^')-x.count('_')
                    p=B[N]+(12 if n.islower() else 0)+12*(o.count("'")-o.count(','))+a.get(N,acc.get(N,0))
                    if out and out[-1][4] and out[-1][3]==p:out[-1][2]+=ln;out[-1][4]=t
                    else:out.append([sec,pos,ln,p,t,nb*32+pos])
                else:out.append([sec,pos,ln,None,'',nb*32+pos])
                pos+=ln
            nb+=1
    return k,out
def rate(abc,sex,syl,first_syl):
    k,n=parse(abc);off,LO,HI,VM=(12,48,67,53) if sex=='m' else (12,55,72,61)
    a=[e for e in n if e[3] is not None]
    ver=[e for e in a if e[0]=='verse'];cho=[e for e in a if e[0]=='chorus']
    if len(ver)<20 or len(cho)<20:return -99,0,{}
    secs={e[0] for e in a};p=lambda x:[e[3]-off for e in x]
    st0=[b for q,b in zip([None]+n,n) if b[3] is not None and (q is None or q[3] is None)]
    # 첫 소절: 첫 음부터 첫 쉼표까지
    i=next(j for j,e in enumerate(n) if e[0]=='verse' and e[3] is not None);ph=[]
    for e in n[i:]:
        if e[3] is None:break
        ph.append(e)
    f=lambda x:sum(e[1]%8!=0 for e in x)/len(x);pv,pc=p(ver),p(cho)
    s=6*min(f(ver),.75)+4*min(f(cho),.75)+4*sum(e[2]<=4 for e in ver)/len(ver)+3*sum(e[1]!=0 for e in st0)/len(st0)+3*min(sum(x==y for x,y in zip(pv,pv[1:]))/len(pv),.35)
    s-=abs(len(a)-syl*1.03)/12+(0 if 'bridge' in secs else 1.5)
    s+=1.5*(ph[0][1]>=4)-min(3,abs(len(ph)-first_syl)*.4)
    best=(-99,0)
    for t in range(-6,7):
        lo,hi=min(p(a))+t,max(p(a))+t;q=s-max(0,LO-lo)*2-max(0,hi-HI)*3-abs(st.median(pv)+t-VM)*.4-abs(st.median(pc)-st.median(pv)-6)*.3-max(0,LO+3-(st.median(p(ph))+t))*.6-.1*abs(t)
        best=max(best,(q,t))
    return round(best[0],2),best[1],dict(key=k,lo=min(p(a)),hi=max(p(a)),vm=st.median(pv),cm=st.median(pc),off=round(f(ver),2),n=len(a),first=[(e[1],e[2],e[3]-off) for e in ph][:12])

import numpy as np
def hook(abc):
    k,n=parse(abc);S=[]
    for e in n:
        if not S or S[-1][0]!=e[0]:S.append((e[0],[]))
        S[-1][1].append(e)
    v=[e for s,x in S if s=='verse' for e in x if e[3]];c=next(x for s,x in S if s=='chorus');cc=[e for e in c if e[3]]
    pv=np.array([e[3] for e in v]);pc=np.array([e[3] for e in cc]);b0=int(c[0][5]//32);bars={}
    for e in cc:bars.setdefault(int(e[5]//32)-b0,set()).add((int(e[1]//4),e[3]%12))
    N=max(bars)+1;J=lambda a,b:len(a&b)/max(1,len(a|b));rep=max([np.mean([J(bars.get(i,set()),bars.get(i+h,set())) for i in range(h)]) for h in(2,4) if N>=h*2] or [0])
    return dict(lift=float(np.median(pc)-np.median(pv)),top=int(pc.max()-np.median(pv)),long=round(float(np.mean([e[2]>=8 for e in cc])),2),same=round(float(np.mean(np.diff(pc)==0)),2),vsame=round(float(np.mean(np.diff(pv)==0)),2),vrange=int(np.percentile(pv,95)-np.percentile(pv,5)),leap=round(float(np.mean(abs(np.diff(pc))>=5)),2),rep=round(float(rep),2),bars=N)

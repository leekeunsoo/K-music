import sys,numpy as np,soundfile as S,parselmouth as pm
from scipy.signal import butter,sosfiltfilt
n=sys.argv[1];x,r=S.read(f'/root/run/st/htdemucs/{n}/vocals.wav');m=x.mean(1);h=r//100
e=10*np.log10((m[:len(m)//h*h].reshape(-1,h)**2).mean(1)+1e-9);top=np.percentile(e,95);on=e>top-25
# 소절: 0.3초 넘는 빈틈으로 나눔
g=[];s=None;q=0
for i,v in enumerate(on):
    if v:
        if s is None:s=i
        l=i
    elif s is not None and i-l>30:
        if l-s>60:g.append((s,l))
        s=None
# 소절 끝 감쇠
T=[]
for s,l in g:
    w=e[l-30:l+60];
    if len(w)<90:continue
    p=w[:31].max();a=np.where(w[:]>p-8)[0].max();
    f=lambda k:next((j-a for j in range(a,len(w)) if w[j]<p-k),None)
    if f(20) and f(30):T.append((f(20),f(30)))
print('==',n,'소절',len(g),'길이 %.1f초'%(np.mean([l-s for s,l in g])/100),'끝나고 -20/-30dB까지 ms',np.round(np.median(T,0)*10),len(T))
print(' 소절끼리 크기차 std %.1f, 소절 안 크기 변화 std %.1f, 전체 p10-p95 %.1f'%(np.std([e[s:l].mean() for s,l in g]),np.mean([e[s:l].std() for s,l in g]),np.percentile(e[on],95)-np.percentile(e[on],10)))
# 숨소리: 소절 앞 0.6초에서 1.5~8k가 있고 음높이 없는 소리
b=sosfiltfilt(butter(4,[1500,8000],'band',fs=r,output='sos'),m);eb=10*np.log10((b[:len(b)//h*h].reshape(-1,h)**2).mean(1)+1e-9);tb=np.percentile(eb,95)
br=[eb[max(0,s-45):max(1,s-3)].max()-tb for s,l in g if s>50];print(' 소절 앞 숨(고음부) dB 중앙 %.1f, -30dB 넘는 비율 %.0f%%'%(np.median(br),100*np.mean(np.array(br)>-30)))
snd=pm.Sound(m,r).resample(16000);p=snd.to_pitch_ac(.01,110,voicing_threshold=.5,pitch_ceiling=900);f=p.selected_array['frequency'];st=np.where(f>0,12*np.log2(np.maximum(f,1)/440)+69,np.nan)
hn=snd.to_harmonicity_cc(.02,110).values[0];print(' HNR 중앙 %.1f dB'%np.median(hn[hn>-50]),end=' ')
v=~np.isnan(st);d=np.abs(np.diff(st));d=d[~np.isnan(d)];print('미끄러짐(0.5~8st/0.1초) %.0f%%'%(100*np.nanmean(np.abs(st[10:]-st[:-10])>.8)),'정음에서 벗어남 %.0f cents'%(100*np.nanmean(np.abs(st-np.round(st)))),end=' ')
F=np.abs(np.fft.rfft(np.stack([m[i:i+4096]*np.hanning(4096) for i in range(0,len(m)-4096,2048) if e[min(len(e)-1,i//h)]>top-12]),axis=1))**2;q=np.fft.rfftfreq(4096,1/r);P=F.mean(0)
B=[100,250,500,1000,2000,3000,4500,7000,10000,14000,18000];z=[10*np.log10(P[(q>=a)&(q<c)].sum()) for a,c in zip(B,B[1:])];print();print(' 음색',' '.join('%d:%.1f'%(a,u-10*np.log10(P.sum())) for a,u in zip(B,z)))
# 음색 흔들림(소절 안 고음비 변화)
R=10*np.log10(F[:,(q>2000)&(q<5000)].sum(1)/F[:,(q>200)&(q<2000)].sum(1));print(' 밝기 변화폭 std %.1f'%R.std())

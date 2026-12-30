"""「하늘에 닿는 길」 1절~후렴 악보와 부르기 설정을 만든다. 저장소 맨 위에서 실행한다."""
import json,re,sys,copy
sys.path.insert(0,'kvocal')
import k_score as K, excerpt as X
base=json.load(open('flash_engine/jobs/합격_그대에게닿는날_66초.json'))[0]['job']
V=lambda s:'V: Vocal\n'+s+'\n'; 
def sec(name,bars,ins=None):
    n=len(bars); ins=ins or ['Z']*n; o='% '+name+'\n'
    for i in range(0,n,4):
        o+='V: Vocal\n'+'|'.join(bars[i:i+4])+'|\nV: Ins\n'+'|'.join(ins[i:i+4])+'|\n'
    return o
head='X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=72\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
s=head
s+=sec('intro',['"F"z32','"G"z32'],['e10d2c4d4e12','d16z16'])
s+=sec('verse',[
 '"C"z4E4E2G4G2A4G6E6',
 '"G/B"z4D4G6E2D4D8z4',
 '"Am"z2C4D2E4E4G4E2A4G4z2',
 '"F"F4F2E2F6G2"G"A4G8z4',
 '"C"z2E4E2G4G2A4G2E4G6z2',
 '"Em"G2B4A2G4G4A4G2E6z4',
 '"F"A2A4A2c4A2G2A4G4F4z2E2',
 '"G"F2G4A4G2B4A2G4A2G8-',
 '"G"G8z8"E7"z16'],['Z']*8+['z16G4A4B4d4'])
s+=sec('pre-chorus',[
 '"Am"A4A2B2c6B2A4B4c4z4',
 '"Em"B4B2d4B2G4A2B6B4z4',
 '"F"A4A4c2A2c4d4e2d4d4z2',
 '"G"B4d4B2d6c2d14-',
 '"G7sus4"d12z4"G7"z8G4c4'])
s+=sec('chorus',[
 '"F"e10d2c4d4e12','"G"B4c4d12z4G4c4',
 '"Em"e6e6d2B4d4e10','"Am"c4d4c12z4A4B4',
 '"F"c8B4c4d8c4d4','"G"e4f12d8z4G4',
 '"C"e8d4c8d4e4d4','"C"c16"C7"z8c4d4',
 '"F"f10e2e20','"G"d6d2c4d8z4c4d4',
 '"Em"e10d2e20','"Am"c6c2B4c8z4c4d4',
 '"Dm7"e4f4f12e4d4e4','"G7sus4"d4e4f4d4-"G7"d8z4G4',
 '"F"e6d2c8"G"c4d4e4d4','"C"c24z8'])
s+=sec('interlude',['"F"z16"G"z16'],['e10d2c4d4G4B4d4'])
lyr='''[Intro - Electric Guitar Melody, Full Band]

[Verse 1 - Warm Baritone Male Lead, Steady Full Voice, Acoustic Guitar, Bass]
내가 걷는 이 길이
하늘에 닿아
먼저 떠난 님과 다시
만나는 길이 되길
님과 함께 나누었던
그날의 약속 한마디
아직도 귓가에 맴돌아
그 소리 따라 걷고 있어요

[Pre-Chorus - Rising Vocal, Strings Build, Drum Fill, Big Build-Up]
지치고 힘이 들 때면
어디선가 들려오는
세상에서 가장 따뜻한
그대의 목소리

[Chorus - Explosive Hook, Powerful Chest Voice, Full Band, Strings, Brass Hits]
이 길 끝에 그대가 있나요
저 하늘 끝에 그대가 있나요
한 걸음 한 걸음 그대를 향해
오늘도 걷고 있어요
길이 멀어도 좋습니다
조금 늦어도 좋습니다
다시 그대 손을 잡을 수 있다면
이 길이면 충분합니다'''
P=K.parse(s); N=P['notes']; T=60/72/8; i=0
print('bars',P['bars'],'sec',P['bars']*32*T, X.check(s,lyr))
for l in K.lyric_lines(lyr):
    c=re.findall('[가-힣]',l); ns=N[i:i+len(c)]; i+=len(c)
    nxt=N[i][0] if i<len(N) else P['bars']*32
    short=[ch for ch,n in zip(c,ns) if n[1]*T<.24 and (ord(ch)-0xac00)%28]
    inner=[c[j] for j in range(len(ns)-1) if ns[j][0]+ns[j][1]!=ns[j+1][0]]
    print(f"{ns[0][0]/32+1:6.2f} {l} | {' '.join(ch+str(n[1])+':'+str(n[2]) for ch,n in zip(c,ns))} | 숨 {(nxt-ns[-1][0]-ns[-1][1])*T:.2f} 짧은받침{short} 속쉼{inner}")
ch=N[128 if 0 else sum(len(re.findall('[가-힣]',l)) for l in K.lyric_lines(lyr)[:12]):]; ve=N[:62]
def med(ns):
    a=sorted(sum([[n[2]]*n[1] for n in ns],[])); return a[len(a)//2]
print('median verse',med(ve)-12,'chorus',med(ch)-12,'max',max(n[2] for n in N)-12,'min',min(n[2] for n in N)-12)
jobs=[]
# 목소리 설명과 편곡 설명은 합격한 「그대에게 닿는 날」 그대로. A는 직접 쓴 가락, B는 엔진이 지은 가락
for k in range(2):
    j=copy.deepcopy(base); j.update(lyrics=lyr,duration=110,seed=8100+k,score=s); jobs.append(dict(name=f'하늘에닿는길_A{k+1}',job=j))
for k in range(4):
    j=copy.deepcopy(base); del j['score'],j['score_semitones']; j.update(lyrics=lyr,duration=110,seed=8200+k,abc=True,bpm=84); jobs.append(dict(name=f'하늘에닿는길_B{k+1}',job=j))
json.dump(jobs,open('flash_engine/jobs/하늘에닿는길_1절_2026-12-30.json','w'),ensure_ascii=False,indent=1)

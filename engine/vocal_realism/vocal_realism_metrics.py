# requirements: numpy librosa praat-parselmouth  (CPU only)
# usage: python3 vocal_realism_metrics.py <vocal_stem> <start_s> <end_s> <label>
import sys, json, numpy as np, librosa, parselmouth
SR=22050; H=0.01
def run(p,t0,t1,name):
    y,_=librosa.load(p,sr=SR,mono=True,offset=t0,duration=t1-t0)
    snd=parselmouth.Sound(y,SR)
    f0=snd.to_pitch_ac(time_step=H,pitch_floor=75,pitch_ceiling=900,voicing_threshold=0.45).selected_array['frequency']
    n=len(f0); v=f0>0; c=np.where(v,1200*np.log2(np.maximum(f0,1)/55),np.nan)
    # drone: voiced frames inside 1.5s windows with cents std<12 (no human vibrato/drift)
    drone=np.zeros(n,bool); W=150
    for i in range(0,n-W,10):
        seg=c[i:i+W]
        if np.mean(~np.isnan(seg))>0.95 and np.nanstd(seg)<12: drone[i:i+W]=True
    sing=v&~drone&(f0>80)&(f0<650)
    # frame energies
    S=np.abs(librosa.stft(y,n_fft=2048,hop_length=220,win_length=1024))**2; fq=librosa.fft_frequencies(sr=SR,n_fft=2048)
    m=min(S.shape[1],n); S=S[:,:m]; sing=sing[:m]; v=v[:m]; c=c[:m]; drone=drone[:m]; f0=f0[:m]; n=m
    tot=10*np.log10(S.sum(0)+1e-12); ref=np.percentile(tot[sing],50) if sing.any() else np.percentile(tot,90)
    def b(a,bb,mask): return S[(fq>=a)&(fq<bb)][:,mask].sum(0)+1e-12
    # runs of singing
    runs=[];i=0
    while i<n:
        if sing[i]:
            j=i
            while j<n and sing[j]: j+=1
            runs.append((i,j)); i=j
        else: i+=1
    gaps=[(a2-b1, b1, a2) for (a1,b1),(a2,b2) in zip(runs[:-1],runs[1:])]
    short=[g for g in gaps if 3<=g[0]<25]   # 30-250ms : consonant / syllable breaks
    long=[g for g in gaps if 25<=g[0]<=150] # 0.25-1.5s : phrase breaks (breath opportunity)
    br=[]
    for g,s,e in long:
        seg_hi=10*np.log10(b(1500,6000,np.r_[s:e])); seg_tot=tot[s:e]
        # breath = noise-like HF energy within 30 dB of singing median, while unvoiced
        br.append(np.max(seg_hi)-ref)
    br=np.array(br) if br else np.array([np.nan])
    sing_t=sing.sum()*H
    # vibrato / stability on sustained singing
    vr=[];ve=[];flat=[]
    for a,bb in runs:
        if bb-a<45: continue
        cc=c[a:bb]; w=25; tr=np.convolve(cc,np.ones(w)/w,'valid'); r=cc[w//2:w//2+len(tr)]-tr
        for x in range(0,len(tr)-40,20):
            if abs(tr[x+39]-tr[x])<60:
                rr=r[x:x+40]; sp=np.abs(np.fft.rfft((rr-rr.mean())*np.hanning(40),n=512)); fr=np.fft.rfftfreq(512,H)
                bd=(fr>=3.5)&(fr<=8.5); vr.append(fr[bd][np.argmax(sp[bd])]); ve.append((np.percentile(rr,95)-np.percentile(rr,5))/2); flat.append(np.std(rr)<8)
    # note transitions: glide time for jumps >150 cents within a run
    glides=[]
    for a,bb in runs:
        cc=c[a:bb]
        if len(cc)<30: continue
        sm=np.convolve(cc,np.ones(5)/5,'same')
        for x in range(5,len(sm)-25,5):
            d=sm[x+20]-sm[x]
            if abs(d)>150:
                seg=sm[x:x+21]; lo,hi=sm[x]+0.1*d,sm[x]+0.9*d
                idx=np.where((seg-lo)*np.sign(d)>=0)[0]; idx2=np.where((seg-hi)*np.sign(d)>=0)[0]
                if len(idx) and len(idx2): glides.append((idx2[0]-idx[0])*H*1000)
    sm_=sing
    hf=S[(fq>=5000)&(fq<10000)][:,sm_]+1e-12
    out=dict(name=name, sung_sec=round(sing_t,1), drone_frac_of_voiced=round(float(drone[v].mean()),3),
      syllable_breaks_per_sung_s=round(len(short)/sing_t,2), sung_run_med_ms=round(float(np.median([(bb-a)*10 for a,bb in runs if bb-a>=3])),0),
      phrase_breaks_per_min=round(len(long)/(n*H)*60,1), breath_hf_peak_rel_db_med=round(float(np.nanmedian(br)),1),
      breath_audible_frac=round(float(np.nanmean(br>-30)),2),
      vib_rate_hz=round(float(np.median(vr)),2) if vr else None, vib_extent_cents=round(float(np.median(ve)),1) if ve else None,
      vib_extent_p75=round(float(np.percentile(ve,75)),1) if ve else None, flat_note_frac=round(float(np.mean(flat)),3) if flat else None,
      glide_ms_med=round(float(np.median(glides)),0) if glides else None, n_glides=len(glides),
      singers_formant_db=round(float(10*np.log10(np.median(b(2000,4000,sm_)/b(0,2000,sm_)))),1),
      presence_vs_body_db=round(float(10*np.log10(np.median(b(1000,4000,sm_)/b(150,600,sm_)))),1),
      nasal_250_vs_1k_db=round(float(10*np.log10(np.median(b(200,320,sm_)/b(700,1300,sm_)))),1),
      air_4_8k_db=round(float(10*np.log10(np.median(b(4000,8000,sm_)/b(0,4000,sm_)))),1),
      hf_flatness=round(float(np.median(np.exp(np.mean(np.log(hf),0))/np.mean(hf,0))),3),
      f0_med=round(float(np.median(f0[sing])),0))
    # HNR & formant bandwidth on sung frames
    harm=snd.to_harmonicity_cc(H,75,0.1,1.0).values[0][:n]; out['hnr_db']=round(float(np.median(harm[sing[:len(harm)]])),1)
    fm=snd.to_formant_burg(H,5,5000,0.025,50); ts=(np.where(sing)[0][::4]+0.5)*H
    Fs=np.array([[fm.get_value_at_time(q,t) for q in (1,2,3)]+[fm.get_bandwidth_at_time(q,t) for q in (1,2,3)] for t in ts])
    for k,nm in enumerate(['F1','F2','F3','B1','B2','B3']): out[nm]=round(float(np.nanmedian(Fs[:,k])))
    return out
if __name__=="__main__":
    print(json.dumps(run(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]),ensure_ascii=False))

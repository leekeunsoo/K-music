import numpy as np, soundfile as sf, pyloudnorm as pyln
for n in 'ABC':
  a,sr=sf.read(f'/tmp/k04/raw_{n}.wav'); m=pyln.Meter(sr); l=m.integrated_loudness(a)
  g=10**((-14.0-l)/20); y=a*g; sf.write(f'/tmp/k04/out_{n}.wav',y,sr,subtype='PCM_24')
  print(n, round(l,2),'->', round(m.integrated_loudness(y),2), 'gain dB', round(20*np.log10(g),2), 'sample peak dBFS', round(20*np.log10(np.abs(y).max()),2))

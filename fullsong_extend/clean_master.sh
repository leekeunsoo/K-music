#!/usr/bin/env bash
# [CPU] 합격 음질 정리 체인 (2026-12-21 사용자 청취 "개선판이 낫다 합격"). 원본은 그대로 두고 <이름>_깨끗.wav 를 새로 만든다.
# usage: bash clean_master.sh 원본.wav [출력폴더]
set -euo pipefail
IN=$1; OUT=${2:-$(dirname "$IN")}; B=$(basename "${IN%.*}")
AF="highpass=f=35:poles=2,afftdn=nr=6:nf=-50:tn=1,equalizer=f=300:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=-1,highshelf=f=10000:g=1.5,deesser=i=0.3"
ffmpeg -v error -y -i "$IN" -af "$AF" -c:a pcm_s24le "$OUT/${B}_깨끗.wav"
echo "$OUT/${B}_깨끗.wav  (청취 비교는 loudness_match.py 로 같은 음량 사본을 만들 것)"

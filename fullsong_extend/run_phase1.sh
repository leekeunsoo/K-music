#!/usr/bin/env bash
# 보컬 비교 시험 1단계 (77초 후보 4종 × seed 2) — Runpod Pod 안에서 실행. 비용 상한 $0.25 (A40 $0.59/시간 기준 약 25분)
# 사용: bash /workspace/riks/kmusic_gen/run_phase1.sh
# 이 스크립트는 작성 환경에 GPU가 없어 실행해 보지 않았음 (bash -n 문법 검사만).
set -euo pipefail
RIKS=/workspace/riks
KG=$RIKS/kmusic_gen
ACE_DIR=${ACE_DIR:-/workspace/ACE-Step-1.5}
OUT=/workspace/outputs/vocal-ab-phase1-$(date +%Y%m%d-%H%M)
HARD_MIN=${HARD_MIN:-20}     # 시작 후 20분이면 무조건 Stop (Pod 시작~이 줄까지 1~2분 포함해 약 $0.22)
IDLE_MIN=${IDLE_MIN:-4}      # 생성 끝나고 GPU 유휴 4분이면 Stop (그 사이 결과 tar 내려받기)
mkdir -p "$OUT" "$RIKS"

# 1) 종료 장치 먼저 (stop만 호출, terminate 없음)
nohup python3 $RIKS/shutdown_gate.py --hard-min $HARD_MIN --idle-min $IDLE_MIN >> $RIKS/gate.log 2>&1 &
echo "종료 장치 시작: hard ${HARD_MIN}분 / idle ${IDLE_MIN}분"

# 2) 사전 확인: 모델이 이미 있어야 함 (내려받기는 시간·비용 상한을 넘길 수 있어 하지 않음)
for m in acestep-v15-xl-sft acestep-5Hz-lm-4B Qwen3-Embedding-0.6B vae; do
  if [ ! -d "$ACE_DIR/checkpoints/$m" ]; then echo "모델 없음: $m → 중단 (GPU 낭비 방지)"; exit 3; fi
done
[ -f $RIKS/in/ref_K01_30-77_vocal.wav ] || { echo "참조 음원 없음: $RIKS/in/ref_K01_30-77_vocal.wav"; exit 3; }

# 3) 생성 (BUSY 동안 유휴 정지 안 함)
touch $RIKS/BUSY
trap 'rm -f $RIKS/BUSY' EXIT
cd "$ACE_DIR"
for j in A0_control A1_chest A2_chest_ref A3_chest_lowkey; do
  python3 $KG/preflight.py $KG/vocal_ab/$j.json --tokenizer checkpoints/Qwen3-Embedding-0.6B > "$OUT/preflight_$j.json" || true
done
timeout $(( (HARD_MIN - 3) * 60 ))s python3 $KG/run_vocal_ab.py \
  $KG/vocal_ab/A0_control.json $KG/vocal_ab/A1_chest.json $KG/vocal_ab/A2_chest_ref.json $KG/vocal_ab/A3_chest_lowkey.json \
  --inputs $RIKS/in --out "$OUT" 2>&1 | tee "$OUT/run.log" || echo "생성 중단 또는 시간 초과: 만들어진 것까지 보관"
rm -f $RIKS/BUSY

# 4) 설정 보관 + 묶기 (WAV·MP3·설정·로그)
cp -r $KG/vocal_ab "$OUT/settings"
( cd "$OUT" && sha256sum $(find . -name "*.wav" -o -name "*.mp3") > SHA256SUMS.txt 2>/dev/null || true )
tar -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "완료: $OUT.tar.gz  ← 지금 내려받고, 받은 즉시 Runpod 콘솔에서 Stop (자동 정지는 유휴 ${IDLE_MIN}분 뒤)"

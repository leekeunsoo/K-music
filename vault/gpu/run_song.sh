#!/usr/bin/env bash
# Runpod Pod 안에서 한 곡 생성 → 보관함 저장 → 자동 종료까지 한 번에. (예시 틀: 생성 명령만 실제 것으로 교체)
# 사용: bash /workspace/riks/run_song.sh silent-days-20261214-01 "침묵의 날들"
set -euo pipefail
SONG="$1"; TITLE="${2:-$1}"
RIKS=/workspace/riks
OUT=/workspace/outputs/$SONG          # 반드시 /workspace 아래 (Stop 시 컨테이너 디스크는 지워짐)
mkdir -p "$OUT" "$RIKS"

# 1) 종료 장치 먼저 (생성이 멈춰도 90분 뒤에는 무조건 정지)
nohup python3 $RIKS/shutdown_gate.py --hard-min 90 --idle-min 15 --expect "$SONG" >> $RIKS/gate.log 2>&1 &

# 2) 생성 (BUSY 동안에는 유휴 정지 안 함)
touch $RIKS/BUSY
trap 'rm -f $RIKS/BUSY' EXIT
echo "여기에 실제 ACE-Step 생성 명령을 넣고, 결과 WAV/MP3를 $OUT 에 저장하세요"; exit 2   # ← 교체
rm -f $RIKS/BUSY

# 3) 보관함 업로드 + 3단계 검증 → 성공 시 영수증 → gate가 60초 뒤 정지
python3 $RIKS/vault_push.py --song "$SONG" --title "$TITLE" "$OUT"/*.wav "$OUT"/*.mp3

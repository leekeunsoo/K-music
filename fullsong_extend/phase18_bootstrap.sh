#!/usr/bin/env bash
# K05 트로트 남성 95초 1곡 원클릭 실행 — Runpod Pod 웹 터미널에서:
#   curl -sL https://raw.githubusercontent.com/leekeunsoo/K-music/claude/project-thread-9mhhr5/fullsong_extend/phase18_bootstrap.sh | bash -s <TOKEN>
# TOKEN: 결과를 :8001에서 /<TOKEN>/ 경로로만 내려받게 하는 임의 문자열 (루트 목록은 숨김)
# 안전: 기존 파일 수정·삭제 없음, 모델 내려받기 없음, stop만 호출(terminate 없음), 합격 원본 미접촉
set -uo pipefail
TOKEN=${1:?TOKEN}; REF_ID=${2:?REF_ID}
HARD_MIN=${HARD_MIN:-12}; GEN_MIN=${GEN_MIN:-9}
BR=claude/project-thread-9mhhr5
RIKS=/workspace/riks; P1=$RIKS/p1; KG=$P1/kmusic_gen; IN=$P1/in
OUT=/workspace/outputs/K05trotM4-$(date +%Y%m%d-%H%M)
mkdir -p "$KG" "$IN" "$OUT" "$RIKS/serve"
exec > >(tee -a "$OUT/bootstrap.log") 2>&1
echo "[$(date -u +%T)] 시작"

# 1) 코드 받기 (공개 저장소 브랜치)
curl -sL "https://codeload.github.com/leekeunsoo/K-music/tar.gz/refs/heads/$BR" | tar xz -C "$P1" --strip-components=2 --wildcards '*/fullsong_extend/*' \
  && cp -r "$P1"/*.py "$P1"/vocal_ab "$P1"/presets.json "$KG"/ 2>/dev/null
ls "$KG"/run_vocal_ab.py >/dev/null || { echo "코드 받기 실패"; exit 3; }

# 2) 종료 장치 (stop만): 시작 후 HARD_MIN분 무조건 정지
touch "$RIKS/BUSY"
RIKS_DIR=$RIKS nohup python3 "$KG/shutdown_gate.py" --hard-min "$HARD_MIN" --idle-min 3 >> "$OUT/gate.log" 2>&1 &
echo "종료 장치: ${HARD_MIN}분"

# 3) 결과 서버 :8001 (/<TOKEN>/ 아래만)
: > "$RIKS/serve/index.html"; ln -sfn "$OUT" "$RIKS/serve/$TOKEN"
nohup python3 -m http.server 8001 --directory "$RIKS/serve" >> "$P1/http.log" 2>&1 &

# 5) ACE-Step 위치·파이썬 찾기
ACE_DIR=${ACE_DIR:-$(dirname "$(dirname "$(find /workspace -maxdepth 4 -path '*acestep/handler.py' 2>/dev/null | head -1)")")}
PY=python3; for c in "$ACE_DIR/.venv/bin/python" "$ACE_DIR/venv/bin/python" /workspace/venv/bin/python /workspace/.venv/bin/python; do [ -x "$c" ] && { PY=$c; break; }; done
echo "ACE_DIR=$ACE_DIR PY=$PY"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in acestep-v15-xl-sft acestep-5Hz-lm-4B Qwen3-Embedding-0.6B vae; do
  [ -d "$ACE_DIR/checkpoints/$m" ] && echo "모델 있음: $m" || echo "모델 없음: $m"
done

# 5b) 레퍼런스 받기 (사용자 드라이브, 저장소에는 넣지 않음)
curl -sL -o "$IN/ref3_clip.flac" "https://drive.usercontent.google.com/download?id=$REF_ID&export=download&confirm=t"
echo "ref sha256 $(sha256sum "$IN/ref3_clip.flac" | cut -c1-16)"

# 6) 생성 (seed 바깥 반복 → 시간 초과 시에도 첫 seed 4후보가 먼저 나옴)
JOBS="$KG/vocal_ab/K05_trot_M4_ref.json"
cd "$ACE_DIR" && timeout $((GEN_MIN * 60))s "$PY" "$KG/run_vocal_ab.py" $JOBS --inputs "$IN" --out "$OUT" < /dev/null 2>&1 | tee "$OUT/run.log"
cp -r "$KG/vocal_ab" "$OUT/settings"
( cd "$OUT" && find . -name '*.wav' -o -name '*.mp3' | sort > FILES.txt; sha256sum $(cat FILES.txt) > SHA256SUMS.txt 2>/dev/null )
rm -f "$RIKS/BUSY"
echo "[$(date -u +%T)] DONE — 결과는 Claude가 내려받은 뒤 Pod를 Stop합니다 (자동 정지 장치도 동작 중)" | tee "$OUT/DONE"

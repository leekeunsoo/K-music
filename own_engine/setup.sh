#!/usr/bin/env bash
# 학습할 컴퓨터를 준비한다. 서버를 켜거나 돈을 쓰는 일은 하지 않는다. 학습도 시작하지 않는다.
#   bash setup.sh [가상환경 폴더] [BigVGAN 폴더]
set -euo pipefail
cd "$(dirname "$0")"
V="${1:-$HOME/kmenv}"; B="${2:-$HOME/bigvgan}"
python3 -m venv "$V"
"$V/bin/pip" install -q -r requirements.txt
# 이용 조건을 확인한 판만 받는다 (VOCODER.md). sing.py가 해시를 다시 확인한다.
R=95a9d1dcb12906c03edd938d77b9333d6ded7dfb
U="https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/$R"
mkdir -p "$B/alias_free_activation/torch"
for f in LICENSE config.json bigvgan.py activations.py utils.py env.py meldataset.py bigvgan_generator.pt \
         alias_free_activation/torch/{__init__,act,filter,resample}.py; do
  [ -s "$B/$f" ] || { curl -fsSL -o "$B/$f.part" "$U/$f" && mv "$B/$f.part" "$B/$f"; }
done
BIGVGAN="$B" "$V/bin/python" -m pytest -q tests -k "not learns"
echo "준비 끝. 다음: $V/bin/python probe.py --dev cuda --price <시간당 달러>"

#!/bin/bash
# GPU 서버에서 ACE Music v1 Flash를 설치하고 곡 목록을 만든다.
# 사용: bash setup_and_run.sh jobs/곡목록.json /workspace/outputs/새폴더
# 필요: NVIDIA GPU 24GB 이상, 드라이버 580 이상(CUDA 13), 컨테이너 디스크 60GB 이상
set -e
here=$(cd "$(dirname "$0")" && pwd)
export PATH=$HOME/.local/bin:$PATH
if ! command -v acemusic >/dev/null; then
  curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh -o /tmp/install.sh
  sh /tmp/install.sh
fi
acemusic service start
python3 -I "$here/generate.py" "$1" "$2"

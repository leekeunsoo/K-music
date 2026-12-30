#!/bin/bash
# RunPod 서버 안에서 설치, 부르기, 묶어서 내려받기 준비까지 한다. 자동 종료는 서버 시작 명령에서 먼저 건다.
#   bash pod_run.sh 작업.json 비밀주소
here=$(cd "$(dirname "$0")" && pwd); O=/workspace/out; P=/srv/$2
mkdir -p $O $P; echo ok >/srv/index.html
(cd /srv && python3 -m http.server 8001 >/dev/null 2>&1) &
{
  export PATH=$HOME/.local/bin:$PATH
  curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh -o /tmp/install.sh &&
  sh /tmp/install.sh && acemusic service start &&
  python3 "$here/staged.py" "$1" $O /workspace/next.json 0
  cd $O && python3 -m zipfile -c $P/part * && mv $P/part $P/out.zip && sha256sum $P/out.zip && echo PACKED
} >$P/log.txt 2>&1

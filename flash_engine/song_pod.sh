#!/bin/bash
# 서버 안에서 설치, 부르기, 내려받기 준비. 자동 종료는 서버 시작 명령에서 먼저 건다.
#   bash song_pod.sh 작업.json 결과폴더 비밀주소 포트 최대초
here=$(cd "$(dirname "$0")" && pwd); O=$2; P=/srv/$3
mkdir -p "$O" "$P"; echo ok >/srv/index.html
(cd /srv && python3 -m http.server "$4" >/dev/null 2>&1) &
ln -s "$O" "$P/out"
{
  export PATH=$HOME/.local/bin:$PATH
  python3 -m pip install -q soundfile
  curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh -o /tmp/install.sh &&
  sh /tmp/install.sh && acemusic service start &&
  cd "$here" && python3 song_run.py "$1" "$O" "$5"
  cd "$O" && sha256sum *.flac *.mp3 >SHA256.txt; ls -la "$O"; echo DONE
} >"$P/log.txt" 2>&1

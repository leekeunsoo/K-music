# 우리 엔진이 부른 노래 중 잘 부른 것만 다시 가르치는 시험. GPU 서버의 /root/hm에서 실행한다.
#   bash run_self.sh /root/ckpt /root/heartlib /root/o
# 서버 자동 정지는 이 스크립트 밖에서 따로 걸어 둔다.
set -eu
ckpt=$1 lib=$2 out=$3
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$lib/src:$here
mkdir -p "$out/before" "$out/pool" "$out/data" "$out/lora" "$out/after"
cd "$here"
python3 generate_batch.py --ckpt "$ckpt" --jobs jobs_test.json --out "$out/before"
python3 generate_batch.py --ckpt "$ckpt" --jobs jobs_self.json --out "$out/pool"
python3 pick.py "$out/pool" "$out/data" --keep 4
python3 train_lora.py --model "$ckpt/HeartMuLa-oss-3B" --tokenizer "$ckpt/tokenizer.json" --data "$out/data" --out "$out/lora" --epochs 4 --minutes 45
python3 generate_batch.py --ckpt "$ckpt" --jobs jobs_test.json --out "$out/after" --lora "$out/lora/lora_best.pt"

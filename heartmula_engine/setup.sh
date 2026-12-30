mkdir -p /root/o
exec > /root/o/boot.log 2>&1
export HOME=/root HF_HUB_DISABLE_PROGRESS_BARS=1 PIP_ROOT_USER_ACTION=ignore PIP_BREAK_SYSTEM_PACKAGES=1
t(){ echo "== $(date +%T) $*"; }
t start; nvidia-smi --query-gpu=name,memory.total --format=csv; python3 -V; python3 -c "import torch,torchaudio;print(torch.__version__,torchaudio.__version__)"
cd /root; git clone -q --depth 1 https://github.com/HeartMuLa/heartlib.git; t clone $?
pip install -q "huggingface_hub[cli]<1" hf_transfer; export HF_HUB_ENABLE_HF_TRANSFER=1
(python3 - <<'P'
from huggingface_hub import snapshot_download as s
s('HeartMuLa/HeartMuLaGen',local_dir='/root/ckpt',allow_patterns=['*.json'])
s('HeartMuLa/HeartMuLa-oss-3B-happy-new-year',local_dir='/root/ckpt/HeartMuLa-oss-3B')
s('HeartMuLa/HeartCodec-oss-20260123',local_dir='/root/ckpt/HeartCodec-oss')
P
echo "== $(date +%T) weights exit $?") & W=$!
pip install -q -e ./heartlib 2>&1 | tail -15; t "pip exit"
python3 -c "import torch,torchaudio;print(torch.__version__,torch.cuda.is_available())"
wait $W; ls -la /root/ckpt; df -h / | tail -1
cd /root/heartlib && python3 /root/generate.py; t "gen exit $?"
touch /root/o/DONE

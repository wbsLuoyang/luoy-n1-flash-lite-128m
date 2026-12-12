#!/bin/bash
#SBATCH -J luoy-128m-sft
#SBATCH -p hx1hdnormal
#SBATCH -N 1 -n 1 -c 16
#SBATCH --mem-per-cpu=3800M
#SBATCH -t 04:00:00
#SBATCH --gres=dcu:1
#SBATCH -o /public/home/aczyoxmx0n/minimind/logs/sft-128m-%j.out
#SBATCH -e /public/home/aczyoxmx0n/minimind/logs/sft-128m-%j.err

export HOME=/public/home/aczyoxmx0n
export TMPDIR=$HOME/tmp
mkdir -p "$TMPDIR" "$HOME/minimind/logs" "$HOME/minimind/out"

export PATH="/usr/local/python3.12/bin:$HOME/.local/bin:$PATH"
module load compiler/dtk/26.04 2>/dev/null
export LD_LIBRARY_PATH="$HOME/.local/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

cd "$HOME/minimind-repo/trainer" || exit 1

echo "=== 环境 ==="
python3 -c "import torch;print('torch',torch.__version__,'hip',torch.version.hip);print('dcu:',torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/1e9,'GB')"

echo "=== 开始 SFT luoy-128m ==="
echo "基于: pretrain128m, 数据: sft_luoy_128m.jsonl"
date

python3 train_full_sft.py \
  --device cuda:0 \
  --dtype bfloat16 \
  --data_path "$HOME/sft_luoy_128m.jsonl" \
  --epochs 3 \
  --batch_size 24 \
  --max_seq_len 768 \
  --num_workers 8 \
  --learning_rate 2e-5 \
  --accumulation_steps 4 \
  --grad_clip 1.0 \
  --log_interval 20 \
  --save_interval 10000 \
  --save_dir "$HOME/minimind/out" \
  --from_weight pretrain128m \
  --save_weight luoy-n1-flash-lite-128m \
  --hidden_size 1024 \
  --num_hidden_layers 10 \
  --use_moe 0

echo "SFT_EXIT=$?"
date
echo "=== 产物 ==="
ls -lh "$HOME/minimind/out"/luoy-n1-flash-lite-128m*

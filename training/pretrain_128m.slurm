#!/bin/bash
#SBATCH -J luoy-128m-pretrain
#SBATCH -p hx1hdnormal
#SBATCH -N 1 -n 1 -c 16
#SBATCH --mem-per-cpu=3800M
#SBATCH -t 08:00:00
#SBATCH --gres=dcu:1
#SBATCH -o /public/home/aczyoxmx0n/minimind/logs/pretrain-128m-%j.out
#SBATCH -e /public/home/aczyoxmx0n/minimind/logs/pretrain-128m-%j.err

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

echo "=== 开始预训练 luoy-128m ==="
echo "配置: hidden=1024 layers=10 heads=8 head_dim=128 kv=4 intermediate=2944"
date

python3 train_pretrain.py \
  --device cuda:0 \
  --dtype bfloat16 \
  --data_path "$HOME/pretrain_128m.jsonl" \
  --epochs 3 \
  --batch_size 32 \
  --max_seq_len 512 \
  --num_workers 8 \
  --learning_rate 5e-4 \
  --accumulation_steps 4 \
  --grad_clip 1.0 \
  --log_interval 50 \
  --save_interval 2000 \
  --save_dir "$HOME/minimind/out" \
  --save_weight pretrain128m \
  --hidden_size 1024 \
  --num_hidden_layers 10 \
  --use_moe 0 \
  --from_weight none \
  --seed 42

echo "PRETRAIN_EXIT=$?"
date
echo "=== 产物 ==="
ls -lh "$HOME/minimind/out"/pretrain128m*

#!/bin/bash
#SBATCH -J luoy-128m-full-v2
#SBATCH -p hx1hdnormal
#SBATCH --gres=dcu:1
#SBATCH -n 16
#SBATCH -o /public/home/aczyoxmx0n/minimind/logs/full-v2-%j.out
#SBATCH -e /public/home/aczyoxmx0n/minimind/logs/full-v2-%j.err
#SBATCH --time=20:00:00

set -o pipefail
mkdir -p "$HOME/minimind/logs" "$HOME/minimind/out" "$HOME/minimind-repo/out"

export PATH="/usr/local/python3.12/bin:$HOME/.local/bin:$PATH"
module load compiler/dtk/26.04 2>/dev/null
export LD_LIBRARY_PATH="$HOME/.local/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONUNBUFFERED=1

echo "===== 环境 ====="
date
python3 -c "import torch;print('torch',torch.__version__,'hip',torch.version.hip);print('dcu:',torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/1e9,'GB')"

cd "$HOME/minimind-repo/trainer" || exit 1

echo "===== [1/4] 预训练（真语料 1.2GB / 56.3万条，2 epoch）====="
date
python3 train_pretrain.py \
  --device cuda:0 \
  --dtype bfloat16 \
  --data_path "$HOME/pretrain_corpus_128m.jsonl" \
  --epochs 2 \
  --batch_size 32 \
  --max_seq_len 512 \
  --num_workers 8 \
  --learning_rate 5e-4 \
  --accumulation_steps 4 \
  --grad_clip 1.0 \
  --log_interval 50 \
  --save_interval 3000 \
  --save_dir "$HOME/minimind/out" \
  --save_weight pretrain128m_v2 \
  --hidden_size 1024 \
  --num_hidden_layers 10 \
  --use_moe 0 \
  --from_weight none \
  --seed 42
PRETRAIN_RC=$?
echo "PRETRAIN_EXIT=$PRETRAIN_RC"
ls -lh "$HOME/minimind/out"/pretrain128m_v2* 2>/dev/null
if [ $PRETRAIN_RC -ne 0 ]; then echo "预训练失败，中止"; exit 1; fi

cp -f "$HOME/minimind/out/pretrain128m_v2_1024.pth" "$HOME/minimind-repo/out/" && echo "ckpt 已复制到 trainer/out"

echo "===== [2/4] SFT ====="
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
  --save_weight luoy-n1-flash-lite-128m \
  --hidden_size 1024 \
  --num_hidden_layers 10 \
  --use_moe 0 \
  --from_weight pretrain128m_v2 \
  --seed 42
SFT_RC=$?
echo "SFT_EXIT=$SFT_RC"
ls -lh "$HOME/minimind/out"/luoy-n1-flash-lite-128m* 2>/dev/null
if [ $SFT_RC -ne 0 ]; then echo "SFT 失败，中止"; exit 1; fi

echo "===== [3/4] 导出 HF ====="
date
python3 "$HOME/export_hf_128m.py" 2>&1 | tail -20
echo "EXPORT_EXIT=$?"

echo "===== [4/4] 转 GGUF q8_0 ====="
date
python3 "$HOME/patch_convert_v2.py" 2>&1 | tail -25
GGUF_RC=$?
echo "GGUF_EXIT=$GGUF_RC"

echo "===== 完成 ====="
date
ls -lh "$HOME/minimind/out"/luoy-n1-flash-lite-128m-Q8_0.gguf 2>/dev/null || echo "GGUF_MISSING"

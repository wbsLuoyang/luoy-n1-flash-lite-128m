#!/bin/bash
#SBATCH -J luoy-gguf-qwen3
#SBATCH -p hx1hdnormal
#SBATCH --gres=dcu:1
#SBATCH -n 8
#SBATCH -o /public/home/aczyoxmx0n/minimind/logs/gguf-qwen3-%j.out
#SBATCH -e /public/home/aczyoxmx0n/minimind/logs/gguf-qwen3-%j.err
export PATH="/usr/local/python3.12/bin:$HOME/.local/bin:$PATH"
module load compiler/dtk/26.04
export LD_LIBRARY_PATH="$HOME/.local/lib:$LD_LIBRARY_PATH"
python3 /public/home/aczyoxmx0n/patch_convert_v3.py
echo GGUF3_EXIT=$?
ls -lh /public/home/aczyoxmx0n/minimind/out/luoy-n1-flash-lite-128m-qwen3-Q8_0.gguf 2>/dev/null || echo GGUF3_MISSING

#!/bin/bash
# 128M 完整训练 pipeline：预训练 → SFT → 导出 → 部署
# 用法: bash pipeline_128m.sh [phase]
#   phase: pretrain | sft | export | deploy | all (默认all)

set -e
PHASE="${1:-all}"
HOME_DIR=/public/home/aczyoxmx0n
REPO=$HOME_DIR/minimind-repo
OUT=$HOME_DIR/minimind/out
LOGS=$HOME_DIR/minimind/logs
mkdir -p "$OUT" "$LOGS"

echo "=============================="
echo " luoy-128m 训练 pipeline"
echo " phase: $PHASE"
echo "=============================="

# ---------- 预训练 ----------
do_pretrain() {
    echo "=== Phase 1: 预训练 ==="
    echo "数据: $HOME_DIR/pretrain_128m.jsonl"
    wc -l "$HOME_DIR/pretrain_128m.jsonl"
    
    cd "$REPO/trainer"
    python3 train_pretrain.py \
        --device cuda:0 --dtype bfloat16 \
        --data_path "$HOME_DIR/pretrain_128m.jsonl" \
        --epochs 3 --batch_size 32 --max_seq_len 512 \
        --num_workers 8 --learning_rate 5e-4 \
        --accumulation_steps 4 --grad_clip 1.0 \
        --log_interval 50 --save_interval 2000 \
        --save_dir "$OUT" --save_weight pretrain128m \
        --hidden_size 1024 --num_hidden_layers 10 \
        --use_moe 0 --from_weight none --seed 42
    echo "PRETRAIN_DONE exit=$?"
    ls -lh "$OUT"/pretrain128m*
}

# ---------- SFT ----------
do_sft() {
    echo "=== Phase 2: SFT ==="
    echo "数据: $HOME_DIR/sft_luoy_128m.jsonl"
    wc -l "$HOME_DIR/sft_luoy_128m.jsonl"
    
    cd "$REPO/trainer"
    python3 train_full_sft.py \
        --device cuda:0 --dtype bfloat16 \
        --data_path "$HOME_DIR/sft_luoy_128m.jsonl" \
        --epochs 3 --batch_size 24 --max_seq_len 768 \
        --num_workers 8 --learning_rate 2e-5 \
        --accumulation_steps 4 --grad_clip 1.0 \
        --log_interval 20 --save_interval 10000 \
        --save_dir "$OUT" --from_weight pretrain128m \
        --save_weight luoy-n1-flash-lite-128m \
        --hidden_size 1024 --num_hidden_layers 10 \
        --use_moe 0
    echo "SFT_DONE exit=$?"
    ls -lh "$OUT"/luoy-n1-flash-lite-128m*
}

# ---------- 导出 ----------
do_export() {
    echo "=== Phase 3: 导出 HF + GGUF ==="
    python3 "$HOME_DIR/export_hf_128m.py"
    
    # GGUF 转换
    cd "$REPO"
    python3 llamacpp_conv/convert_hf_to_gguf.py \
        "$HOME_DIR/minimind/hf_128m" \
        --outfile "$OUT/luoy-n1-flash-lite-128m-Q8_0.gguf" \
        --outtype q8_0
    echo "EXPORT_DONE"
    ls -lh "$OUT"/*.gguf
}

# ---------- 部署 ----------
do_deploy() {
    echo "=== Phase 4: 部署到 relay ==="
    echo "手动步骤："
    echo "1. 从集群下载 GGUF 到 relay"
    echo "2. 更新 /root/run_luoy_lite.sh 指向新模型"
    echo "3. 重启 luoy-n1-flash-lite.service"
}

case "$PHASE" in
    pretrain) do_pretrain ;;
    sft) do_sft ;;
    export) do_export ;;
    deploy) do_deploy ;;
    all) do_pretrain && do_sft && do_export && do_deploy ;;
    *) echo "未知 phase: $PHASE" ;;
esac

echo "=============================="
echo " pipeline 完成: $PHASE"
echo "=============================="

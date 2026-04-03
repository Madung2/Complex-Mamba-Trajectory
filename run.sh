#!/bin/bash
# ============================================
# 전체 실험 자동 실행 스크립트
# RTX 3060 서버: /home/jdone/repos/mamba
# ============================================
set -e

echo "======================================"
echo "Mamba-3 Complex SSM 궤적 예측 실험 V3"
echo "======================================"
echo "시작: $(date)"
echo ""

# GPU 확인
uv run python3 -c "
import torch
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
else:
    print('WARNING: CUDA not available!')
"

# Step 1: 전처리
echo ""
echo "====== Step 1: 전처리 ======"
if [ -f "data/sdd_processed.npz" ]; then
    echo "전처리 데이터 이미 존재, skip"
else
    uv run python3 preprocess.py
fi

# Step 2: 학습
echo ""
echo "====== Step 2: 학습 ======"
uv run python3 train.py 2>&1 | tee logs/train_logV3.txt

# Step 3: 분석
echo ""
echo "====== Step 3: 분석 ======"
uv run python3 analyze.py 2>&1 | tee logs/analyze_logV3.txt

echo ""
echo "======================================"
echo "실험 완료: $(date)"
echo "결과: results/"
echo "======================================"

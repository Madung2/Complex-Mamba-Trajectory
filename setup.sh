#!/bin/bash
# ============================================
# RTX 3060 서버 셋업 스크립트
# /home/jdone/repos/mamba 에서 실행
# ============================================
set -e

echo "=============================="
echo "Mamba-3 Complex SSM 실험 셋업"
echo "=============================="

# 1. uv 설치 (없으면)
echo "[1/3] uv 확인..."
if ! command -v uv &> /dev/null; then
    echo "uv 설치 중..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 2. 프로젝트 의존성 설치
echo "[2/3] 의존성 설치..."
uv sync

# 3. SDD 데이터셋 다운로드
echo "[3/3] SDD 데이터셋 다운로드..."
if [ ! -d "data/StanfordDroneDataset" ]; then
    mkdir -p data
    cd data
    git clone --depth 1 https://github.com/flclain/StanfordDroneDataset.git
    cd ..
fi

echo ""
echo "=============================="
echo "셋업 완료!"
echo "실행: bash run.sh"
echo "=============================="

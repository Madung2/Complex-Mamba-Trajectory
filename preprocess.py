"""
SDD 전처리 파이프라인 (V2 — RTX 3060 서버용)
sdd_kinematics.csv 로드 → 시퀀스 생성 → sdd_processed.npz 저장
"""

import numpy as np
import pandas as pd
from pathlib import Path
import os

# ===== 설정 =====
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = BASE_DIR / "data" / "sdd_kinematics.csv"
SAVE_DIR = BASE_DIR / "data"

OBS_LEN = 8
PRED_LEN = 12


def load_kinematics(csv_path: Path) -> pd.DataFrame:
    """사전 계산된 kinematics CSV 로드"""
    df = pd.read_csv(csv_path)
    print(f"[로드] {csv_path.name}: {len(df)} rows, {df['agent_id'].nunique()} agents")
    print(f"  columns: {list(df.columns)}")
    return df


def create_sequences(df, obs_len=OBS_LEN, pred_len=PRED_LEN):
    seq_len = obs_len + pred_len
    sequences, theta_sequences, pivot_labels, speed_sequences = [], [], [], []

    for agent_id, group in df.groupby('agent_id'):
        group = group.sort_values('frame').reset_index(drop=True)
        if len(group) < seq_len:
            continue
        for start_idx in range(0, len(group) - seq_len + 1, obs_len // 2):
            end_idx = start_idx + seq_len
            if end_idx > len(group):
                break
            seq = group.iloc[start_idx:end_idx]
            xy = seq[['x', 'y']].values.copy()
            xy -= xy[0]
            theta = seq['dtheta'].values
            spd = seq['speed'].values
            has_pivot = seq['pivot_30deg'].any() if 'pivot_30deg' in seq.columns else False

            sequences.append(xy)
            theta_sequences.append(theta)
            speed_sequences.append(spd)
            pivot_labels.append(int(has_pivot))

    sequences = np.array(sequences, dtype=np.float32)
    theta_sequences = np.array(theta_sequences, dtype=np.float32)
    speed_sequences = np.array(speed_sequences, dtype=np.float32)
    pivot_labels = np.array(pivot_labels)

    print(f"\n[시퀀스] 총: {len(sequences)}, 피벗: {pivot_labels.sum()} ({100*pivot_labels.mean():.1f}%)")
    print(f"  shape: {sequences.shape}")

    return {
        'sequences': sequences,
        'theta': theta_sequences,
        'speed': speed_sequences,
        'pivot_labels': pivot_labels,
    }


def main():
    print("=" * 50)
    print("SDD 전처리 파이프라인")
    print("=" * 50)

    df = load_kinematics(CSV_PATH)
    data = create_sequences(df)

    SAVE_DIR.mkdir(exist_ok=True)
    np.savez(SAVE_DIR / "sdd_processed.npz", **data)
    print(f"\n저장 완료: {SAVE_DIR / 'sdd_processed.npz'}")


if __name__ == "__main__":
    main()

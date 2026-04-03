"""
하드코어 코너링 궤적 시각화
- 90도 이상 꺾는 테스트 구간 5개
- 관측(obs) + 정답(GT) + 예측(pred) 겹쳐 그리기
"""

import torch
import numpy as np
from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import TrajectoryComplexSSM

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 체크포인트 로드
    ckpt = torch.load(CKPT_DIR / "complex_ssm_best.pt", map_location=device, weights_only=False)
    config = ckpt['config']
    print(f"Checkpoint: epoch {ckpt['epoch']}, val ADE {ckpt['val_ade']:.4f}")

    model = TrajectoryComplexSSM(
        input_dim=4, d_model=config['d_model'], d_state=config['d_state'],
        n_layers=config['n_layers'], d_conv=config['d_conv'],
        expand=config['expand'], obs_len=config['obs_len'],
        pred_len=config['pred_len'], dropout=config['dropout'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # 데이터 로드 (테스트 셋)
    data = np.load(DATA_DIR / "sdd_processed.npz")
    sequences = data['sequences']  # (N, 20, 2)
    theta = data['theta']          # (N, 20) — dtheta per step

    N = len(sequences)
    indices = np.random.RandomState(42).permutation(N)
    test_idx = indices[int(0.85 * N):]

    obs_len = config['obs_len']   # 8
    pred_len = config['pred_len']  # 12

    test_seq = sequences[test_idx]    # (n_test, 20, 2)
    test_theta = theta[test_idx]      # (n_test, 20)

    # 예측 구간에서 "한번에 크게 꺾는" 궤적 찾기
    # 전체 궤적의 heading 변화를 누적해서 net turning angle 계산
    full_theta = test_theta  # (n_test, 20)

    # 예측 구간의 net heading change (부호 유지 누적 → 절대값)
    pred_theta = full_theta[:, obs_len:]
    net_turn = np.abs(pred_theta.sum(axis=1))  # net 방향 전환 (왕복 상쇄)
    cumulative_turn = np.abs(pred_theta).sum(axis=1)  # 총 |dtheta|

    # 이동 거리로 노이즈 필터링 (제자리 빙글빙글 제외)
    pred_disp = test_seq[:, obs_len:, :] - test_seq[:, obs_len - 1:obs_len, :]
    total_displacement = np.sqrt((
        (test_seq[:, -1, :] - test_seq[:, obs_len - 1, :]) ** 2
    ).sum(axis=-1))

    # 조건: net 90도+ 꺾이면서, 실제로 이동도 함 (displacement > 중앙값의 30%)
    disp_threshold = np.median(total_displacement) * 0.3
    threshold = np.pi / 2
    hardcore_mask = (net_turn >= threshold) & (total_displacement > disp_threshold)
    # 너무 빙글빙글 도는 건 제외 (누적/net 비율이 3 이하)
    ratio = cumulative_turn / (net_turn + 1e-8)
    hardcore_mask &= ratio < 3.0

    hardcore_indices = np.where(hardcore_mask)[0]
    print(f"90도+ 급커브 (필터 후): {len(hardcore_indices)} / {len(test_seq)}")

    if len(hardcore_indices) < 5:
        # fallback
        hardcore_indices = np.argsort(net_turn)[::-1][:5]
        print("Fallback: net turn 상위 5개")
    else:
        # net turn 크기 순으로 다양하게 5개
        sorted_idx = hardcore_indices[np.argsort(net_turn[hardcore_indices])[::-1]]
        # 상위에서 골고루 선택
        picks = []
        step = max(1, len(sorted_idx) // 5)
        for j in range(0, len(sorted_idx), step):
            picks.append(sorted_idx[j])
            if len(picks) == 5:
                break
        if len(picks) < 5:
            picks = list(sorted_idx[:5])
        hardcore_indices = np.array(picks)

    print(f"선택된 {len(hardcore_indices)}개:")
    for i in hardcore_indices:
        print(f"  net_turn={np.degrees(net_turn[i]):.0f}deg, "
              f"cumul={np.degrees(cumulative_turn[i]):.0f}deg, "
              f"disp={total_displacement[i]:.1f}")

    # 모델 추론
    obs_tensor = torch.FloatTensor(test_seq[hardcore_indices, :obs_len, :]).to(device)
    with torch.no_grad():
        pred_tensor = model(obs_tensor, return_phi=False)
    pred_np = pred_tensor.cpu().numpy()  # (5, 12, 2)

    gt_obs = test_seq[hardcore_indices, :obs_len, :]   # (5, 8, 2)
    gt_pred = test_seq[hardcore_indices, obs_len:, :]   # (5, 12, 2)

    # 시각화
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.suptitle(
        f'Complex SSM Hardcore Cornering (epoch {ckpt["epoch"]}, val ADE {ckpt["val_ade"]:.2f})',
        fontsize=14, fontweight='bold'
    )

    colors = {
        'obs': '#2196F3',       # blue
        'gt': '#4CAF50',        # green
        'pred': '#FF5722',      # red-orange
    }

    for i, ax in enumerate(axes):
        if i >= len(hardcore_indices):
            ax.axis('off')
            continue

        obs_xy = gt_obs[i]       # (8, 2)
        gt_xy = gt_pred[i]       # (12, 2)
        pr_xy = pred_np[i]       # (12, 2)

        # 관측 궤적
        ax.plot(obs_xy[:, 0], obs_xy[:, 1], '-o',
                color=colors['obs'], linewidth=2, markersize=4,
                label='Observed', zorder=3)
        # 시작점 강조
        ax.plot(obs_xy[0, 0], obs_xy[0, 1], 's',
                color=colors['obs'], markersize=8, zorder=4)

        # GT 미래 궤적 (obs 마지막 점에서 연결)
        gt_full = np.concatenate([obs_xy[-1:], gt_xy], axis=0)
        ax.plot(gt_full[:, 0], gt_full[:, 1], '-o',
                color=colors['gt'], linewidth=2, markersize=4,
                label='Ground Truth', zorder=2)

        # 예측 궤적 (obs 마지막 점에서 연결)
        pr_full = np.concatenate([obs_xy[-1:], pr_xy], axis=0)
        ax.plot(pr_full[:, 0], pr_full[:, 1], '--^',
                color=colors['pred'], linewidth=2, markersize=4,
                label='Predicted', zorder=2)

        # 끝점 강조
        ax.plot(gt_xy[-1, 0], gt_xy[-1, 1], '*',
                color=colors['gt'], markersize=12, zorder=4)
        ax.plot(pr_xy[-1, 0], pr_xy[-1, 1], '*',
                color=colors['pred'], markersize=12, zorder=4)

        # ADE / FDE 계산
        disp = np.sqrt(((pr_xy - gt_xy) ** 2).sum(axis=-1))
        ade = disp.mean()
        fde = disp[-1]
        turn_deg = np.degrees(net_turn[hardcore_indices[i]])

        ax.set_title(f'Turn {turn_deg:.0f}\u00b0  |  ADE {ade:.1f}  FDE {fde:.1f}', fontsize=11)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8, loc='best')

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = RESULT_DIR / 'hardcore_cornering.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

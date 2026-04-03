"""
φ_t vs θ_t 상관분석 + 시각화 (V2)
=================================
학습된 Complex SSM에서 φ_t를 추출하고
실제 회전각 θ_t와의 상관관계를 다층 분석

분석 방법:
1. 시각화 (시간축 overlay)
2. Pearson 상관 (선형)
3. Spearman 순위 상관 (단조)
4. Mutual Information (모든 의존성)
5. 조건부 분석 (피벗 vs 비피벗)
6. 레이어별/히든 디멘전별 분석
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from scipy import stats
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_regression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

from model import TrajectoryComplexSSM, TrajectoryRealSSM

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_model_and_data(device):
    """학습된 모델과 테스트 데이터 로드"""
    # 체크포인트 로드
    ckpt = torch.load(CKPT_DIR / "complex_ssm_V3_best.pt", map_location=device, weights_only=False)
    config = ckpt['config']

    model = TrajectoryComplexSSM(
        input_dim=4, d_model=config['d_model'], d_state=config['d_state'],
        n_layers=config['n_layers'], d_conv=config['d_conv'],
        expand=config['expand'], obs_len=config['obs_len'],
        pred_len=config['pred_len'], dropout=config['dropout'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    print(f"모델 로드 완료 (epoch {ckpt['epoch']}, ADE {ckpt['val_ade']:.4f})")

    # 데이터 로드
    data = np.load(DATA_DIR / "sdd_processed.npz")
    sequences = data['sequences']
    theta = data['theta']
    pivot_labels = data['pivot_labels']

    # 테스트 셋
    N = len(sequences)
    indices = np.random.RandomState(42).permutation(N)
    test_idx = indices[int(0.85 * N):]

    obs_len = config['obs_len']
    obs = torch.FloatTensor(sequences[test_idx, :obs_len, :])
    th = torch.FloatTensor(theta[test_idx, :obs_len])
    piv = pivot_labels[test_idx]

    test_loader = DataLoader(
        TensorDataset(obs, th, torch.LongTensor(piv)),
        batch_size=128, shuffle=False
    )

    return model, test_loader, config


def extract_all_phi(model, test_loader, device):
    """모든 레이어에서 φ_t 추출"""
    model.eval()

    all_layer_phis = None  # list of arrays per layer
    all_theta = []
    all_pivot = []

    with torch.no_grad():
        for obs, theta, piv in test_loader:
            obs = obs.to(device)
            layer_phis = model.extract_phi(obs)
            # layer_phis: list of (B, obs_len, d_state) per layer

            if all_layer_phis is None:
                all_layer_phis = [[] for _ in range(len(layer_phis))]

            for i, phi in enumerate(layer_phis):
                all_layer_phis[i].append(phi.numpy())

            all_theta.append(theta.numpy())
            all_pivot.append(piv.numpy())

    # Concatenate
    for i in range(len(all_layer_phis)):
        all_layer_phis[i] = np.concatenate(all_layer_phis[i], axis=0)

    all_theta = np.concatenate(all_theta, axis=0)
    all_pivot = np.concatenate(all_pivot, axis=0)

    n_layers = len(all_layer_phis)
    print(f"\nφ_t 추출 완료:")
    print(f"  레이어 수: {n_layers}")
    print(f"  Shape per layer: {all_layer_phis[0].shape}")
    print(f"  θ_t shape: {all_theta.shape}")
    print(f"  테스트 샘플: {len(all_pivot)} (pivot: {all_pivot.sum()})")

    return all_layer_phis, all_theta, all_pivot


def analyze_correlations(layer_phis, theta, pivot_labels):
    """전체 상관분석"""
    print("\n" + "=" * 60)
    print("φ_t vs θ_t 상관분석")
    print("=" * 60)

    results = {}
    n_layers = len(layer_phis)

    for layer_idx in range(n_layers):
        phi = layer_phis[layer_idx]  # (N, obs_len, d_state)
        d_state = phi.shape[2]

        print(f"\n--- Layer {layer_idx} ---")

        # 각 hidden dim별 Spearman 상관
        dim_correlations = []
        for d in range(d_state):
            fp = phi[:, :, d].flatten()
            ft = theta.flatten()
            valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
            if valid.sum() > 100:
                r, p = stats.spearmanr(fp[valid], ft[valid])
                dim_correlations.append({'dim': d, 'spearman_r': r, 'p_value': p})

        # 상관 높은 순으로 정렬
        dim_correlations.sort(key=lambda x: abs(x['spearman_r']), reverse=True)

        # Top 5 출력
        print(f"  Top 5 correlated dims:")
        for dc in dim_correlations[:5]:
            print(f"    dim {dc['dim']}: Spearman r={dc['spearman_r']:.4f} (p={dc['p_value']:.2e})")

        # Best dim 분석
        best_dim = dim_correlations[0]['dim']
        phi_best = phi[:, :, best_dim]

        fp = phi_best.flatten()
        ft = theta.flatten()
        valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
        fp, ft = fp[valid], ft[valid]

        # Pearson
        pearson_r, pearson_p = stats.pearsonr(fp, ft)
        # Spearman
        spearman_r, spearman_p = stats.spearmanr(fp, ft)
        # MI
        n_bins = 50
        phi_binned = np.digitize(fp, np.linspace(fp.min(), fp.max(), n_bins))
        theta_binned = np.digitize(ft, np.linspace(ft.min(), ft.max(), n_bins))
        mi = mutual_info_score(phi_binned, theta_binned)

        # MI regression (연속값)
        try:
            mi_reg = mutual_info_regression(
                fp.reshape(-1, 1),
                ft,
                n_neighbors=5,
                random_state=42
            )[0]
        except:
            mi_reg = 0.0

        print(f"\n  Best dim {best_dim} 전체 분석:")
        print(f"    Pearson:  r={pearson_r:.4f}, p={pearson_p:.2e}")
        print(f"    Spearman: r={spearman_r:.4f}, p={spearman_p:.2e}")
        print(f"    MI (discrete): {mi:.4f}")
        print(f"    MI (continuous): {mi_reg:.4f}")

        # 조건부 분석 (피벗 vs 비피벗)
        for label, name in [(1, 'Pivot'), (0, 'Non-Pivot')]:
            mask = pivot_labels == label
            if mask.sum() < 10:
                continue
            fp_cond = phi_best[mask].flatten()
            ft_cond = theta[mask].flatten()
            valid = ~(np.isnan(fp_cond) | np.isnan(ft_cond) |
                      np.isinf(fp_cond) | np.isinf(ft_cond))
            if valid.sum() > 100:
                sr, sp = stats.spearmanr(fp_cond[valid], ft_cond[valid])
                pr, pp = stats.pearsonr(fp_cond[valid], ft_cond[valid])
                print(f"    {name} (n={mask.sum()}): Pearson={pr:.4f}, Spearman={sr:.4f}")

        results[f'layer_{layer_idx}'] = {
            'best_dim': best_dim,
            'dim_correlations': dim_correlations[:10],
            'pearson_r': float(pearson_r),
            'spearman_r': float(spearman_r),
            'mi': float(mi),
            'mi_reg': float(mi_reg),
        }

    # Mean φ_t (전체 dim 평균) 분석
    print(f"\n--- All-layer Mean φ_t ---")
    all_phi_mean = np.stack([lp.mean(axis=2) for lp in layer_phis]).mean(axis=0)  # (N, obs_len)
    fp = all_phi_mean.flatten()
    ft = theta.flatten()
    valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
    fp, ft = fp[valid], ft[valid]
    sr, sp = stats.spearmanr(fp, ft)
    pr, pp = stats.pearsonr(fp, ft)
    print(f"  Pearson: r={pr:.4f}, Spearman: r={sr:.4f}")

    results['all_layer_mean'] = {
        'pearson_r': float(pr),
        'spearman_r': float(sr),
    }

    return results


def create_visualizations(layer_phis, theta, pivot_labels, results, config):
    """종합 시각화"""
    n_layers = len(layer_phis)

    fig = plt.figure(figsize=(24, 20))
    fig.suptitle('Mamba-3 Complex SSM: phi_t vs theta_t Analysis', fontsize=16, y=0.98)

    # ===== 1. 레이어별 best dim의 scatter =====
    for i in range(min(n_layers, 4)):
        ax = fig.add_subplot(4, 4, i + 1)
        best_dim = results[f'layer_{i}']['best_dim']
        phi = layer_phis[i][:, :, best_dim]

        fp = phi.flatten()
        ft = theta.flatten()

        pivot_mask = np.repeat(pivot_labels, theta.shape[1])
        non_piv = pivot_mask == 0
        piv = pivot_mask == 1

        ax.scatter(ft[non_piv], fp[non_piv], c='blue', alpha=0.02, s=1, rasterized=True)
        ax.scatter(ft[piv], fp[piv], c='red', alpha=0.05, s=2, rasterized=True)
        r = results[f'layer_{i}']['spearman_r']
        ax.set_title(f'Layer {i} (dim {best_dim}, r={r:.4f})', fontsize=10)
        ax.set_xlabel('theta_t')
        ax.set_ylabel('phi_t')

    # ===== 2. 시간축 overlay (피벗 시퀀스 샘플) =====
    pivot_idx = np.where(pivot_labels == 1)[0]
    if len(pivot_idx) > 0:
        samples = np.random.RandomState(42).choice(pivot_idx, min(6, len(pivot_idx)), replace=False)
        best_layer = 0
        best_dim = results[f'layer_0']['best_dim']

        for si, idx in enumerate(samples[:6]):
            ax = fig.add_subplot(4, 4, 5 + si)
            t_range = np.arange(theta.shape[1])
            theta_seq = theta[idx]
            phi_seq = layer_phis[best_layer][idx, :, best_dim]

            # θ_t
            ax.plot(t_range, theta_seq, 'b-o', markersize=3, label='theta_t', linewidth=1.5)
            # φ_t (스케일 정규화)
            if phi_seq.std() > 1e-8:
                phi_scaled = phi_seq * (theta_seq.std() / (phi_seq.std() + 1e-8))
                phi_scaled = phi_scaled - phi_scaled.mean() + theta_seq.mean()
            else:
                phi_scaled = phi_seq
            ax.plot(t_range, phi_scaled, 'r--s', markersize=3, label='phi_t (scaled)', linewidth=1.5)
            ax.set_title(f'Pivot Seq #{idx}', fontsize=9)
            ax.legend(fontsize=7)
            ax.set_xlabel('t')

    # ===== 3. Hidden dim별 상관계수 히트맵 =====
    ax = fig.add_subplot(4, 2, 5)
    # 각 레이어 x 각 dim의 Spearman r
    heatmap_data = np.zeros((n_layers, layer_phis[0].shape[2]))
    for i in range(n_layers):
        phi = layer_phis[i]
        for d in range(phi.shape[2]):
            fp = phi[:, :, d].flatten()
            ft = theta.flatten()
            valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
            if valid.sum() > 100:
                r, _ = stats.spearmanr(fp[valid], ft[valid])
                heatmap_data[i, d] = r

    im = ax.imshow(heatmap_data, aspect='auto', cmap='RdBu_r', vmin=-0.1, vmax=0.1)
    ax.set_xlabel('Hidden Dimension')
    ax.set_ylabel('Layer')
    ax.set_title('Spearman r: phi_t vs theta_t (per layer x dim)')
    plt.colorbar(im, ax=ax)

    # ===== 4. 학습 곡선 비교 =====
    ax = fig.add_subplot(4, 2, 6)
    for name, color, label in [('complex_ssm_V3', 'blue', 'Complex SSM'),
                                 ('real_ssm_V3', 'red', 'Real SSM')]:
        hist_path = LOG_DIR / f"{name}_history.json"
        if hist_path.exists():
            with open(hist_path) as f:
                hist = json.load(f)
            ax.plot(hist['val_ade'], color=color, label=label, linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation ADE')
    ax.set_title('Training Progress')
    ax.legend()

    # ===== 5. 모델 비교 바 차트 =====
    test_results_path = LOG_DIR / "test_resultsV3.json"
    if test_results_path.exists():
        with open(test_results_path) as f:
            test_results = json.load(f)

        ax = fig.add_subplot(4, 2, 7)
        categories = ['Overall', 'Pivot', 'Non-Pivot']
        complex_vals = [test_results['complex_ssm_V3']['overall_ade'],
                       test_results['complex_ssm_V3']['pivot_ade'],
                       test_results['complex_ssm_V3']['nonpivot_ade']]
        real_vals = [test_results['real_ssm_V3']['overall_ade'],
                    test_results['real_ssm_V3']['pivot_ade'],
                    test_results['real_ssm_V3']['nonpivot_ade']]

        x = np.arange(len(categories))
        w = 0.35
        ax.bar(x - w/2, complex_vals, w, label='Complex SSM', color='#2196F3')
        ax.bar(x + w/2, real_vals, w, label='Real SSM', color='#FF9800')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_ylabel('ADE')
        ax.set_title('ADE: Complex vs Real SSM')
        ax.legend()

        # FDE
        ax = fig.add_subplot(4, 2, 8)
        complex_fde = [test_results['complex_ssm_V3']['overall_fde'],
                       test_results['complex_ssm_V3']['pivot_fde'],
                       test_results['complex_ssm_V3']['nonpivot_fde']]
        real_fde = [test_results['real_ssm_V3']['overall_fde'],
                   test_results['real_ssm_V3']['pivot_fde'],
                   test_results['real_ssm_V3']['nonpivot_fde']]
        ax.bar(x - w/2, complex_fde, w, label='Complex SSM', color='#2196F3')
        ax.bar(x + w/2, real_fde, w, label='Real SSM', color='#FF9800')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_ylabel('FDE')
        ax.set_title('FDE: Complex vs Real SSM')
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(RESULT_DIR / 'analysis_V3.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n시각화 저장: {RESULT_DIR / 'analysis_V3.png'}")


def save_summary(corr_results):
    """결과 요약 저장"""
    lines = []
    lines.append("=" * 60)
    lines.append("EXPERIMENT V2 SUMMARY")
    lines.append("=" * 60)

    # 테스트 결과
    test_path = LOG_DIR / "test_resultsV3.json"
    if test_path.exists():
        with open(test_path) as f:
            test_results = json.load(f)
        lines.append(f"\n--- Model Comparison ---")
        lines.append(f"{'Metric':<20} {'Complex SSM':>15} {'Real SSM':>15} {'Diff':>10}")
        lines.append("-" * 60)
        for metric in ['overall_ade', 'overall_fde', 'pivot_ade', 'pivot_fde',
                       'nonpivot_ade', 'nonpivot_fde']:
            c = test_results['complex_ssm_V3'][metric]
            r = test_results['real_ssm_V3'][metric]
            diff = ((c - r) / r * 100) if r > 0 else 0
            lines.append(f"{metric:<20} {c:>15.4f} {r:>15.4f} {diff:>+9.1f}%")

    # 상관분석 결과
    lines.append(f"\n--- Correlation Analysis ---")
    for key, val in corr_results.items():
        if isinstance(val, dict) and 'spearman_r' in val:
            lines.append(f"\n[{key}]")
            lines.append(f"  Best dim: {val.get('best_dim', 'N/A')}")
            lines.append(f"  Pearson:  r={val.get('pearson_r', 0):.4f}")
            lines.append(f"  Spearman: r={val.get('spearman_r', 0):.4f}")
            lines.append(f"  MI (discrete): {val.get('mi', 0):.4f}")
            lines.append(f"  MI (continuous): {val.get('mi_reg', 0):.4f}")

    summary = "\n".join(lines)
    print(f"\n{summary}")

    with open(RESULT_DIR / "experiment_V3_summary.txt", 'w') as f:
        f.write(summary)

    with open(RESULT_DIR / "correlation_resultsV3.json", 'w') as f:
        # numpy 타입 변환
        def convert(obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return obj
        json.dump(corr_results, f, indent=2, default=convert)


def main():
    print("=" * 60)
    print("φ_t vs θ_t 상관분석 V2")
    print("=" * 60)

    device = get_device()

    # 모델 & 데이터 로드
    model, test_loader, config = load_model_and_data(device)

    # φ_t 추출
    layer_phis, theta, pivot_labels = extract_all_phi(model, test_loader, device)

    # 상관분석
    corr_results = analyze_correlations(layer_phis, theta, pivot_labels)

    # 시각화
    create_visualizations(layer_phis, theta, pivot_labels, corr_results, config)

    # 요약 저장
    save_summary(corr_results)

    print(f"\n모든 결과 저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()

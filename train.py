"""
학습 스크립트 (V2 — RTX 3060 CUDA)
- Complex SSM (Mamba-3 style)
- Real SSM (비교용)
- Static Complex SSM (S4D style, 비교용)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time
import os

from model import TrajectoryComplexSSM, TrajectoryRealSSM

# ===== 설정 =====
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# 하이퍼파라미터
CONFIG = {
    'd_model': 128,
    'd_state': 64,
    'n_layers': 4,
    'd_conv': 4,
    'expand': 2,
    'dropout': 0.1,
    'obs_len': 8,
    'pred_len': 12,
    'batch_size': 256,
    'epochs': 200,
    'lr': 5e-4,
    'weight_decay': 1e-5,
    'grad_clip': 1.0,
    'patience': 50,  # early stopping
    'lr_patience': 10,
    'lr_factor': 0.5,
    'min_lr': 1e-6,
}


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"CUDA: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple MPS")
    else:
        device = torch.device('cpu')
        print("Using CPU (warning: will be slow)")
    return device


def load_data():
    data = np.load(DATA_DIR / "sdd_processed.npz")
    return data['sequences'], data['theta'], data['pivot_labels']


def prepare_dataloaders(sequences, theta, pivot_labels, config):
    N = len(sequences)
    indices = np.random.RandomState(42).permutation(N)
    obs_len = config['obs_len']

    train_end = int(0.7 * N)
    val_end = int(0.85 * N)

    splits = {}
    for name, idx in [('train', indices[:train_end]),
                       ('val', indices[train_end:val_end]),
                       ('test', indices[val_end:])]:

        obs = torch.FloatTensor(sequences[idx, :obs_len, :])
        target = torch.FloatTensor(sequences[idx, obs_len:, :])
        th = torch.FloatTensor(theta[idx])
        piv = torch.LongTensor(pivot_labels[idx])

        dataset = TensorDataset(obs, target, th, piv)
        shuffle = (name == 'train')
        splits[name] = DataLoader(dataset, batch_size=config['batch_size'],
                                   shuffle=shuffle, num_workers=4, pin_memory=True)

        print(f"  {name}: {len(idx)} (pivot: {piv.sum().item()}, "
              f"{100*piv.float().mean().item():.1f}%)")

    return splits


def compute_ade_fde(pred, target):
    disp = torch.sqrt(((pred - target) ** 2).sum(dim=-1))
    ade = disp.mean(dim=-1)
    fde = disp[:, -1]
    return ade, fde


def train_one_epoch(model, loader, optimizer, device, grad_clip):
    model.train()
    total_loss = 0
    n_batches = 0

    for obs, target, _, _ in loader:
        obs, target = obs.to(device), target.to(device)

        if isinstance(model, TrajectoryComplexSSM):
            pred = model(obs, return_phi=False)
        else:
            pred = model(obs)

        loss = nn.MSELoss()(pred, target)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_ade, all_fde = [], []
    pivot_ade, pivot_fde = [], []
    nonpivot_ade, nonpivot_fde = [], []

    for obs, target, _, piv in loader:
        obs, target = obs.to(device), target.to(device)

        if isinstance(model, TrajectoryComplexSSM):
            pred = model(obs, return_phi=False)
        else:
            pred = model(obs)

        ade, fde = compute_ade_fde(pred, target)

        for i in range(len(piv)):
            a, f = ade[i].item(), fde[i].item()
            all_ade.append(a)
            all_fde.append(f)
            if piv[i] == 1:
                pivot_ade.append(a)
                pivot_fde.append(f)
            else:
                nonpivot_ade.append(a)
                nonpivot_fde.append(f)

    return {
        'overall_ade': np.mean(all_ade),
        'overall_fde': np.mean(all_fde),
        'pivot_ade': np.mean(pivot_ade) if pivot_ade else 0,
        'pivot_fde': np.mean(pivot_fde) if pivot_fde else 0,
        'nonpivot_ade': np.mean(nonpivot_ade) if nonpivot_ade else 0,
        'nonpivot_fde': np.mean(nonpivot_fde) if nonpivot_fde else 0,
    }


def train_model(model, train_loader, val_loader, device, config, model_name):
    print(f"\n{'='*60}")
    print(f"학습: {model_name}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"파라미터: {n_params:,}")
    print(f"{'='*60}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=config['lr_patience'],
        factor=config['lr_factor'], min_lr=config['min_lr']
    )

    best_val_ade = float('inf')
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_ade': [], 'val_fde': [],
               'pivot_ade': [], 'nonpivot_ade': [], 'lr': []}

    start_time = time.time()

    pbar = tqdm(range(config['epochs']), desc=model_name)
    for epoch in pbar:
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, config['grad_clip'])

        # Validate
        val_results = evaluate(model, val_loader, device)
        val_ade = val_results['overall_ade']

        # Learning rate schedule
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_ade)

        # History
        history['train_loss'].append(train_loss)
        history['val_ade'].append(val_ade)
        history['val_fde'].append(val_results['overall_fde'])
        history['pivot_ade'].append(val_results['pivot_ade'])
        history['nonpivot_ade'].append(val_results['nonpivot_ade'])
        history['lr'].append(current_lr)

        # Incremental save so history is available during training
        with open(LOG_DIR / f"{model_name}_history.json", 'w') as f:
            json.dump(history, f)

        # Best model
        if val_ade < best_val_ade:
            best_val_ade = val_ade
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0

            # 체크포인트 저장
            torch.save({
                'model_state': best_state,
                'epoch': epoch,
                'val_ade': val_ade,
                'config': config,
            }, CKPT_DIR / f"{model_name}_best.pt")
        else:
            patience_counter += 1

        # Progress bar
        pbar.set_postfix({
            'loss': f'{train_loss:.2f}',
            'ADE': f'{val_ade:.2f}',
            'best': f'{best_val_ade:.2f}',
            'piv': f'{val_results["pivot_ade"]:.2f}',
            'lr': f'{current_lr:.1e}',
        })

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

    elapsed = time.time() - start_time
    print(f"  학습 완료: {elapsed/60:.1f}분, Best ADE: {best_val_ade:.4f}")

    # Best model 로드
    model.load_state_dict(best_state)
    model.to(device)

    # History 저장
    with open(LOG_DIR / f"{model_name}_history.json", 'w') as f:
        json.dump(history, f)

    return model, history


def main():
    print("=" * 60)
    print("Mamba-3 Complex SSM 궤적 예측 실험 V2")
    print("=" * 60)

    device = get_device()

    # 데이터 로드
    sequences, theta, pivot_labels = load_data()
    print(f"\n데이터: {sequences.shape[0]} sequences, "
          f"pivot {pivot_labels.sum()} ({100*pivot_labels.mean():.1f}%)")

    # 데이터로더
    print("\n데이터 분할:")
    splits = prepare_dataloaders(sequences, theta, pivot_labels, CONFIG)

    # ===== 모델 1: Complex SSM (Mamba-3 style) =====
    complex_model = TrajectoryComplexSSM(
        input_dim=4, d_model=CONFIG['d_model'], d_state=CONFIG['d_state'],
        n_layers=CONFIG['n_layers'], d_conv=CONFIG['d_conv'],
        expand=CONFIG['expand'], obs_len=CONFIG['obs_len'],
        pred_len=CONFIG['pred_len'], dropout=CONFIG['dropout'],
    ).to(device)

    complex_model, complex_history = train_model(
        complex_model, splits['train'], splits['val'],
        device, CONFIG, 'complex_ssm_V3'
    )

    # ===== 모델 2: Real SSM (비교용) =====
    real_model = TrajectoryRealSSM(
        input_dim=4, d_model=CONFIG['d_model'], d_state=CONFIG['d_state'] * 2,
        n_layers=CONFIG['n_layers'], d_conv=CONFIG['d_conv'],
        expand=CONFIG['expand'], obs_len=CONFIG['obs_len'],
        pred_len=CONFIG['pred_len'], dropout=CONFIG['dropout'],
    ).to(device)

    real_model, real_history = train_model(
        real_model, splits['train'], splits['val'],
        device, CONFIG, 'real_ssm_V3'
    )

    # ===== 테스트 평가 =====
    print("\n" + "=" * 60)
    print("테스트 평가")
    print("=" * 60)

    for name, model in [('Complex SSM', complex_model), ('Real SSM', real_model)]:
        results = evaluate(model, splits['test'], device)
        print(f"\n[{name}]")
        print(f"  Overall: ADE={results['overall_ade']:.4f}, FDE={results['overall_fde']:.4f}")
        print(f"  Pivot:   ADE={results['pivot_ade']:.4f}, FDE={results['pivot_fde']:.4f}")
        print(f"  Non-Piv: ADE={results['nonpivot_ade']:.4f}, FDE={results['nonpivot_fde']:.4f}")

    # 결과 저장
    test_results = {}
    for name, model in [('complex_ssm_V3', complex_model), ('real_ssm_V3', real_model)]:
        test_results[name] = evaluate(model, splits['test'], device)

    with open(LOG_DIR / "test_resultsV3.json", 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\n체크포인트 저장: {CKPT_DIR}")
    print(f"로그 저장: {LOG_DIR}")
    print("다음 단계: python analyze.py")


if __name__ == "__main__":
    main()

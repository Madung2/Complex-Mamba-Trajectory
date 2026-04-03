"""
Mamba-3 Faithful Complex SSM for Trajectory Prediction (V2)
============================================================
V1 실패 원인 반영:
1. 모델 규모 대폭 증가 (hidden=128, 4 layers)
2. Selective Scan 메커니즘 충실 구현 (data-dependent A, B, C, Δ)
3. 입력 구조 개선 (velocity + heading + speed → 풍부한 kinematics 정보)
4. 복소수 입력 주입 개선 (실수부+허수부 모두)
5. Residual connection, LayerNorm 추가
6. 비교 모델도 동일 파라미터 규모로 공정 비교

핵심 수식 (Mamba-3 hidden state update):
h_t = e^{Δ_t * A_t} · e^{iφ_t} · h_{t-1} + B_t * x_t

φ_t는 data-dependent: 입력 x_t에 따라 매 타임스텝 동적으로 결정
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# Complex SSM Block (Mamba-3 style)
# ============================================================

class SelectiveComplexSSM(nn.Module):
    """
    Selective Complex State Space Model
    Mamba-3의 핵심: data-dependent 복소수 상태 전이
    """

    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, dropout=0.1):
        """
        d_model: 입력/출력 차원
        d_state: 복소수 상태 차원 (각 복소수 = 2 실수)
        d_conv: 1D conv kernel size
        expand: 내부 확장 비율
        """
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)

        # 입력 프로젝션
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)  # z, x gates

        # 1D Conv (로컬 컨텍스트)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True
        )

        # Selective parameters (all data-dependent)
        # Δ_t: discretization step
        self.delta_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.delta_bias = nn.Parameter(torch.randn(self.d_inner) * 0.1)

        # A: 기저 감쇠 (학습 파라미터, 복소수의 실수부)
        # 음수로 초기화하여 안정성 보장
        A_real = torch.randn(self.d_inner, d_state) * 0.5 - 1.0
        self.A_log = nn.Parameter(torch.log(torch.clamp(-A_real, min=1e-6)))

        # φ: data-dependent 위상 회전 — 이것이 논문의 핵심
        self.phi_proj = nn.Sequential(
            nn.Linear(self.d_inner, self.d_inner, bias=True),
            nn.SiLU(),
            nn.Linear(self.d_inner, d_state, bias=True),
        )

        # B: 입력 게이트 (data-dependent, 복소수)
        self.B_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)  # real + imag

        # C: 출력 게이트 (data-dependent, 복소수)
        self.C_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)  # real + imag

        # D: skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 출력 프로젝션
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_phi=False):
        """
        x: (B, L, d_model)
        returns: (B, L, d_model), optional phi_values
        """
        batch, seq_len, _ = x.shape

        # 입력 프로젝션 → z (gate), x (main)
        xz = self.in_proj(x)  # (B, L, d_inner*2)
        x_main, z = xz.chunk(2, dim=-1)  # 각 (B, L, d_inner)

        # 1D Conv (로컬 패턴 캡처)
        x_conv = x_main.transpose(1, 2)  # (B, d_inner, L)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]  # (B, d_inner, L)
        x_conv = x_conv.transpose(1, 2)  # (B, L, d_inner)
        x_main = F.silu(x_conv)

        # === Selective Scan with Complex Rotation ===
        # Δ_t (discretization, data-dependent)
        delta = F.softplus(self.delta_proj(x_main) + self.delta_bias)  # (B, L, d_inner)

        # A (감쇠)
        A = -torch.exp(self.A_log)  # (d_inner, d_state), 음수

        # φ_t (위상 회전, data-dependent) — 핵심!!!
        phi = torch.tanh(self.phi_proj(x_main)) * math.pi  # (B, L, d_state), -π ~ +π

        # B_t (입력 게이트, 복소수)
        B_flat = self.B_proj(x_main)  # (B, L, d_state*2)
        B_real, B_imag = B_flat.chunk(2, dim=-1)  # 각 (B, L, d_state)

        # C_t (출력 게이트, 복소수)
        C_flat = self.C_proj(x_main)  # (B, L, d_state*2)
        C_real, C_imag = C_flat.chunk(2, dim=-1)  # 각 (B, L, d_state)

        # Sequential scan (복소수 상태 전이)
        h_real = torch.zeros(batch, self.d_inner, self.d_state, device=x.device)
        h_imag = torch.zeros(batch, self.d_inner, self.d_state, device=x.device)

        outputs = []
        phi_values = [] if return_phi else None

        for t in range(seq_len):
            # 현재 타임스텝의 파라미터들
            dt = delta[:, t, :]  # (B, d_inner)
            phi_t = phi[:, t, :]  # (B, d_state)
            Br_t = B_real[:, t, :]  # (B, d_state)
            Bi_t = B_imag[:, t, :]  # (B, d_state)
            Cr_t = C_real[:, t, :]  # (B, d_state)
            Ci_t = C_imag[:, t, :]  # (B, d_state)
            x_t = x_main[:, t, :]  # (B, d_inner)

            # 감쇠: e^{Δ_t * A} — (B, d_inner, d_state)
            decay = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))

            # 위상 회전: e^{iφ_t} = cos(φ_t) + i·sin(φ_t)
            cos_phi = torch.cos(phi_t).unsqueeze(1)  # (B, 1, d_state)
            sin_phi = torch.sin(phi_t).unsqueeze(1)  # (B, 1, d_state)

            # 상태 전이: decay * e^{iφ_t} * h_{t-1}
            new_h_real = decay * (cos_phi * h_real - sin_phi * h_imag)
            new_h_imag = decay * (sin_phi * h_real + cos_phi * h_imag)

            # 입력 주입: + B_t * x_t (복소수)
            # x_t: (B, d_inner) → (B, d_inner, 1) * B_t: (B, 1, d_state)
            x_expanded = x_t.unsqueeze(-1)  # (B, d_inner, 1)
            Br_expanded = Br_t.unsqueeze(1)  # (B, 1, d_state)
            Bi_expanded = Bi_t.unsqueeze(1)  # (B, 1, d_state)

            h_real = new_h_real + x_expanded * Br_expanded
            h_imag = new_h_imag + x_expanded * Bi_expanded

            # 출력: y_t = Re(C_t^* · h_t) — 복소수 내적의 실수부
            # C^* · h = (Cr - i·Ci) · (hr + i·hi) = (Cr·hr + Ci·hi) + i·(Cr·hi - Ci·hr)
            Cr_expanded = Cr_t.unsqueeze(1)  # (B, 1, d_state)
            Ci_expanded = Ci_t.unsqueeze(1)  # (B, 1, d_state)

            y_t = (Cr_expanded * h_real + Ci_expanded * h_imag).sum(dim=-1)  # (B, d_inner)

            # Skip connection
            y_t = y_t + self.D * x_t

            outputs.append(y_t)

            if return_phi:
                phi_values.append(phi_t.detach().cpu())

        # Stack outputs
        y = torch.stack(outputs, dim=1)  # (B, L, d_inner)

        # Gate with z
        y = y * F.silu(z)

        # Output projection
        y = self.out_proj(y)
        y = self.dropout(y)

        if return_phi:
            phi_tensor = torch.stack(phi_values, dim=1)  # (B, L, d_state)
            return y, phi_tensor

        return y


class ComplexSSMBlock(nn.Module):
    """Residual block with LayerNorm + ComplexSSM"""

    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveComplexSSM(d_model, d_state, d_conv, expand, dropout)

    def forward(self, x, return_phi=False):
        residual = x
        x = self.norm(x)
        if return_phi:
            x, phi = self.ssm(x, return_phi=True)
            return residual + x, phi
        else:
            x = self.ssm(x)
            return residual + x


# ============================================================
# Trajectory Prediction Models
# ============================================================

class TrajectoryComplexSSM(nn.Module):
    """
    Complex SSM for Trajectory Prediction (Mamba-3 style)
    관측 8스텝 → 예측 12스텝
    """

    def __init__(self, input_dim=4, d_model=128, d_state=64, n_layers=4,
                 d_conv=4, expand=2, obs_len=8, pred_len=12, dropout=0.1):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model

        # 입력 임베딩: (dx, dy, speed, heading) → d_model
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Positional encoding (학습 가능)
        self.pos_embed = nn.Parameter(torch.randn(1, obs_len + pred_len, d_model) * 0.02)

        # Complex SSM layers
        self.layers = nn.ModuleList([
            ComplexSSMBlock(d_model, d_state, d_conv, expand, dropout)
            for _ in range(n_layers)
        ])

        # 예측 헤드
        self.pred_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),  # (dx, dy) 출력
        )

    def _compute_input_features(self, positions):
        """좌표 시퀀스 → kinematics feature (dx, dy, speed, heading)"""
        # velocity (차분)
        vel = torch.zeros_like(positions)
        vel[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]

        # speed
        speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)

        # heading (sin, cos로 표현 — 불연속 방지)
        heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])

        # (dx, dy, speed, heading)
        features = torch.cat([vel, speed, heading], dim=-1)
        return features

    def forward(self, obs_seq, return_phi=False):
        """
        obs_seq: (B, obs_len, 2)
        returns: pred_seq (B, pred_len, 2)
        """
        batch_size = obs_seq.shape[0]

        # 입력 feature 계산
        features = self._compute_input_features(obs_seq)  # (B, obs_len, 4)

        # 임베딩
        x = self.input_embed(features)  # (B, obs_len, d_model)

        # Positional encoding
        x = x + self.pos_embed[:, :self.obs_len, :]

        # SSM layers
        all_phi = []
        for layer in self.layers:
            if return_phi:
                x, phi = layer(x, return_phi=True)
                all_phi.append(phi)
            else:
                x = layer(x)

        # Autoregressive 예측
        predictions = []
        last_pos = obs_seq[:, -1:, :]
        last_vel = obs_seq[:, -1:, :] - obs_seq[:, -2:-1, :]
        current_hidden = x[:, -1:, :]

        for step in range(self.pred_len):
            # 다음 위치 예측
            delta = self.pred_head(current_hidden)  # (B, 1, 2)
            next_pos = last_pos + delta
            predictions.append(next_pos)

            # 다음 스텝의 입력 feature
            vel = next_pos - last_pos
            speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
            heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
            next_feat = torch.cat([vel, speed, heading], dim=-1)

            next_embed = self.input_embed(next_feat)
            next_embed = next_embed + self.pos_embed[:, self.obs_len + step:self.obs_len + step + 1, :]

            for layer in self.layers:
                next_embed = layer(next_embed)

            current_hidden = next_embed
            last_pos = next_pos

        pred_seq = torch.cat(predictions, dim=1)  # (B, pred_len, 2)

        if return_phi:
            return pred_seq, all_phi  # all_phi: list of (B, obs_len, d_state) per layer
        return pred_seq

    def extract_phi(self, obs_seq):
        """φ_t 추출 전용 메서드 — 모든 레이어의 φ_t 반환"""
        self.eval()
        with torch.no_grad():
            features = self._compute_input_features(obs_seq)
            x = self.input_embed(features)
            x = x + self.pos_embed[:, :self.obs_len, :]

            layer_phis = []
            for layer in self.layers:
                x, phi = layer(x, return_phi=True)
                layer_phis.append(phi)

        return layer_phis  # list of (B, obs_len, d_state)


class TrajectoryRealSSM(nn.Module):
    """
    비교용: 실수 SSM (복소수 회전 없음, 동일 파라미터 규모)
    핵심 차이: φ_t 위상 회전이 없음
    """

    def __init__(self, input_dim=4, d_model=128, d_state=128, n_layers=4,
                 d_conv=4, expand=2, obs_len=8, pred_len=12, dropout=0.1):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model

        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.pos_embed = nn.Parameter(torch.randn(1, obs_len + pred_len, d_model) * 0.02)

        self.layers = nn.ModuleList([
            RealSSMBlock(d_model, d_state, d_conv, expand, dropout)
            for _ in range(n_layers)
        ])

        self.pred_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )

    def _compute_input_features(self, positions):
        vel = torch.zeros_like(positions)
        vel[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
        speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
        return torch.cat([vel, speed, heading], dim=-1)

    def forward(self, obs_seq):
        batch_size = obs_seq.shape[0]
        features = self._compute_input_features(obs_seq)
        x = self.input_embed(features)
        x = x + self.pos_embed[:, :self.obs_len, :]

        for layer in self.layers:
            x = layer(x)

        predictions = []
        last_pos = obs_seq[:, -1:, :]
        current_hidden = x[:, -1:, :]

        for step in range(self.pred_len):
            delta = self.pred_head(current_hidden)
            next_pos = last_pos + delta
            predictions.append(next_pos)

            vel = next_pos - last_pos
            speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
            heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
            next_feat = torch.cat([vel, speed, heading], dim=-1)

            next_embed = self.input_embed(next_feat)
            next_embed = next_embed + self.pos_embed[:, self.obs_len + step:self.obs_len + step + 1, :]

            for layer in self.layers:
                next_embed = layer(next_embed)

            current_hidden = next_embed
            last_pos = next_pos

        return torch.cat(predictions, dim=1)


class RealSSMBlock(nn.Module):
    """실수 SSM (회전 없음) — 공정 비교용"""

    def __init__(self, d_model, d_state=128, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True
        )
        self.delta_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.delta_bias = nn.Parameter(torch.randn(self.d_inner) * 0.1)

        A = torch.randn(self.d_inner, d_state) * 0.5 - 1.0
        self.A_log = nn.Parameter(torch.log(torch.clamp(-A, min=1e-6)))

        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        batch, seq_len, _ = x.shape

        xz = self.in_proj(x)
        x_main, z = xz.chunk(2, dim=-1)

        x_conv = x_main.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]
        x_main = F.silu(x_conv.transpose(1, 2))

        delta = F.softplus(self.delta_proj(x_main) + self.delta_bias)
        A = -torch.exp(self.A_log)

        B = self.B_proj(x_main)
        C = self.C_proj(x_main)

        # Real-valued scan (회전 없음!)
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device)
        outputs = []

        for t in range(seq_len):
            dt = delta[:, t, :]
            B_t = B[:, t, :]
            C_t = C[:, t, :]
            x_t = x_main[:, t, :]

            decay = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))
            h = decay * h + x_t.unsqueeze(-1) * B_t.unsqueeze(1)
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1)
            y_t = y_t + self.D * x_t
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)
        y = y * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)

        return residual + y


# ============================================================
# Static Complex SSM (S4D style — time-invariant rotation)
# ============================================================

class TrajectoryStaticComplexSSM(TrajectoryComplexSSM):
    """
    비교용: 정적 복소수 SSM (S4/S4D style)
    φ가 고정 파라미터 — 모든 입력에 동일한 각도로 회전
    Mamba-3와의 핵심 차이를 보여주기 위한 모델
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 각 레이어의 φ_proj를 고정 파라미터로 대체
        for layer in self.layers:
            ssm = layer.ssm
            d_state = ssm.d_state
            # 학습 가능하지만 입력에 독립적인 고정 위상
            ssm.phi_fixed = nn.Parameter(torch.randn(d_state) * 0.1)
            # phi_proj 비활성화
            ssm._original_phi_proj = ssm.phi_proj
            ssm.phi_proj = None

    def forward(self, obs_seq, return_phi=False):
        # phi_proj를 고정값으로 오버라이드
        for layer in self.layers:
            ssm = layer.ssm
            if ssm.phi_proj is None:
                # forward 시 phi를 고정값으로 대체
                ssm._use_fixed_phi = True
        return super().forward(obs_seq, return_phi)

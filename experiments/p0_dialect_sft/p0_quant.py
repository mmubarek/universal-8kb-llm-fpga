"""Universal 8 KB INT8 Codebook (P0) + Block-64 Walsh-Hadamard Quantization & SFT.

Implements both Workstream 4 hardware-ML co-design paths from Paper 1:
- Option A (``codebook_scale``): Freeze all 12-bit DRAM weight indices (0 extra DRAM bytes,
  0 FPGA RTL changes) and fine-tune only the shared 8 KB INT8 codebook (via STE) + per-row scales.
- Option B (``p0_lora``): Keep the 5.32x-compressed P0 base weights frozen and train rsLoRA
  adapters on top of the P0-quantized Transformer.
"""
from __future__ import annotations

import gc
import hashlib
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - host without torch still tests NumPy/hardware helpers
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


CODEBOOK_ENTRIES = 2048
GROUP_DIM = 4
HADAMARD_BLOCK = 64
DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------------------------------
# NumPy & Hardware-Exact Helpers (Always Importable Without PyTorch)
# --------------------------------------------------------------------------------------------------
_NP_H64_CACHE: Optional[np.ndarray] = None


def hadamard64_matrix_np() -> np.ndarray:
    """Return the normalized orthogonal (64, 64) Sylvester Walsh-Hadamard matrix (H64 / 8)."""
    global _NP_H64_CACHE
    if _NP_H64_CACHE is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        _NP_H64_CACHE = (h / 8.0).astype(np.float32)
    return _NP_H64_CACHE


def fwht64_numpy(x: np.ndarray) -> np.ndarray:
    """Apply normalized Block-64 Walsh-Hadamard transform along the last dimension."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % HADAMARD_BLOCK != 0:
        raise ValueError(f"Last dim must be a multiple of 64, got {arr.shape[-1]}")
    h64 = hadamard64_matrix_np()
    orig_shape = arr.shape
    blocks = arr.reshape(-1, orig_shape[-1] // HADAMARD_BLOCK, HADAMARD_BLOCK)
    out = blocks @ h64
    return out.reshape(orig_shape)


def deterministic_sign_vector_np(name: str, length: int, seed: int = 42) -> np.ndarray:
    """Generate a reproducible {-1, +1} int8 diagonal sign vector from a layer name + seed."""
    digest = hashlib.sha256(f"{seed}:{name}:{length}".encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(rng_seed)
    bits = rng.integers(0, 2, size=(length,), dtype=np.int8)
    return np.where(bits == 1, np.int8(1), np.int8(-1)).astype(np.int8)


def pack_indices_12bit_np(indices: np.ndarray, signs: np.ndarray) -> bytes:
    """Pack centroid indices [0..2047] and signs {0:+1, 1:-1} matching e4_golden_vectors.py.

    Eight 12-bit codes (code12 = (sgn1 << 11) | idx11) pack little-endian into 12 bytes (96 bits).
    """
    idx_flat = np.asarray(indices, dtype=np.int64).reshape(-1)
    sgn_flat = np.asarray(signs, dtype=np.int64).reshape(-1)
    if len(idx_flat) != len(sgn_flat) or len(idx_flat) % 8 != 0:
        raise ValueError(f"Expected equal-length arrays multiple of 8, got {len(idx_flat)} and {len(sgn_flat)}")
    g = idx_flat.reshape(-1, 8) & 0x7FF
    s = (sgn_flat.reshape(-1, 8) & 0x1) << 11
    codes = g | s
    shifts = np.arange(8, dtype=np.int64) * 12
    out = bytearray(len(g) * 12)
    for row_i, row in enumerate(codes):
        word96 = 0
        for val, sh in zip(row.tolist(), shifts.tolist()):
            word96 |= val << sh
        out[row_i * 12 : (row_i + 1) * 12] = word96.to_bytes(12, "little")
    return bytes(out)


def unpack_indices_12bit_np(blob: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of ``pack_indices_12bit_np`` returning (indices [int32], signs {0,1} [int32])."""
    if len(blob) % 12 != 0:
        raise ValueError(f"Packed 12-bit blob length must be a multiple of 12, got {len(blob)}")
    n_groups = len(blob) // 12
    indices = np.empty(n_groups * 8, dtype=np.int32)
    signs = np.empty(n_groups * 8, dtype=np.int32)
    for g in range(n_groups):
        word96 = int.from_bytes(blob[g * 12 : (g + 1) * 12], "little")
        for k in range(8):
            c = (word96 >> (k * 12)) & 0xFFF
            indices[g * 8 + k] = c & 0x7FF
            signs[g * 8 + k] = (c >> 11) & 0x1
    return indices, signs


# --------------------------------------------------------------------------------------------------
# PyTorch P0 Modules & Vector-GPTQ Quantization
# --------------------------------------------------------------------------------------------------
if HAS_TORCH:
    _TORCH_H64_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}

    def _get_torch_h64(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), str(dtype))
        cached = _TORCH_H64_CACHE.get(key)
        if cached is None:
            cached = torch.from_numpy(hadamard64_matrix_np()).to(device=device, dtype=dtype)
            _TORCH_H64_CACHE[key] = cached
        return cached

    def fwht64_torch(x: torch.Tensor) -> torch.Tensor:
        """Autograd-native orthogonal Block-64 Walsh-Hadamard transform along last dimension."""
        if x.shape[-1] % HADAMARD_BLOCK != 0:
            raise ValueError(f"Last dim must be a multiple of 64, got {x.shape[-1]}")
        h64 = _get_torch_h64(x.device, x.dtype)
        orig_shape = x.shape
        blocks = x.reshape(-1, orig_shape[-1] // HADAMARD_BLOCK, HADAMARD_BLOCK)
        return (blocks @ h64).reshape(orig_shape)

    def _rotate_weight_matrix(W: torch.Tensor, s_r: torch.Tensor, s_c: torch.Tensor) -> torch.Tensor:
        """Compute W' = Q_R @ W @ Q_C^T = H64 (S_R W S_C) H64 in float32."""
        w_f = W.detach().to(torch.float32)
        sr = s_r.to(device=w_f.device, dtype=torch.float32).unsqueeze(1)
        sc = s_c.to(device=w_f.device, dtype=torch.float32).unsqueeze(0)
        scaled = sr * w_f * sc
        right = fwht64_torch(scaled)
        both = fwht64_torch(right.transpose(0, 1)).transpose(0, 1)
        return both

    def _unrotate_weight_matrix(w_rot: torch.Tensor, s_r: torch.Tensor, s_c: torch.Tensor) -> torch.Tensor:
        """Compute exact W_eff = Q_R^T @ W_rot @ Q_C = diag(s_r) H64 W_rot H64 diag(s_c) in float32."""
        w_f = w_rot.detach().to(torch.float32)
        right = fwht64_torch(w_f) * s_c.to(device=w_f.device, dtype=torch.float32).unsqueeze(0)
        both = fwht64_torch(right.transpose(0, 1)).transpose(0, 1) * s_r.to(device=w_f.device, dtype=torch.float32).unsqueeze(1)
        return both

    def _rotate_hessian(H: torch.Tensor, s_c: torch.Tensor) -> torch.Tensor:
        """Compute H' = Q_C @ H @ Q_C^T = H64 (S_C H S_C) H64 in float32."""
        h_f = H.detach().to(torch.float32)
        sc = s_c.to(device=h_f.device, dtype=torch.float32)
        scaled = (sc.unsqueeze(1) * h_f) * sc.unsqueeze(0)
        right = fwht64_torch(scaled)
        both = fwht64_torch(right.transpose(0, 1)).transpose(0, 1)
        return 0.5 * (both + both.transpose(0, 1))

    def antipodal_nearest_chunked(
        vecs: torch.Tensor, cb: torch.Tensor, chunk_size: int = 65536
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (idx [0..K-1], sgn {-1,+1}) minimizing ||v - sgn * cb[idx]||^2."""
        v_flat = vecs.reshape(-1, GROUP_DIM).to(torch.float32)
        cb_f = cb.to(device=v_flat.device, dtype=torch.float32)
        cb_norm2 = (cb_f * cb_f).sum(dim=1).unsqueeze(0)  # (1, K)
        n = v_flat.shape[0]
        idx_out = torch.empty(n, dtype=torch.int64, device=v_flat.device)
        sgn_out = torch.empty(n, dtype=torch.int8, device=v_flat.device)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            dots = v_flat[start:end] @ cb_f.transpose(0, 1)  # (B, K)
            scores = cb_norm2 - 2.0 * dots.abs()
            best_idx = torch.argmin(scores, dim=1)
            best_dots = dots.gather(1, best_idx.unsqueeze(1)).squeeze(1)
            idx_out[start:end] = best_idx
            sgn_out[start:end] = torch.where(best_dots >= 0, 1, -1).to(torch.int8)
        return idx_out, sgn_out

    class UniversalP0Codebook(nn.Module):
        """Single shared 8 KB INT8 (2048 x 4) antipodal codebook with INT8 STE forward pass."""

        def __init__(self, init_cb: torch.Tensor):
            super().__init__()
            if init_cb.shape != (CODEBOOK_ENTRIES, GROUP_DIM):
                raise ValueError(f"Expected ({CODEBOOK_ENTRIES}, {GROUP_DIM}), got {tuple(init_cb.shape)}")
            self.cb_fp = nn.Parameter(init_cb.detach().clone().to(torch.float32))

        def current_scale(self) -> torch.Tensor:
            return self.cb_fp.detach().abs().amax().clamp_min(1e-8) / 127.0

        def effective_codebook(self, dtype: torch.dtype) -> torch.Tensor:
            scale = self.current_scale()
            q = torch.clamp(torch.round(self.cb_fp / scale), -127.0, 127.0)
            cb_q = q * scale
            cb_ste = self.cb_fp + (cb_q - self.cb_fp).detach()
            return cb_ste.to(dtype)

        @torch.no_grad()
        def export_int8(self) -> Tuple[np.ndarray, float]:
            scale = float(self.current_scale().item())
            cb_int8 = torch.clamp(torch.round(self.cb_fp / scale), -127.0, 127.0).to(torch.int8)
            return cb_int8.cpu().numpy(), scale

    class P0Linear(nn.Module):
        """Quantized linear layer using Universal 8 KB Codebook + Block-64 FWHT + optional LoRA."""

        def __init__(
            self,
            in_features: int,
            out_features: int,
            codebook: UniversalP0Codebook,
            idx_u11: torch.Tensor,
            sgn_b1: torch.Tensor,
            row_scales: torch.Tensor,
            s_r: torch.Tensor,
            s_c: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ):
            super().__init__()
            if in_features % HADAMARD_BLOCK != 0 or out_features % HADAMARD_BLOCK != 0:
                raise ValueError(
                    f"P0Linear dims must be multiples of 64, got out={out_features}, in={in_features}"
                )
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.codebook = codebook
            self.register_buffer("idx_u11", idx_u11.detach().clone().to(torch.int16))
            self.register_buffer("sgn_b1", sgn_b1.detach().clone().to(torch.int8))
            self.register_buffer("s_r", s_r.detach().clone().to(torch.int8))
            self.register_buffer("s_c", s_c.detach().clone().to(torch.int8))
            self.row_scales = nn.Parameter(row_scales.detach().clone().to(torch.float32))
            if bias is not None:
                self.register_buffer("bias", bias.detach().clone().to(torch.float32))
            else:
                self.bias = None

            self.lora_enabled = False
            self.lora_r = 0
            self.lora_alpha = 0.0
            self.lora_scale = 0.0
            self.lora_A: Optional[nn.Parameter] = None
            self.lora_B: Optional[nn.Parameter] = None
            self._w_eff_cache: Optional[torch.Tensor] = None

        def enable_lora(self, r: int = 32, alpha: float = 64.0, use_rslora: bool = True) -> None:
            dev = self.idx_u11.device
            if self.lora_A is None or self.lora_r != r:
                lora_a = torch.empty((r, self.in_features), dtype=torch.float32, device=dev)
                nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
                lora_b = torch.zeros((self.out_features, r), dtype=torch.float32, device=dev)
                self.lora_A = nn.Parameter(lora_a)
                self.lora_B = nn.Parameter(lora_b)
            self.lora_r = int(r)
            self.lora_alpha = float(alpha)
            self.lora_scale = float(alpha) / math.sqrt(float(r)) if use_rslora else float(alpha) / float(r)
            self.lora_enabled = True

        def disable_lora(self) -> None:
            self.lora_enabled = False

        @torch.no_grad()
        def cache_effective_weight(self, dtype: torch.dtype) -> None:
            """Materialize exact frozen W_eff in memory for native cuBLAS GEMM during eval/gen/LoRA."""
            w_rot = self.dequantize_rotated_weight(torch.float32)
            self._w_eff_cache = _unrotate_weight_matrix(w_rot, self.s_r, self.s_c).to(dtype)

        def clear_effective_weight_cache(self) -> None:
            self._w_eff_cache = None

        def dequantize_rotated_weight(self, dtype: torch.dtype) -> torch.Tensor:
            cb = self.codebook.effective_codebook(dtype)
            gathered = F.embedding(self.idx_u11.to(torch.int32), cb)  # (R, C//4, 4)
            signed = gathered * self.sgn_b1.to(dtype).unsqueeze(-1)
            w_rot = signed.reshape(self.out_features, self.in_features)
            return w_rot * self.row_scales.to(dtype).unsqueeze(-1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dtype = x.dtype
            if (
                self._w_eff_cache is not None
                and not self.codebook.cb_fp.requires_grad
                and not self.row_scales.requires_grad
            ):
                bias_t = self.bias.to(dtype) if self.bias is not None else None
                y = F.linear(x, self._w_eff_cache.to(dtype), bias_t)
            else:
                x_rot = fwht64_torch(x * self.s_c.to(dtype))
                w_rot = self.dequantize_rotated_weight(dtype)
                y_rot = F.linear(x_rot, w_rot, None)
                y = fwht64_torch(y_rot) * self.s_r.to(dtype)
                if self.bias is not None:
                    y = y + self.bias.to(dtype)
            if self.lora_enabled and self.lora_A is not None and self.lora_B is not None:
                delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.lora_scale
                y = y + delta.to(dtype)
            return y

    def _iter_target_linears(
        model: nn.Module, target_modules: Sequence[str] = DEFAULT_TARGET_MODULES
    ) -> List[Tuple[str, nn.Linear]]:
        target_set = set(target_modules)
        matches: List[Tuple[str, nn.Linear]] = []
        for name, mod in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if (
                isinstance(mod, nn.Linear)
                and leaf in target_set
                and mod.in_features % HADAMARD_BLOCK == 0
                and mod.out_features % HADAMARD_BLOCK == 0
            ):
                matches.append((name, mod))
        return matches

    @torch.no_grad()
    def train_universal_codebook_gpu(
        model: nn.Module,
        target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
        seed: int = 42,
        n_samples: int = 400_000,
        n_iters: int = 18,
        device: Optional[torch.device] = None,
    ) -> UniversalP0Codebook:
        """Pool normalized rotated 4D vectors across all target layers and fit 8 KB INT8 k-means."""
        linears = _iter_target_linears(model, target_modules)
        if not linears:
            raise ValueError(f"No matching multiples-of-64 nn.Linear layers found for {target_modules}")
        compute_dev = device or next(model.parameters()).device
        t0 = time.perf_counter()
        print(
            f"[P0 Codebook] Fitting 2048x4 universal INT8 codebook across {len(linears)} layers "
            f"({n_samples:,} samples, {n_iters} iters)...",
            flush=True,
        )
        rng = np.random.default_rng(seed)
        per_layer = max(256, n_samples // len(linears))
        samples: List[torch.Tensor] = []

        for name, lin in linears:
            s_r = torch.from_numpy(deterministic_sign_vector_np(f"{name}.sr", lin.out_features, seed)).to(compute_dev)
            s_c = torch.from_numpy(deterministic_sign_vector_np(f"{name}.sc", lin.in_features, seed)).to(compute_dev)
            w_rot = _rotate_weight_matrix(lin.weight.to(compute_dev), s_r, s_c)
            sigma = torch.sqrt((w_rot * w_rot).mean(dim=1, keepdim=True) + 1e-8)
            w_norm = (w_rot / sigma).reshape(-1, GROUP_DIM)
            take = min(per_layer, w_norm.shape[0])
            idx_np = rng.choice(w_norm.shape[0], size=take, replace=False)
            idx_t = torch.from_numpy(idx_np).to(device=compute_dev, dtype=torch.long)
            samples.append(w_norm[idx_t])

        data = torch.cat(samples, dim=0).to(torch.float32)
        if data.shape[0] > n_samples:
            perm = torch.randperm(data.shape[0], device=compute_dev)[:n_samples]
            data = data[perm]

        if data.shape[0] < CODEBOOK_ENTRIES:
            reps = (CODEBOOK_ENTRIES + data.shape[0] - 1) // data.shape[0]
            data_pool = data.repeat(reps, 1)
            centroids = data_pool[:CODEBOOK_ENTRIES].clone()
        else:
            perm0 = torch.randperm(data.shape[0], device=compute_dev)[:CODEBOOK_ENTRIES]
            centroids = data[perm0].clone()
        # Keep centroids symmetric under sign flip by orienting first non-zero coord >= 0
        flip0 = torch.where(centroids[:, 0] < 0, -1.0, 1.0).unsqueeze(1)
        centroids = centroids * flip0

        for it in range(1, n_iters + 1):
            assign_idx, assign_sgn = antipodal_nearest_chunked(data, centroids, chunk_size=65536)
            signed_data = data * assign_sgn.to(torch.float32).unsqueeze(1)
            sums = torch.zeros_like(centroids)
            counts = torch.zeros(CODEBOOK_ENTRIES, dtype=torch.float32, device=compute_dev)
            sums.index_add_(0, assign_idx, signed_data)
            counts.index_add_(0, assign_idx, torch.ones_like(assign_idx, dtype=torch.float32))
            non_empty = counts > 0
            centroids[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(1)
            empty_count = int((~non_empty).sum().item())
            if empty_count > 0:
                re_idx = torch.randint(0, data.shape[0], (empty_count,), device=compute_dev)
                centroids[~non_empty] = data[re_idx]
            if it % 6 == 0 or it == n_iters:
                print(f"[P0 Codebook] k-means iter {it}/{n_iters} ({time.perf_counter() - t0:.1f}s)", flush=True)

        # Quantize initialized centroids to exact INT8 levels
        scale = centroids.abs().amax().clamp_min(1e-8) / 127.0
        centroids_q = torch.clamp(torch.round(centroids / scale), -127.0, 127.0) * scale
        return UniversalP0Codebook(centroids_q)

    @torch.no_grad()
    def quantize_linear_vgptq(
        W: torch.Tensor,
        codebook: UniversalP0Codebook,
        s_r: torch.Tensor,
        s_c: torch.Tensor,
        H: Optional[torch.Tensor] = None,
        block_size: int = 128,
        damp_ratio: float = 0.01,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Quantize linear weight matrix W (R x C) with Block-64 rotation + Vector-GPTQ or RTN."""
        dev = codebook.cb_fp.device
        w_rot = _rotate_weight_matrix(W.to(dev), s_r, s_c)  # (R, C) float32
        rows, cols = w_rot.shape
        n_vecs = cols // GROUP_DIM
        sigma0 = torch.sqrt((w_rot * w_rot).mean(dim=1) + 1e-8)  # (R,)
        w_norm = (w_rot / sigma0.unsqueeze(1)).clone()
        cb_f = codebook.effective_codebook(torch.float32)

        idx_out = torch.empty((rows, n_vecs), dtype=torch.int16, device=dev)
        sgn_out = torch.empty((rows, n_vecs), dtype=torch.int8, device=dev)
        q_norm = torch.empty_like(w_norm)

        used_vgptq = False
        h_rot: Optional[torch.Tensor] = None
        if H is not None:
            h_rot = _rotate_hessian(H.to(dev), s_c)
            diag = torch.diag(h_rot)
            dead = diag <= 0
            if dead.any():
                h_rot[dead, dead] = 1.0
                w_norm[:, dead] = 0.0
            mean_diag = torch.diag(h_rot).mean().clamp_min(1e-6)
            u_chol = None
            for mul in (1.0, 10.0, 100.0, 1000.0):
                try:
                    h_damped = h_rot.clone()
                    idx_d = torch.arange(cols, device=dev)
                    h_damped[idx_d, idx_d] += (damp_ratio * mul) * mean_diag
                    l_chol = torch.linalg.cholesky(h_damped)
                    h_inv = torch.cholesky_inverse(l_chol)
                    u_chol = torch.linalg.cholesky(h_inv, upper=True)
                    used_vgptq = True
                    break
                except RuntimeError:
                    continue

            if used_vgptq and u_chol is not None:
                cb_t = cb_f.transpose(0, 1).contiguous()
                cb_norm2 = (cb_f * cb_f).sum(dim=1).unsqueeze(0)
                u_blocks = torch.stack(
                    [
                        u_chol[g * GROUP_DIM : (g + 1) * GROUP_DIM, g * GROUP_DIM : (g + 1) * GROUP_DIM]
                        for g in range(n_vecs)
                    ],
                    dim=0,
                )
                eye4 = torch.eye(GROUP_DIM, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_vecs, -1, -1)
                u_inv_blocks = torch.linalg.solve_triangular(u_blocks, eye4, upper=True)

                blk = max(GROUP_DIM, (block_size // GROUP_DIM) * GROUP_DIM)
                for i1 in range(0, cols, blk):
                    i2 = min(cols, i1 + blk)
                    w_blk = w_norm[:, i1:i2].clone()
                    err_blk = torch.zeros_like(w_blk)
                    for g_col in range(i1, i2, GROUP_DIM):
                        gl0 = g_col - i1
                        gl1 = gl0 + GROUP_DIM
                        vec = w_blk[:, gl0:gl1]
                        dots = vec @ cb_t
                        idx_g = torch.argmin(cb_norm2 - 2.0 * dots.abs(), dim=1)
                        best_dots = dots.gather(1, idx_g.unsqueeze(1)).squeeze(1)
                        sgn_g = torch.where(best_dots >= 0, 1, -1).to(torch.int8)
                        q_g = cb_f[idx_g] * sgn_g.to(torch.float32).unsqueeze(1)
                        q_norm[:, g_col : g_col + GROUP_DIM] = q_g

                        g_idx = g_col // GROUP_DIM
                        idx_out[:, g_idx] = idx_g.to(torch.int16)
                        sgn_out[:, g_idx] = sgn_g

                        e_g = vec - q_g
                        inv_e = e_g @ u_inv_blocks[g_idx]
                        err_blk[:, gl0:gl1] = inv_e
                        if gl1 < (i2 - i1):
                            w_blk[:, gl1:] -= inv_e @ u_chol[g_col : g_col + GROUP_DIM, g_col + GROUP_DIM : i2]
                    if i2 < cols:
                        w_norm[:, i2:] -= err_blk @ u_chol[i1:i2, i2:]

        if not used_vgptq:
            idx_all, sgn_all = antipodal_nearest_chunked(w_norm.reshape(-1, GROUP_DIM), cb_f)
            idx_out = idx_all.reshape(rows, n_vecs).to(torch.int16)
            sgn_out = sgn_all.reshape(rows, n_vecs)
            q_norm = (cb_f[idx_out.long()] * sgn_out.to(torch.float32).unsqueeze(-1)).reshape(rows, cols)

        # Optimal closed-form FP16 row scale refit: sigma* = (w' H' q^T) / (q H' q^T)
        if h_rot is not None:
            wh = w_rot @ h_rot
            qh = q_norm @ h_rot
            num = (wh * q_norm).sum(dim=1)
            den = (qh * q_norm).sum(dim=1)
        else:
            num = (w_rot * q_norm).sum(dim=1)
            den = (q_norm * q_norm).sum(dim=1)
        raw_sigma = torch.where(den.abs() > 1e-8, num / den.clamp_min(1e-8), sigma0)
        # Keep scale within safe positive dynamic range around sigma0 and quantize to FP16
        sigma_star = torch.clamp(raw_sigma, min=0.1 * sigma0, max=10.0 * sigma0).to(torch.float16).to(torch.float32)

        w_hat = q_norm * sigma_star.unsqueeze(1)
        rel_err = float((torch.linalg.norm(w_rot - w_hat) / torch.linalg.norm(w_rot).clamp_min(1e-8)).item())
        return idx_out, sgn_out, sigma_star, rel_err

    def _replace_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
        parts = dotted_name.split(".")
        parent = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

    @torch.no_grad()
    def quantize_model_to_p0(
        model: nn.Module,
        calib_input_ids: Optional[Sequence[torch.Tensor]] = None,
        method: str = "vgptq",
        target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
        seed: int = 42,
        n_kmeans_samples: int = 400_000,
        n_kmeans_iters: int = 18,
        block_size: int = 128,
    ) -> Dict[str, Any]:
        """Quantize all target Linear layers into ``P0Linear`` sharing a single 8 KB codebook."""
        compute_dev = next(model.parameters()).device
        codebook = train_universal_codebook_gpu(
            model,
            target_modules=target_modules,
            seed=seed,
            n_samples=n_kmeans_samples,
            n_iters=n_kmeans_iters,
            device=compute_dev,
        ).to(compute_dev)
        model.p0_universal_codebook = codebook  # type: ignore[attr-defined]

        rel_errs: List[float] = []
        total_weights = 0
        total_rows = 0
        layers_quantized = 0

        decoder_layers = None
        if method == "vgptq" and calib_input_ids:
            inner = getattr(model, "model", None)
            if inner is not None and hasattr(inner, "layers"):
                decoder_layers = inner.layers

        if decoder_layers is not None:
            # Capture layer-0 inputs/args/kwargs version-safely across transformers 4.x / 5.x
            t_vgptq = time.perf_counter()
            print(
                f"[P0 V-GPTQ] Capturing {len(calib_input_ids)} calibration sequences across {len(decoder_layers)} layers...",
                flush=True,
            )
            captured_hidden: List[torch.Tensor] = []
            captured_args: List[Tuple[Any, ...]] = []
            captured_kwargs: List[Dict[str, Any]] = []
            orig_use_cache = getattr(model.config, "use_cache", True)
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

            orig_layer0 = decoder_layers[0]

            class _Catcher(nn.Module):
                def __init__(self, mod: nn.Module):
                    super().__init__()
                    self.mod = mod

                def forward(self, hidden_states, *args, **kwargs):
                    captured_hidden.append(hidden_states.detach())
                    captured_args.append(args)
                    captured_kwargs.append({k: v for k, v in kwargs.items()})
                    raise ValueError("p0_catcher_stop")

            decoder_layers[0] = _Catcher(orig_layer0)
            for ids in calib_input_ids:
                try:
                    model(ids.to(compute_dev))
                except ValueError as exc:
                    if "p0_catcher_stop" not in str(exc):
                        decoder_layers[0] = orig_layer0
                        raise
            decoder_layers[0] = orig_layer0

            target_set = set(target_modules)
            for layer_idx, layer in enumerate(decoder_layers):
                layer_linears: Dict[str, nn.Linear] = {}
                for sub_name, sub_mod in layer.named_modules():
                    leaf = sub_name.rsplit(".", 1)[-1]
                    if (
                        isinstance(sub_mod, nn.Linear)
                        and leaf in target_set
                        and sub_mod.in_features % HADAMARD_BLOCK == 0
                        and sub_mod.out_features % HADAMARD_BLOCK == 0
                    ):
                        layer_linears[sub_name] = sub_mod

                hessians: Dict[str, torch.Tensor] = {}
                counts: Dict[str, int] = {}
                hook_handles = []

                def _make_hook(sub_key: str):
                    def _hook(_mod, inp):
                        x = inp[0].detach()
                        if x.dim() == 3:
                            x = x.reshape(-1, x.shape[-1])
                        x_f = x.to(torch.float32)
                        gram = x_f.transpose(0, 1) @ x_f
                        if sub_key not in hessians:
                            hessians[sub_key] = gram
                            counts[sub_key] = x_f.shape[0]
                        else:
                            hessians[sub_key] += gram
                            counts[sub_key] += x_f.shape[0]

                    return _hook

                subspace_rep: Dict[str, nn.Linear] = {}
                subspace_for_linear: Dict[str, str] = {}
                for sub_name, lin in layer_linears.items():
                    leaf = sub_name.rsplit(".", 1)[-1]
                    if leaf in ("q_proj", "k_proj", "v_proj"):
                        sk = "qkv"
                    elif leaf in ("gate_proj", "up_proj"):
                        sk = "gate_up"
                    else:
                        sk = sub_name
                    subspace_for_linear[sub_name] = sk
                    if sk not in subspace_rep:
                        subspace_rep[sk] = lin

                for sk, rep_mod in subspace_rep.items():
                    hook_handles.append(rep_mod.register_forward_pre_hook(_make_hook(sk)))

                for h_in, f_args, kw in zip(captured_hidden, captured_args, captured_kwargs):
                    layer(h_in, *f_args, **kw)

                for hh in hook_handles:
                    hh.remove()

                for sk in list(hessians.keys()):
                    hessians[sk] = hessians[sk] / float(max(1, counts[sk]))

                for sub_name, lin in layer_linears.items():
                    full_name = f"model.layers.{layer_idx}.{sub_name}"
                    s_r = torch.from_numpy(deterministic_sign_vector_np(f"{full_name}.sr", lin.out_features, seed)).to(
                        compute_dev
                    )
                    s_c = torch.from_numpy(deterministic_sign_vector_np(f"{full_name}.sc", lin.in_features, seed)).to(
                        compute_dev
                    )
                    h_mat = hessians.get(subspace_for_linear[sub_name])
                    idx_u11, sgn_b1, row_scales, rel_err = quantize_linear_vgptq(
                        lin.weight, codebook, s_r, s_c, H=h_mat, block_size=block_size
                    )
                    p0_mod = P0Linear(
                        lin.in_features,
                        lin.out_features,
                        codebook=codebook,
                        idx_u11=idx_u11,
                        sgn_b1=sgn_b1,
                        row_scales=row_scales,
                        s_r=s_r,
                        s_c=s_c,
                        bias=lin.bias,
                    ).to(compute_dev)
                    _replace_submodule(layer, sub_name, p0_mod)
                    rel_errs.append(rel_err)
                    total_weights += lin.in_features * lin.out_features
                    total_rows += lin.out_features
                    layers_quantized += 1

                # Propagate true quantized hidden states to the next decoder layer
                if layer_idx + 1 < len(decoder_layers):
                    q_next_hidden: List[torch.Tensor] = []
                    for h_in, f_args, kw in zip(captured_hidden, captured_args, captured_kwargs):
                        q_out = layer(h_in, *f_args, **kw)
                        q_next_hidden.append(q_out[0].detach() if isinstance(q_out, tuple) else q_out.detach())
                    captured_hidden = q_next_hidden

                del hessians, counts
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                layer_rel = sum(rel_errs[-len(layer_linears) :]) / max(1, len(layer_linears))
                print(
                    f"[P0 V-GPTQ] Layer {layer_idx + 1}/{len(decoder_layers)} done "
                    f"| layer_rel_err={layer_rel:.4f} | elapsed={time.perf_counter() - t_vgptq:.1f}s",
                    flush=True,
                )

            if hasattr(model.config, "use_cache"):
                model.config.use_cache = orig_use_cache
        else:
            linears = _iter_target_linears(model, target_modules)
            for name, lin in linears:
                s_r = torch.from_numpy(deterministic_sign_vector_np(f"{name}.sr", lin.out_features, seed)).to(
                    compute_dev
                )
                s_c = torch.from_numpy(deterministic_sign_vector_np(f"{name}.sc", lin.in_features, seed)).to(
                    compute_dev
                )
                idx_u11, sgn_b1, row_scales, rel_err = quantize_linear_vgptq(
                    lin.weight, codebook, s_r, s_c, H=None, block_size=block_size
                )
                p0_mod = P0Linear(
                    lin.in_features,
                    lin.out_features,
                    codebook=codebook,
                    idx_u11=idx_u11,
                    sgn_b1=sgn_b1,
                    row_scales=row_scales,
                    s_r=s_r,
                    s_c=s_c,
                    bias=lin.bias,
                ).to(compute_dev)
                _replace_submodule(model, name, p0_mod)
                rel_errs.append(rel_err)
                total_weights += lin.in_features * lin.out_features
                total_rows += lin.out_features
                layers_quantized += 1

        fp16_bytes = total_weights * 2
        packed_idx_bytes = (total_weights // GROUP_DIM) * 12 // 8
        row_scale_bytes = total_rows * 2
        codebook_bytes = CODEBOOK_ENTRIES * GROUP_DIM  # 8192 B INT8
        p0_bytes = packed_idx_bytes + row_scale_bytes + codebook_bytes
        stats = {
            "method": method if decoder_layers is not None else "rtn",
            "layers_quantized": layers_quantized,
            "total_quantized_weights": total_weights,
            "fp16_block_mb": round(fp16_bytes / 1e6, 2),
            "p0_dram_mb": round(p0_bytes / 1e6, 2),
            "block_cr": round(fp16_bytes / max(1, p0_bytes), 3),
            "codebook_bytes": codebook_bytes,
            "mean_rel_err": round(float(sum(rel_errs) / max(1, len(rel_errs))), 5),
        }
        return stats

    def _iter_p0_modules(model: nn.Module) -> Iterable[P0Linear]:
        for mod in model.modules():
            if isinstance(mod, P0Linear):
                yield mod

    @torch.no_grad()
    def cache_p0_weights(model: nn.Module, dtype: torch.dtype) -> None:
        """Materialize exact frozen W_eff on every P0Linear for native cuBLAS speed."""
        for mod in _iter_p0_modules(model):
            mod.cache_effective_weight(dtype)

    def clear_p0_weight_cache(model: nn.Module) -> None:
        """Drop cached effective weights (required before Option A codebook/scale SFT)."""
        for mod in _iter_p0_modules(model):
            mod.clear_effective_weight_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def configure_p0_trainable(
        model: nn.Module,
        mode: str,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        use_rslora: bool = True,
    ) -> Dict[str, int]:
        """Configure trainable parameters for ``frozen``, ``codebook_scale``, ``p0_lora``, or ``joint_cb_lora``."""
        valid = {"frozen", "codebook_scale", "p0_lora", "joint_cb_lora"}
        if mode not in valid:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(valid)}")

        for p in model.parameters():
            p.requires_grad_(False)

        cb: Optional[UniversalP0Codebook] = getattr(model, "p0_universal_codebook", None)
        if cb is not None and mode in ("codebook_scale", "joint_cb_lora"):
            cb.cb_fp.requires_grad_(True)

        for mod in _iter_p0_modules(model):
            if mode in ("codebook_scale", "joint_cb_lora"):
                mod.codebook.cb_fp.requires_grad_(True)
                mod.row_scales.requires_grad_(True)
            if mode in ("p0_lora", "joint_cb_lora"):
                mod.enable_lora(r=lora_r, alpha=lora_alpha, use_rslora=use_rslora)
                assert mod.lora_A is not None and mod.lora_B is not None
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
            else:
                mod.disable_lora()

        seen_ids = set()
        trainable_params = 0
        total_params = 0
        for p in model.parameters():
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            total_params += p.numel()
            if p.requires_grad:
                trainable_params += p.numel()
        return {"trainable_params": trainable_params, "total_params": total_params}

    def snapshot_cb_and_scales(model: nn.Module) -> Dict[str, torch.Tensor]:
        """Capture codebook + per-row scale tensors to reset cleanly between Option A and Option B."""
        snap: Dict[str, torch.Tensor] = {}
        cb: Optional[UniversalP0Codebook] = getattr(model, "p0_universal_codebook", None)
        if cb is not None:
            snap["__codebook__"] = cb.cb_fp.detach().cpu().clone()
        for name, mod in model.named_modules():
            if isinstance(mod, P0Linear):
                snap[name] = mod.row_scales.detach().cpu().clone()
                if "__codebook__" not in snap:
                    snap["__codebook__"] = mod.codebook.cb_fp.detach().cpu().clone()
        return snap

    def restore_cb_and_scales(model: nn.Module, snap: Dict[str, torch.Tensor]) -> None:
        """Restore codebook + per-row scale snapshot."""
        cb: Optional[UniversalP0Codebook] = getattr(model, "p0_universal_codebook", None)
        if cb is not None and "__codebook__" in snap:
            with torch.no_grad():
                cb.cb_fp.copy_(snap["__codebook__"].to(cb.cb_fp.device, dtype=cb.cb_fp.dtype))
        for name, mod in model.named_modules():
            if isinstance(mod, P0Linear) and name in snap:
                with torch.no_grad():
                    mod.row_scales.copy_(snap[name].to(mod.row_scales.device, dtype=mod.row_scales.dtype))
                    if cb is None and "__codebook__" in snap:
                        mod.codebook.cb_fp.copy_(snap["__codebook__"].to(mod.codebook.cb_fp.device))

    def save_p0_cb_state(model: nn.Module, path: Path) -> None:
        """Save tuned universal INT8 codebook (8 KB) + FP16 row scales only."""
        cb: Optional[UniversalP0Codebook] = getattr(model, "p0_universal_codebook", None)
        cb_int8 = np.zeros((CODEBOOK_ENTRIES, GROUP_DIM), dtype=np.int8)
        cb_scale = 1.0
        if cb is not None:
            cb_int8, cb_scale = cb.export_int8()
        scales = {
            name: mod.row_scales.detach().to(torch.float16).cpu()
            for name, mod in model.named_modules()
            if isinstance(mod, P0Linear)
        }
        torch.save({"cb_int8": torch.from_numpy(cb_int8), "cb_scale": cb_scale, "row_scales": scales}, path)

    def save_p0_lora_state(model: nn.Module, path: Path) -> None:
        """Save trained rsLoRA weights from all P0Linear modules."""
        adapters: Dict[str, Dict[str, Any]] = {}
        for name, mod in model.named_modules():
            if isinstance(mod, P0Linear) and mod.lora_A is not None and mod.lora_B is not None:
                adapters[name] = {
                    "lora_A": mod.lora_A.detach().to(torch.float16).cpu(),
                    "lora_B": mod.lora_B.detach().to(torch.float16).cpu(),
                    "lora_r": mod.lora_r,
                    "lora_alpha": mod.lora_alpha,
                    "lora_scale": mod.lora_scale,
                }
        torch.save(adapters, path)


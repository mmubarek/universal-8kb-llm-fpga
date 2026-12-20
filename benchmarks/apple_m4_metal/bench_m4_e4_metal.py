#!/usr/bin/env python3
"""Mac Mini M4 (16 GB) Empirical Benchmark for Universal 8 KB INT8 Vector-GPTQ (P0).

Validates Section 5.2 of Paper 1 directly on Apple Silicon (M4 Metal GPU via PyTorch MPS
custom shaders):
  1. Exp 1: Bit-exact 0-LSB parity against FPGA golden vectors (Qwen2.5-3B 64x64 & 64x2048).
  2. Exp 2: Cache-flushed B=1 decode microbenchmark (>=128 MB buffer pool per shape) across
            Qwen2.5-3B and Qwen2.5-32B layer projections: FP16 vs INT4 (g=64) vs P0 (8 KB TG & L1),
            plus Block-64 Walsh-Hadamard (FWHT64) rotation overhead.
  3. Exp 3: Full 36-layer Qwen2.5-3B end-to-end B=1 decode with all 994.2 MiB P0 blocks
            resident in 16 GB unified memory vs FP16 baseline.
  4. Exp 4: Qwen2.5-32B 16 GB unified-memory footprint & decode throughput from measured M4 data.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// 1. Bit-exact FPGA P0 Emulator (INT8 codebook + INT8 act + packed 12b -> INT32)
//    Threadgroup: 32 threads (1 SIMD group) per output row.
//    Pins the entire 8 KB universal codebook (2048 x char4) in threadgroup SRAM.
// -----------------------------------------------------------------------------
kernel void e4_gemv_int32_exact(
    const device char4*  cb        [[buffer(0)]],
    const device char4*  act       [[buffer(1)]],
    const device uint*   idx_u32   [[buffer(2)]],
    const device short*  scales    [[buffer(3)]],
    device       int*    out_i32   [[buffer(4)]],
    constant     uint&   cols_vec  [[buffer(5)]],
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgp3                     [[threadgroup_position_in_grid]])
{
    threadgroup char4 cb_tg[2048];
    uint lid = tid3.x;
    for (uint i = lid; i < 2048u; i += 32u) {
        cb_tg[i] = cb[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgp3.x;
    uint chunks_per_row = cols_vec >> 3; // cols / 32 (8 vectors per 96b chunk)
    uint row_base = row * chunks_per_row * 3u;

    long acc = 0;
    for (uint c = lid; c < chunks_per_row; c += 32u) {
        uint off = row_base + c * 3u;
        uint w0 = idx_u32[off + 0u];
        uint w1 = idx_u32[off + 1u];
        uint w2 = idx_u32[off + 2u];

        uint v_base = c << 3;
        uint idxs[8] = {
            w0 & 0x7FFu,
            (w0 >> 12) & 0x7FFu,
            ((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0x7FFu,
            (w1 >> 4) & 0x7FFu,
            (w1 >> 16) & 0x7FFu,
            ((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0x7FFu,
            (w2 >> 8) & 0x7FFu,
            (w2 >> 20) & 0x7FFu
        };
        bool sgns[8] = {
            (w0 & 0x800u) != 0u,
            (w0 & 0x800000u) != 0u,
            (w1 & 0x8u) != 0u,
            (w1 & 0x8000u) != 0u,
            (w1 & 0x8000000u) != 0u,
            (w2 & 0x80u) != 0u,
            (w2 & 0x80000u) != 0u,
            (w2 & 0x80000000u) != 0u
        };

        for (uint k = 0; k < 8u; k++) {
            int4 w = int4(cb_tg[idxs[k]]);
            int4 a = int4(act[v_base + k]);
            int dot4 = w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
            acc += sgns[k] ? -long(dot4) : long(dot4);
        }
    }

    int sum_i32 = simd_sum(int(acc));
    if (lid == 0u) {
        long full = long(sum_i32) * long(scales[row]) + 16384L;
        out_i32[row] = int(full >> 15);
    }
}

// -----------------------------------------------------------------------------
// 2. High-Throughput LLM Decode: P0 with 8 KB Codebook Pinned in Threadgroup SRAM
//    Threadgroup: 256 threads = 8 SIMD-groups -> 8 output rows per threadgroup,
//    amortizing the 8 KB codebook load to 1 KB/row.
// -----------------------------------------------------------------------------
kernel void e4_gemv_fp16_tg(
    const device char4*  cb        [[buffer(0)]],
    const device half4*  act       [[buffer(1)]],
    const device uint*   idx_u32   [[buffer(2)]],
    const device half*   scales    [[buffer(3)]],
    device       half*   out_f16   [[buffer(4)]],
    constant     uint&   rows      [[buffer(5)]],
    constant     uint&   cols_vec  [[buffer(6)]],
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgp3                     [[threadgroup_position_in_grid]])
{
    threadgroup char4 cb_tg[2048];
    uint tid = tid3.x;
    // 256 threads each copy 8 x char4 (32 bytes) -> 8,192 B total
    for (uint i = tid; i < 2048u; i += 256u) {
        cb_tg[i] = cb[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_idx  = tid >> 5;   // 0..7
    uint lane    = tid & 31u;  // 0..31
    uint row     = tgp3.x * 8u + sg_idx;
    if (row >= rows) return;

    uint chunks_per_row = cols_vec >> 3;
    uint row_base = row * chunks_per_row * 3u;

    float acc = 0.0f;
    for (uint c = lane; c < chunks_per_row; c += 32u) {
        uint off = row_base + c * 3u;
        uint w0 = idx_u32[off + 0u];
        uint w1 = idx_u32[off + 1u];
        uint w2 = idx_u32[off + 2u];

        uint v_base = c << 3;
        float4 a0 = float4(act[v_base + 0u]);
        float4 a1 = float4(act[v_base + 1u]);
        float4 a2 = float4(act[v_base + 2u]);
        float4 a3 = float4(act[v_base + 3u]);
        float4 a4 = float4(act[v_base + 4u]);
        float4 a5 = float4(act[v_base + 5u]);
        float4 a6 = float4(act[v_base + 6u]);
        float4 a7 = float4(act[v_base + 7u]);

        float d0 = dot(float4(cb_tg[w0 & 0x7FFu]), a0);
        acc += (w0 & 0x800u) ? -d0 : d0;

        float d1 = dot(float4(cb_tg[(w0 >> 12) & 0x7FFu]), a1);
        acc += (w0 & 0x800000u) ? -d1 : d1;

        float d2 = dot(float4(cb_tg[((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0x7FFu]), a2);
        acc += (w1 & 0x8u) ? -d2 : d2;

        float d3 = dot(float4(cb_tg[(w1 >> 4) & 0x7FFu]), a3);
        acc += (w1 & 0x8000u) ? -d3 : d3;

        float d4 = dot(float4(cb_tg[(w1 >> 16) & 0x7FFu]), a4);
        acc += (w1 & 0x8000000u) ? -d4 : d4;

        float d5 = dot(float4(cb_tg[((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0x7FFu]), a5);
        acc += (w2 & 0x80u) ? -d5 : d5;

        float d6 = dot(float4(cb_tg[(w2 >> 8) & 0x7FFu]), a6);
        acc += (w2 & 0x80000u) ? -d6 : d6;

        float d7 = dot(float4(cb_tg[(w2 >> 20) & 0x7FFu]), a7);
        acc += (w2 & 0x80000000u) ? -d7 : d7;
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        out_f16[row] = half(total * float(scales[row]));
    }
}

// -----------------------------------------------------------------------------
// 3. Ablation: P0 reading 8 KB Codebook via Hardware L1 Cache (no threadgroup copy)
// -----------------------------------------------------------------------------
kernel void e4_gemv_fp16_l1(
    const device char4*  cb        [[buffer(0)]],
    const device half4*  act       [[buffer(1)]],
    const device uint*   idx_u32   [[buffer(2)]],
    const device half*   scales    [[buffer(3)]],
    device       half*   out_f16   [[buffer(4)]],
    constant     uint&   rows      [[buffer(5)]],
    constant     uint&   cols_vec  [[buffer(6)]],
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgp3                     [[threadgroup_position_in_grid]])
{
    uint tid    = tid3.x;
    uint sg_idx = tid >> 5;
    uint lane   = tid & 31u;
    uint row    = tgp3.x * 8u + sg_idx;
    if (row >= rows) return;

    uint chunks_per_row = cols_vec >> 3;
    uint row_base = row * chunks_per_row * 3u;

    float acc = 0.0f;
    for (uint c = lane; c < chunks_per_row; c += 32u) {
        uint off = row_base + c * 3u;
        uint w0 = idx_u32[off + 0u];
        uint w1 = idx_u32[off + 1u];
        uint w2 = idx_u32[off + 2u];

        uint v_base = c << 3;
        float4 a0 = float4(act[v_base + 0u]);
        float4 a1 = float4(act[v_base + 1u]);
        float4 a2 = float4(act[v_base + 2u]);
        float4 a3 = float4(act[v_base + 3u]);
        float4 a4 = float4(act[v_base + 4u]);
        float4 a5 = float4(act[v_base + 5u]);
        float4 a6 = float4(act[v_base + 6u]);
        float4 a7 = float4(act[v_base + 7u]);

        float d0 = dot(float4(cb[w0 & 0x7FFu]), a0);
        acc += (w0 & 0x800u) ? -d0 : d0;

        float d1 = dot(float4(cb[(w0 >> 12) & 0x7FFu]), a1);
        acc += (w0 & 0x800000u) ? -d1 : d1;

        float d2 = dot(float4(cb[((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0x7FFu]), a2);
        acc += (w1 & 0x8u) ? -d2 : d2;

        float d3 = dot(float4(cb[(w1 >> 4) & 0x7FFu]), a3);
        acc += (w1 & 0x8000u) ? -d3 : d3;

        float d4 = dot(float4(cb[(w1 >> 16) & 0x7FFu]), a4);
        acc += (w1 & 0x8000000u) ? -d4 : d4;

        float d5 = dot(float4(cb[((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0x7FFu]), a5);
        acc += (w2 & 0x80u) ? -d5 : d5;

        float d6 = dot(float4(cb[(w2 >> 8) & 0x7FFu]), a6);
        acc += (w2 & 0x80000u) ? -d6 : d6;

        float d7 = dot(float4(cb[(w2 >> 20) & 0x7FFu]), a7);
        acc += (w2 & 0x80000000u) ? -d7 : d7;
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        out_f16[row] = half(total * float(scales[row]));
    }
}

// -----------------------------------------------------------------------------
// 4. Control Baseline: Groupwise INT4 (g=64, 4.25 bits/weight) Custom Metal GEMV
// -----------------------------------------------------------------------------
kernel void int4_gemv_fp16(
    const device uint*   w_u32     [[buffer(0)]],
    const device half*   g_scales  [[buffer(1)]],
    const device half4*  act       [[buffer(2)]],
    device       half*   out_f16   [[buffer(3)]],
    constant     uint&   rows      [[buffer(4)]],
    constant     uint&   cols_u32  [[buffer(5)]], // cols / 8
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgp3                     [[threadgroup_position_in_grid]])
{
    uint tid    = tid3.x;
    uint sg_idx = tid >> 5;
    uint lane   = tid & 31u;
    uint row    = tgp3.x * 8u + sg_idx;
    if (row >= rows) return;

    uint g_per_row = cols_u32 >> 3; // cols / 64 (8 uint32 per group of 64 weights)
    uint w_base = row * cols_u32;
    uint s_base = row * g_per_row;

    float acc = 0.0f;
    for (uint g = lane; g < g_per_row; g += 32u) {
        float sc = float(g_scales[s_base + g]);
        float gacc = 0.0f;
        uint woff = w_base + (g << 3);
        uint abase = g << 4; // 16 half4 per group of 64
        for (uint j = 0; j < 8u; j++) {
            uint pk = w_u32[woff + j];
            float4 lo = float4(
                float(int((pk >>  0) & 0xFu) - 8),
                float(int((pk >>  4) & 0xFu) - 8),
                float(int((pk >>  8) & 0xFu) - 8),
                float(int((pk >> 12) & 0xFu) - 8)
            );
            float4 hi = float4(
                float(int((pk >> 16) & 0xFu) - 8),
                float(int((pk >> 20) & 0xFu) - 8),
                float(int((pk >> 24) & 0xFu) - 8),
                float(int((pk >> 28) & 0xFu) - 8)
            );
            gacc += dot(lo, float4(act[abase + j * 2u + 0u]));
            gacc += dot(hi, float4(act[abase + j * 2u + 1u]));
        }
        acc += gacc * sc;
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        out_f16[row] = half(total);
    }
}

// -----------------------------------------------------------------------------
// 5. Block-64 Walsh-Hadamard Transform (FWHT64) in Metal Threadgroup SRAM
//    Grid: (C/64 * 64, 1, 1), Group: (64, 1, 1)
// -----------------------------------------------------------------------------
kernel void fwht64_fp16(
    const device half*   x_in      [[buffer(0)]],
    const device char*   sgn       [[buffer(1)]],
    device       half*   y_out     [[buffer(2)]],
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgp3                     [[threadgroup_position_in_grid]])
{
    threadgroup float s[64];
    uint lid = tid3.x;
    uint gid = tgp3.x * 64u + lid;
    s[lid] = float(x_in[gid]) * float(sgn[gid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 1u; stride < 64u; stride <<= 1) {
        float a = s[lid];
        float b = s[lid ^ stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s[lid] = ((lid & stride) == 0u) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    y_out[gid] = half(s[lid] * 0.125f);
}
"""


def sysctl_str(key: str) -> str:
    return subprocess.check_output(["sysctl", "-n", key], text=True).strip()


def run_exp1_bitexact(lib: Any, vectors_root: Path) -> List[Dict[str, Any]]:
    results = []
    for sub in ("tile_64x64", "tile_64x2048"):
        vdir = vectors_root / sub
        cb = np.load(vdir / "cb_int8.npy").astype(np.int8)
        act = np.load(vdir / "x_int8.npy").astype(np.int8)
        scales = np.load(vdir / "scales_q15.npy").astype(np.int16)
        y_ref = np.load(vdir / "y_ref_int32.npy").astype(np.int32)
        idx_raw = (vdir / "idx_u12.bin").read_bytes()

        rows = int(y_ref.shape[0])
        cols = int(act.shape[0])
        assert len(idx_raw) == (rows * (cols // 4) * 12) // 8

        cb_t = torch.from_numpy(cb.reshape(-1)).to("mps")
        act_t = torch.from_numpy(act.reshape(-1)).to("mps")
        idx_t = torch.from_numpy(np.frombuffer(idx_raw, dtype=np.int32).copy()).to("mps")
        scl_t = torch.from_numpy(scales).to("mps")
        out_t = torch.empty(rows, dtype=torch.int32, device="mps")

        lib.e4_gemv_int32_exact(
            cb_t, act_t, idx_t, scl_t, out_t, cols // 4,
            threads=(rows * 32, 1, 1),
            group_size=(32, 1, 1),
        )
        torch.mps.synchronize()
        got = out_t.cpu().numpy()
        max_lsb = int(np.max(np.abs(got.astype(np.int64) - y_ref.astype(np.int64))))
        assert max_lsb == 0, f"Bit-exact mismatch on {sub}: max_lsb={max_lsb}"
        results.append({
            "tile": sub,
            "rows": rows,
            "cols": cols,
            "max_lsb_diff": max_lsb,
            "status": "BIT-EXACT PASS",
        })
    return results


def _grid_rows(rows: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    tgs = (rows + 7) // 8
    return (tgs * 256, 1, 1), (256, 1, 1)


def run_exp2_microbench(lib: Any) -> Dict[str, Any]:
    shapes = [
        ("3B_q_proj",    2048,  2048),
        ("3B_gate_proj", 11008, 2048),
        ("3B_down_proj", 2048,  11008),
        ("32B_q_proj",   5120,  5120),
        ("32B_gate_proj",27648, 5120),
        ("32B_down_proj",5120,  27648),
    ]
    cb_mps = torch.randint(-127, 128, (2048 * 4,), dtype=torch.int8, device="mps")
    rng = np.random.default_rng(7)

    proj_results = []
    for name, rows, cols in shapes:
        # Target ~160 MB buffer pool for P0 so L2 (16 MB) is cleanly defeated on every run
        p0_bytes_one = (rows * (cols // 4) * 12) // 8 + rows * 2
        n_buf_p0 = max(2, min(48, (160 * 1024 * 1024) // p0_bytes_one))

        idx_words = (rows * (cols // 4) * 3) // 8
        p0_idx_pool = [
            torch.randint(-0x7FFFFFFF, 0x7FFFFFFF, (idx_words,), dtype=torch.int32, device="mps")
            for _ in range(n_buf_p0)
        ]
        p0_scl_pool = [torch.ones(rows, dtype=torch.float16, device="mps") for _ in range(n_buf_p0)]
        x_f16 = torch.randn(cols, dtype=torch.float16, device="mps")
        y_f16 = torch.empty(rows, dtype=torch.float16, device="mps")
        threads, gsize = _grid_rows(rows)

        # Warmup + time P0 (threadgroup SRAM)
        for i in range(6):
            lib.e4_gemv_fp16_tg(cb_mps, x_f16, p0_idx_pool[i % n_buf_p0], p0_scl_pool[i % n_buf_p0], y_f16, rows, cols // 4, threads=threads, group_size=gsize)
        torch.mps.synchronize()
        iters = max(40, n_buf_p0 * 3)
        t0 = time.perf_counter()
        for i in range(iters):
            lib.e4_gemv_fp16_tg(cb_mps, x_f16, p0_idx_pool[i % n_buf_p0], p0_scl_pool[i % n_buf_p0], y_f16, rows, cols // 4, threads=threads, group_size=gsize)
        torch.mps.synchronize()
        p0_tg_us = (time.perf_counter() - t0) * 1e6 / iters

        # Warmup + time P0 (L1 cache only)
        for i in range(6):
            lib.e4_gemv_fp16_l1(cb_mps, x_f16, p0_idx_pool[i % n_buf_p0], p0_scl_pool[i % n_buf_p0], y_f16, rows, cols // 4, threads=threads, group_size=gsize)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for i in range(iters):
            lib.e4_gemv_fp16_l1(cb_mps, x_f16, p0_idx_pool[i % n_buf_p0], p0_scl_pool[i % n_buf_p0], y_f16, rows, cols // 4, threads=threads, group_size=gsize)
        torch.mps.synchronize()
        p0_l1_us = (time.perf_counter() - t0) * 1e6 / iters

        del p0_idx_pool, p0_scl_pool
        torch.mps.empty_cache()

        # INT4 (g=64, 4.25 b/W) custom baseline (~160 MB pool)
        int4_bytes_one = (rows * cols) // 2 + rows * (cols // 64) * 2
        n_buf_i4 = max(2, min(36, (160 * 1024 * 1024) // int4_bytes_one))
        i4_w_pool = [
            torch.randint(-0x7FFFFFFF, 0x7FFFFFFF, (rows * (cols // 8),), dtype=torch.int32, device="mps")
            for _ in range(n_buf_i4)
        ]
        i4_s_pool = [torch.ones(rows * (cols // 64), dtype=torch.float16, device="mps") for _ in range(n_buf_i4)]
        for i in range(6):
            lib.int4_gemv_fp16(i4_w_pool[i % n_buf_i4], i4_s_pool[i % n_buf_i4], x_f16, y_f16, rows, cols // 8, threads=threads, group_size=gsize)
        torch.mps.synchronize()
        iters_i4 = max(40, n_buf_i4 * 3)
        t0 = time.perf_counter()
        for i in range(iters_i4):
            lib.int4_gemv_fp16(i4_w_pool[i % n_buf_i4], i4_s_pool[i % n_buf_i4], x_f16, y_f16, rows, cols // 8, threads=threads, group_size=gsize)
        torch.mps.synchronize()
        int4_us = (time.perf_counter() - t0) * 1e6 / iters_i4
        del i4_w_pool, i4_s_pool
        torch.mps.empty_cache()

        # FP16 native MPS torch.mv baseline (>= 256 MB pool capped at <= 1.2 GB to stay safe on 16 GB host)
        fp16_bytes_one = rows * cols * 2
        n_buf_f16 = max(2, min(16, (512 * 1024 * 1024) // fp16_bytes_one))
        f16_pool = [torch.randn((rows, cols), dtype=torch.float16, device="mps") for _ in range(n_buf_f16)]
        for i in range(6):
            torch.mv(f16_pool[i % n_buf_f16], x_f16, out=y_f16)
        torch.mps.synchronize()
        iters_f16 = max(30, n_buf_f16 * 3)
        t0 = time.perf_counter()
        for i in range(iters_f16):
            torch.mv(f16_pool[i % n_buf_f16], x_f16, out=y_f16)
        torch.mps.synchronize()
        fp16_us = (time.perf_counter() - t0) * 1e6 / iters_f16
        del f16_pool, x_f16, y_f16
        torch.mps.empty_cache()
        gc.collect()

        proj_results.append({
            "name": name,
            "rows": rows,
            "cols": cols,
            "p0_bytes": p0_bytes_one,
            "int4_bytes": int4_bytes_one,
            "fp16_bytes": fp16_bytes_one,
            "p0_tg_us": round(p0_tg_us, 2),
            "p0_l1_us": round(p0_l1_us, 2),
            "int4_us": round(int4_us, 2),
            "fp16_us": round(fp16_us, 2),
            "p0_tg_gbps": round((p0_bytes_one / 1e9) / (p0_tg_us * 1e-6), 2),
            "p0_l1_gbps": round((p0_bytes_one / 1e9) / (p0_l1_us * 1e-6), 2),
            "int4_gbps": round((int4_bytes_one / 1e9) / (int4_us * 1e-6), 2),
            "fp16_gbps": round((fp16_bytes_one / 1e9) / (fp16_us * 1e-6), 2),
            "speedup_p0_vs_fp16": round(fp16_us / min(p0_tg_us, p0_l1_us), 2),
            "speedup_p0_vs_int4": round(int4_us / min(p0_tg_us, p0_l1_us), 2),
        })

    # FWHT64 rotation kernel overhead across all vector lengths
    fwht_results = []
    for c in (2048, 11008, 5120, 27648):
        x = torch.randn(c, dtype=torch.float16, device="mps")
        s = torch.from_numpy(rng.choice(np.array([-1, 1], dtype=np.int8), size=c)).to("mps")
        y = torch.empty(c, dtype=torch.float16, device="mps")
        for _ in range(20):
            lib.fwht64_fp16(x, s, y, threads=(c, 1, 1), group_size=(64, 1, 1))
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            lib.fwht64_fp16(x, s, y, threads=(c, 1, 1), group_size=(64, 1, 1))
        torch.mps.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / 200.0
        fwht_results.append({"dim": c, "fwht64_us": round(us, 2)})
        del x, s, y
    torch.mps.empty_cache()

    return {"projections": proj_results, "fwht64": fwht_results}


def run_exp3_full_3b_e2e(lib: Any) -> Dict[str, Any]:
    # Qwen2.5-3B architecture: 36 layers, hidden=2048, kv_dim=256 (GQA 16:2), intermediate=11008
    n_layers = 36
    proj_defs = [
        ("q_proj",    2048,  2048),
        ("k_proj",    256,   2048),
        ("v_proj",    256,   2048),
        ("o_proj",    2048,  2048),
        ("gate_proj", 11008, 2048),
        ("up_proj",   11008, 2048),
        ("down_proj", 2048,  11008),
    ]
    cb_mps = torch.randint(-127, 128, (2048 * 4,), dtype=torch.int8, device="mps")
    torch.mps.synchronize()
    mem_before = torch.mps.current_allocated_memory()

    # Allocate ALL 36 layers of P0 simultaneously (~994.2 MiB!)
    layers_p0 = []
    total_p0_bytes = 8192
    for _ in range(n_layers):
        l_dict = []
        for _pname, r, c in proj_defs:
            idx_w = (r * (c // 4) * 3) // 8
            idx_t = torch.randint(-0x7FFFFFFF, 0x7FFFFFFF, (idx_w,), dtype=torch.int32, device="mps")
            scl_t = torch.ones(r, dtype=torch.float16, device="mps")
            total_p0_bytes += idx_w * 4 + r * 2
            l_dict.append((r, c, idx_t, scl_t))
        layers_p0.append(l_dict)

    x_2048 = torch.randn(2048, dtype=torch.float16, device="mps")
    x_rot = torch.empty(2048, dtype=torch.float16, device="mps")
    sgn_2048 = torch.ones(2048, dtype=torch.int8, device="mps")
    h_11008 = torch.empty(11008, dtype=torch.float16, device="mps")
    h_rot = torch.empty(11008, dtype=torch.float16, device="mps")
    sgn_11008 = torch.ones(11008, dtype=torch.int8, device="mps")
    y_2048 = torch.empty(2048, dtype=torch.float16, device="mps")
    y_256 = torch.empty(256, dtype=torch.float16, device="mps")

    torch.mps.synchronize()
    mem_after_p0 = torch.mps.current_allocated_memory()
    p0_resident_mib = (mem_after_p0 - mem_before) / (1024.0 * 1024.0)

    def _run_token(use_tg: bool) -> None:
        kern = lib.e4_gemv_fp16_tg if use_tg else lib.e4_gemv_fp16_l1
        for l_projs in layers_p0:
            # 1. Input Hadamard rotation for QKV (hidden=2048)
            lib.fwht64_fp16(x_2048, sgn_2048, x_rot, threads=(2048, 1, 1), group_size=(64, 1, 1))
            # q, k, v, o
            for idx_p in range(4):
                r, c, idx_t, scl_t = l_projs[idx_p]
                out = y_256 if r == 256 else y_2048
                in_v = x_rot if idx_p < 3 else y_2048
                th, gs = _grid_rows(r)
                kern(cb_mps, in_v, idx_t, scl_t, out, r, c // 4, threads=th, group_size=gs)
                if idx_p == 3:
                    lib.fwht64_fp16(out, sgn_2048, y_2048, threads=(2048, 1, 1), group_size=(64, 1, 1))
            # 2. MLP: input FWHT -> gate, up -> intermediate FWHT -> down -> output FWHT
            lib.fwht64_fp16(x_2048, sgn_2048, x_rot, threads=(2048, 1, 1), group_size=(64, 1, 1))
            for idx_p in (4, 5):
                r, c, idx_t, scl_t = l_projs[idx_p]
                th, gs = _grid_rows(r)
                kern(cb_mps, x_rot, idx_t, scl_t, h_11008, r, c // 4, threads=th, group_size=gs)
            lib.fwht64_fp16(h_11008, sgn_11008, h_rot, threads=(11008, 1, 1), group_size=(64, 1, 1))
            r, c, idx_t, scl_t = l_projs[6]
            th, gs = _grid_rows(r)
            kern(cb_mps, h_rot, idx_t, scl_t, y_2048, r, c // 4, threads=th, group_size=gs)
            lib.fwht64_fp16(y_2048, sgn_2048, x_rot, threads=(2048, 1, 1), group_size=(64, 1, 1))

    # Warmup & time both TG and L1 kernels across 15 full 36-layer tokens
    out_modes = {}
    for label, use_tg in (("p0_tg", True), ("p0_l1", False)):
        for _ in range(3):
            _run_token(use_tg)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        n_tok = 15
        for _ in range(n_tok):
            _run_token(use_tg)
        torch.mps.synchronize()
        dt = time.perf_counter() - t0
        ms_per_tok = (dt * 1e3) / n_tok
        tok_per_s = 1000.0 / ms_per_tok
        eff_gbps = (total_p0_bytes / 1e9) / (dt / n_tok)
        out_modes[label] = {
            "ms_per_tok": round(ms_per_tok, 2),
            "tok_per_s": round(tok_per_s, 2),
            "eff_gbps": round(eff_gbps, 2),
        }

    del layers_p0, cb_mps, x_2048, x_rot, sgn_2048, h_11008, h_rot, sgn_11008, y_2048, y_256
    torch.mps.empty_cache()
    gc.collect()

    # FP16 reference on 12 unique layers (~1.85 GB in RAM, safe alongside llama-server) looped 3x = 36 layers
    n_unique_f16 = 12
    layers_f16 = []
    f16_bytes_per_layer = sum(r * c * 2 for _, r, c in proj_defs)
    for _ in range(n_unique_f16):
        layers_f16.append([(r, torch.randn((r, c), dtype=torch.float16, device="mps")) for _, r, c in proj_defs])
    x_2048 = torch.randn(2048, dtype=torch.float16, device="mps")
    h_11008 = torch.empty(11008, dtype=torch.float16, device="mps")
    y_2048 = torch.empty(2048, dtype=torch.float16, device="mps")
    y_256 = torch.empty(256, dtype=torch.float16, device="mps")

    def _run_f16_token() -> None:
        for _rep in range(3):
            for l_projs in layers_f16:
                for idx_p, (r, w) in enumerate(l_projs):
                    if idx_p in (1, 2):
                        torch.mv(w, x_2048, out=y_256)
                    elif idx_p in (4, 5):
                        torch.mv(w, x_2048, out=h_11008)
                    elif idx_p == 6:
                        torch.mv(w, h_11008, out=y_2048)
                    else:
                        torch.mv(w, x_2048, out=y_2048)

    for _ in range(3):
        _run_f16_token()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _run_f16_token()
    torch.mps.synchronize()
    dt_f16 = (time.perf_counter() - t0) / 10.0
    total_f16_bytes = n_layers * f16_bytes_per_layer
    fp16_ms_tok = dt_f16 * 1e3
    fp16_tok_s = 1000.0 / fp16_ms_tok
    fp16_gbps = (total_f16_bytes / 1e9) / dt_f16

    del layers_f16, x_2048, h_11008, y_2048, y_256
    torch.mps.empty_cache()
    gc.collect()

    best_p0 = min(out_modes.values(), key=lambda x: x["ms_per_tok"])
    return {
        "p0_total_bytes": total_p0_bytes,
        "p0_total_mib": round(total_p0_bytes / (1024.0 * 1024.0), 2),
        "p0_mps_resident_mib": round(p0_resident_mib, 2),
        "fp16_total_bytes": total_f16_bytes,
        "fp16_total_mib": round(total_f16_bytes / (1024.0 * 1024.0), 2),
        "p0_tg": out_modes["p0_tg"],
        "p0_l1": out_modes["p0_l1"],
        "fp16_ref_12Lx3": {
            "ms_per_tok": round(fp16_ms_tok, 2),
            "tok_per_s": round(fp16_tok_s, 2),
            "eff_gbps": round(fp16_gbps, 2),
        },
        "e2e_speedup_vs_fp16": round(fp16_ms_tok / best_p0["ms_per_tok"], 2),
    }


def compute_exp4_32b_projection(exp2: Dict[str, Any]) -> Dict[str, Any]:
    # Qwen2.5-32B: 64 layers, hidden=5120, kv_dim=1024 (40:8 GQA), intermediate=27648
    by_name = {p["name"]: p for p in exp2["projections"]}
    fwht_by_dim = {f["dim"]: f["fwht64_us"] for f in exp2["fwht64"]}

    q_row = by_name["32B_q_proj"]
    g_row = by_name["32B_gate_proj"]
    d_row = by_name["32B_down_proj"]

    # GQA k/v are 1/5 of q_proj (1024x5120 vs 5120x5120); scale time & bytes linearly
    p0_blocks_bytes = 64 * (
        2 * q_row["p0_bytes"] + 2 * (q_row["p0_bytes"] // 5) + 2 * g_row["p0_bytes"] + d_row["p0_bytes"]
    ) + 8192
    fp16_blocks_bytes = 64 * (
        2 * q_row["fp16_bytes"] + 2 * (q_row["fp16_bytes"] // 5) + 2 * g_row["fp16_bytes"] + d_row["fp16_bytes"]
    )

    p0_q_us = min(q_row["p0_tg_us"], q_row["p0_l1_us"])
    p0_g_us = min(g_row["p0_tg_us"], g_row["p0_l1_us"])
    p0_d_us = min(d_row["p0_tg_us"], d_row["p0_l1_us"])
    fwht_layer_us = 4 * fwht_by_dim[5120] + fwht_by_dim[27648]

    p0_layer_us = 2 * p0_q_us + 2 * (p0_q_us * 0.2) + 2 * p0_g_us + p0_d_us + fwht_layer_us
    fp16_layer_us = 2 * q_row["fp16_us"] + 2 * (q_row["fp16_us"] * 0.2) + 2 * g_row["fp16_us"] + d_row["fp16_us"]

    p0_ms_tok = 64 * p0_layer_us / 1e3
    fp16_ms_tok = 64 * fp16_layer_us / 1e3
    return {
        "p0_blocks_gb": round(p0_blocks_bytes / 1e9, 2),
        "p0_blocks_gib": round(p0_blocks_bytes / (1024.0 ** 3), 2),
        "fp16_blocks_gb": round(fp16_blocks_bytes / 1e9, 2),
        "fp16_blocks_gib": round(fp16_blocks_bytes / (1024.0 ** 3), 2),
        "fits_in_16gb_m4": p0_blocks_bytes < 13.0 * (1024.0 ** 3),
        "p0_projected_ms_per_tok": round(p0_ms_tok, 2),
        "p0_projected_tok_per_s": round(1000.0 / p0_ms_tok, 2),
        "fp16_bandwidth_floor_ms_per_tok": round(fp16_ms_tok, 2),
        "fp16_bandwidth_floor_tok_per_s": round(1000.0 / fp16_ms_tok, 2),
        "projected_speedup_vs_fp16": round(fp16_ms_tok / p0_ms_tok, 2),
    }


def render_markdown(res: Dict[str, Any]) -> str:
    hw = res["hardware"]
    e1 = res["exp1_bitexact"]
    e2 = res["exp2_microbench"]
    e3 = res["exp3_full_3b_e2e"]
    e4 = res["exp4_32b_feasibility"]

    lines = [
        "# Apple Mac Mini M4 (16 GB) Empirical Benchmark (`P0` Universal 8 KB LUT-GEMV)",
        "",
        f"- **Device:** `{hw['cpu']}` (`{hw['p_cores']}P + {hw['e_cores']}E` cores, `{hw['ram_gb']:.0f} GB` Unified Memory)",
        f"- **Caches:** P-core L1d = `{hw['p_l1d_kb']} KB`, E-core L1d = `{hw['e_l1d_kb']} KB`, L2 = `{hw['l2_mb']:.1f} MB` (`8 KB` codebook fits 8–16× inside L1d / Metal threadgroup SRAM)",
        f"- **Runtime:** PyTorch `{hw['torch_version']}` Metal/MPS (`torch.mps.compile_shader`)",
        "",
        "## 1. Cross-Platform Bit-Exact Parity (`0-LSB` vs. FPGA Golden Vectors)",
        "| Tile | Shape | Max LSB Diff | Verdict |",
        "|---|---|---:|---|",
    ]
    for r in e1:
        lines.append(f"| `{r['tile']}` | `{r['rows']}×{r['cols']}` | `{r['max_lsb_diff']}` | **`{r['status']}`** |")

    lines.extend([
        "",
        "## 2. Cache-Flushed `B=1` Decode Microbenchmark (`>= 160 MB` Buffer Pool)",
        "| Projection (`R×C`) | `FP16` (`µs`, `GB/s`) | `INT4 g=64` (`µs`, `GB/s`) | `P0 TG` (`µs`, `GB/s`) | `P0 L1` (`µs`, `GB/s`) | Speedup (`P0/FP16`) | Speedup (`P0/INT4`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for p in e2["projections"]:
        lines.append(
            f"| `{p['name']}` (`{p['rows']}×{p['cols']}`) | "
            f"`{p['fp16_us']}` (`{p['fp16_gbps']}`) | "
            f"`{p['int4_us']}` (`{p['int4_gbps']}`) | "
            f"`{p['p0_tg_us']}` (`{p['p0_tg_gbps']}`) | "
            f"`{p['p0_l1_us']}` (`{p['p0_l1_gbps']}`) | "
            f"**`{p['speedup_p0_vs_fp16']}×`** | **`{p['speedup_p0_vs_int4']}×`** |"
        )

    fwht_str = ", ".join(f"`C={f['dim']}`: `{f['fwht64_us']} µs`" for f in e2["fwht64"])
    lines.extend(["", f"- **Block-64 FWHT Metal Kernel Overhead:** {fwht_str}", ""])

    lines.extend([
        "## 3. Full 36-Layer `Qwen2.5-3B` End-to-End `B=1` Decode (`994 MiB` Resident Blocks)",
        "| Kernel / Mode | Footprint (`MiB`) | Latency (`ms/tok`) | Throughput (`tok/s`) | Effective Mem BW (`GB/s`) |",
        "|---|---:|---:|---:|---:|",
        f"| `FP16` (`12L×3` RAM-safe ref) | `{e3['fp16_total_mib']}` | `{e3['fp16_ref_12Lx3']['ms_per_tok']}` | `{e3['fp16_ref_12Lx3']['tok_per_s']}` | `{e3['fp16_ref_12Lx3']['eff_gbps']}` |",
        f"| **`P0` (`8 KB` Threadgroup SRAM + `FWHT64`)** | **`{e3['p0_total_mib']}`** (MPS `{e3['p0_mps_resident_mib']}`) | **`{e3['p0_tg']['ms_per_tok']}`** | **`{e3['p0_tg']['tok_per_s']}`** | **`{e3['p0_tg']['eff_gbps']}`** |",
        f"| **`P0` (`8 KB` Hardware L1 Cache + `FWHT64`)** | **`{e3['p0_total_mib']}`** (MPS `{e3['p0_mps_resident_mib']}`) | **`{e3['p0_l1']['ms_per_tok']}`** | **`{e3['p0_l1']['tok_per_s']}`** | **`{e3['p0_l1']['eff_gbps']}`** |",
        "",
        f"- **End-to-End `Qwen2.5-3B` `P0` Speedup vs. `FP16`:** **`{e3['e2e_speedup_vs_fp16']}×`** (including all `FWHT64` input/output rotations).",
        "",
        "## 4. `Qwen2.5-32B` (`64` Layers) `16 GB` Unified Memory Feasibility",
        f"- **Transformer Blocks:** `P0` = **`{e4['p0_blocks_gib']} GiB`** (`{e4['p0_blocks_gb']} GB`) vs. `FP16` = `{e4['fp16_blocks_gib']} GiB` (impossible in `16 GB`).",
        f"- **Derived `32B` `B=1` Decode (from Exp 2 cache-flushed layers + `FWHT64`):** **`{e4['p0_projected_tok_per_s']} tok/s`** (`{e4['p0_projected_ms_per_tok']} ms/tok`) vs. `{e4['fp16_bandwidth_floor_tok_per_s']} tok/s` hypothetical un-swapped `FP16` ceiling (**`{e4['projected_speedup_vs_fp16']}×`** faster).",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--vectors-root", type=Path, required=True)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    args = p.parse_args()

    assert torch.backends.mps.is_available(), "MPS required on Apple Silicon"
    lib = torch.mps.compile_shader(_METAL_SRC)

    hw = {
        "cpu": sysctl_str("machdep.cpu.brand_string"),
        "p_cores": int(sysctl_str("hw.perflevel0.physicalcpu")),
        "e_cores": int(sysctl_str("hw.perflevel1.physicalcpu")),
        "ram_gb": int(sysctl_str("hw.memsize")) / 1e9,
        "p_l1d_kb": int(sysctl_str("hw.perflevel0.l1dcachesize")) // 1024,
        "e_l1d_kb": int(sysctl_str("hw.perflevel1.l1dcachesize")) // 1024,
        "l2_mb": int(sysctl_str("hw.perflevel0.l2cachesize")) / (1024.0 * 1024.0),
        "torch_version": torch.__version__,
    }

    print("[M4] Running Exp 1: 0-LSB Cross-Platform Bit-Exact Verification...", flush=True)
    e1 = run_exp1_bitexact(lib, args.vectors_root)
    print(f"     -> {e1}", flush=True)

    print("[M4] Running Exp 2: Cache-Flushed Per-Projection Microbenchmark...", flush=True)
    e2 = run_exp2_microbench(lib)

    print("[M4] Running Exp 3: Full 36-Layer Qwen2.5-3B End-to-End B=1 Decode...", flush=True)
    e3 = run_exp3_full_3b_e2e(lib)

    e4 = compute_exp4_32b_projection(e2)

    results = {
        "hardware": hw,
        "exp1_bitexact": e1,
        "exp2_microbench": e2,
        "exp3_full_3b_e2e": e3,
        "exp4_32b_feasibility": e4,
    }
    md = render_markdown(results)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

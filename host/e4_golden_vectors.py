"""
e4_golden_vectors.py
Bit-exact Python reference matching hadamard64_butterfly.sv & e4_lut_gemm_core.sv.
Generates:
  1. Packed 12-bit index streams (96 bytes = 64 indices = 256 weights, zero padding)
  2. Simulation .hex files for tb_e4_lut_gemm.sv
  3. Binary payloads for the DE10-Lite Python host driver (de10_e4_driver.py)
"""
import math
import numpy as np


def fwht64_fixed(x_in: np.ndarray, sign_mask: int = 0, pre_sign: bool = False, post_sign: bool = False) -> np.ndarray:
    """Bit-exact replica of hadamard64_butterfly.sv (6 stages + round-to-nearest >>> 3)."""
    assert x_in.shape == (64,)
    buf = x_in.astype(np.int64).copy()
    if pre_sign:
        for i in range(64):
            if (sign_mask >> i) & 1:
                buf[i] = -buf[i]
    stride = 1
    while stride < 64:
        for i in range(64):
            if (i & stride) == 0:
                a, b = buf[i], buf[i | stride]
                buf[i] = a + b
                buf[i | stride] = a - b
        stride <<= 1
    # Exact arithmetic right shift by 3 with +4 rounding
    out = (buf + 4) >> 3
    if post_sign:
        for i in range(64):
            if (sign_mask >> i) & 1:
                out[i] = -out[i]
    return np.clip(out, -32768, 32767).astype(np.int16)


def pack_indices_12bit(indices: np.ndarray, signs: np.ndarray) -> bytes:
    """
    Pack (N_vecs,) centroid indices [0..2047] and signs {0:+1, 1:-1} into little-endian
    96-bit (12-byte) groups of 8 indices (= 32 weights). N_vecs must be a multiple of 8.
    """
    assert len(indices) == len(signs) and (len(indices) % 8 == 0)
    out = bytearray()
    for base in range(0, len(indices), 8):
        word96 = 0
        for k in range(8):
            idx11 = int(indices[base + k]) & 0x7FF
            sgn1  = int(signs[base + k]) & 0x1
            code12 = (sgn1 << 11) | idx11
            word96 |= (code12 << (k * 12))
        out.extend(word96.to_bytes(12, "little"))
    return bytes(out)


def unpack_indices_12bit(blob: bytes):
    """Inverse of pack_indices_12bit -> (indices, signs)."""
    assert len(blob) % 12 == 0
    n_groups = len(blob) // 12
    indices = np.empty(n_groups * 8, dtype=np.int32)
    signs   = np.empty(n_groups * 8, dtype=np.int32)
    for g in range(n_groups):
        word96 = int.from_bytes(blob[g*12:(g+1)*12], "little")
        for k in range(8):
            c = (word96 >> (k * 12)) & 0xFFF
            indices[g*8 + k] = c & 0x7FF
            signs[g*8 + k]   = (c >> 11) & 0x1
    return indices, signs


def e4_gemv_bitexact(
    codebook_int8: np.ndarray,  # (2048, 4) int8
    act_int8: np.ndarray,       # (C,) int8
    idx_rows: np.ndarray,       # (R, C//4) int32 in [0..2047]
    sgn_rows: np.ndarray,       # (R, C//4) int32 in {0, 1}
    scales_q15: np.ndarray,     # (R,) int16 Q1.15
) -> np.ndarray:
    """Bit-exact replica of e4_lut_gemm_core.sv returning (R,) int32."""
    R, n_vecs = idx_rows.shape
    assert codebook_int8.shape == (2048, 4)
    assert act_int8.shape == (n_vecs * 4,)
    act_v = act_int8.reshape(n_vecs, 4).astype(np.int64)
    cb_i64 = codebook_int8.astype(np.int64)
    out = np.empty(R, dtype=np.int32)
    for r in range(R):
        w = cb_i64[idx_rows[r]]                       # (n_vecs, 4)
        s = np.where(sgn_rows[r] == 1, -1, 1)[:, None]
        acc = int((w * s * act_v).sum())
        scaled = (acc * int(scales_q15[r]) + 16384) >> 15
        out[r] = np.int32(scaled)
    return out


def bytes_to_hex256_lines(blob: bytes) -> list:
    """Pad to 32-byte boundary and emit big-endian hex lines for SystemVerilog $readmemh."""
    pad = (-len(blob)) % 32
    if pad:
        blob = blob + bytes(pad)
    lines = []
    for i in range(0, len(blob), 32):
        val = int.from_bytes(blob[i:i+32], "little")
        lines.append(f"{val:064x}")
    return lines


def generate_golden_tile(rows: int = 64, cols: int = 64, seed: int = 42, out_dir: str = None):
    """Generates a deterministic (rows x cols) E4 tile and optionally writes .hex files."""
    rng = np.random.default_rng(seed)
    cb_int8   = rng.integers(-127, 128, size=(2048, 4), dtype=np.int8)
    act_int8  = rng.integers(-127, 128, size=(cols,), dtype=np.int8)
    idx_rows  = rng.integers(0, 2048, size=(rows, cols // 4), dtype=np.int32)
    sgn_rows  = rng.integers(0, 2, size=(rows, cols // 4), dtype=np.int32)
    scales_q15 = rng.integers(4096, 30000, size=(rows,), dtype=np.int16)

    expected_out = e4_gemv_bitexact(cb_int8, act_int8, idx_rows, sgn_rows, scales_q15)

    cb_bytes  = cb_int8.tobytes()
    act_bytes = act_int8.tobytes()
    idx_bytes = pack_indices_12bit(idx_rows.reshape(-1), sgn_rows.reshape(-1))
    scl_bytes = scales_q15.tobytes()

    if out_dir is not None:
        import os
        os.makedirs(out_dir, exist_ok=True)
        for fname, blob in [
            ("golden_cb.hex",  cb_bytes),
            ("golden_act.hex", act_bytes),
            ("golden_idx.hex", idx_bytes),
            ("golden_scl.hex", scl_bytes),
        ]:
            with open(os.path.join(out_dir, fname), "w") as f:
                f.write("\n".join(bytes_to_hex256_lines(blob)) + "\n")
        with open(os.path.join(out_dir, "golden_out.hex"), "w") as f:
            for v in expected_out:
                f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")

    return {
        "rows": rows, "cols": cols,
        "cb_int8": cb_int8, "act_int8": act_int8,
        "idx_rows": idx_rows, "sgn_rows": sgn_rows, "scales_q15": scales_q15,
        "cb_bytes": cb_bytes, "act_bytes": act_bytes,
        "idx_bytes": idx_bytes, "scl_bytes": scl_bytes,
        "expected_out": expected_out,
    }


if __name__ == "__main__":
    # Self-test FWHT64 orthogonality & pack/unpack roundtrip
    x = np.arange(-32, 32, dtype=np.int16) * 4
    mask = 0xA5A5_5A5A_1234_5678
    y = fwht64_fixed(x, sign_mask=mask, pre_sign=True)
    x_rec = fwht64_fixed(y, sign_mask=mask, post_sign=True)
    max_diff = int(np.abs(x - x_rec).max())
    assert max_diff <= 1, f"FWHT64 fixed-point roundtrip error too large: {max_diff}"

    tile = generate_golden_tile(64, 64)
    idx_u, sgn_u = unpack_indices_12bit(tile["idx_bytes"])
    assert np.array_equal(idx_u, tile["idx_rows"].reshape(-1))
    assert np.array_equal(sgn_u, tile["sgn_rows"].reshape(-1))
    print(f"e4_golden_vectors self-test PASS (FWHT64 max roundtrip diff={max_diff} LSB, 64x64 tile ready).")

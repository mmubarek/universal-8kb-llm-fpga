"""
de10_e4_driver.py
Unified Python Host Driver for the DE10-Lite Universal INT8 E4 (P0) LUT-GEMM Core.

Supports three drop-in transports:
  1. PyFtdiSpiTransport   : Phase 1 — Verified 30 MHz FT232H MPSSE SPI (512B chunked full-duplex RX)
  2. FT245SyncTransport   : Phase 2 — 60 MHz FT245 Synchronous FIFO via D2XX (25-40 MB/s)
  3. SoftwareEmuTransport : Local bit-exact emulator (run full CI/bring-up tests without hardware!)

Usage (Synthetic Vectors):
  python3 de10_e4_driver.py --backend emu --rows 64 --cols 2048

Usage (Real Downloaded Qwen2.5-3B M1 Golden Vectors):
  python3 de10_e4_driver.py --backend emu --vectors-dir /path/to/m1_qwen3b_golden_vectors/tile_64x2048
  sudo "$(which python3)" de10_e4_driver.py --backend spi --freq 30000000 --vectors-dir /path/to/m1_qwen3b_golden_vectors/tile_64x2048
  python3 de10_e4_driver.py --backend ft245 --vectors-dir /path/to/m1_qwen3b_golden_vectors/tile_64x2048
"""
import argparse
import os
import time
import numpy as np
from e4_golden_vectors import generate_golden_tile, unpack_indices_12bit, e4_gemv_bitexact

# IR Map matching e4_lut_gemm_core.sv & existing spi_v3_bridge
IR_ID        = 0x0
IR_CTRL      = 0x1
IR_STATUS    = 0x2
IR_DIM_CFG   = 0x3
IR_CYCLES    = 0x4
IR_MEM_ADDR  = 0x7
IR_MEM_WR256 = 0x9
IR_MEM_RD256 = 0xB

EXPECTED_CHIP_ID = 0xDE10E401

TARGET_CODEBOOK = 0
TARGET_ACT      = 1
TARGET_IDX      = 2
TARGET_SCALE    = 3
TARGET_OUT      = 4


class PyFtdiSpiTransport:
    """Phase 1: 30 MHz FT232H SPI using verified 512-byte chunked full-duplex reads."""
    def __init__(self, url: str = "ftdi://ftdi:232h/1", freq_hz: int = 30_000_000):
        from pyftdi.spi import SpiController
        self.ctrl = SpiController()
        self.ctrl.configure(url)
        self.slave = self.ctrl.get_port(cs=0, freq=freq_hz, mode=0)

    def write_cmd(self, ir: int, payload: bytes = b"") -> None:
        self.slave.write(bytes([ir]) + payload)

    def read_burst(self, ir: int, nbytes: int, chunk_size: int = 512) -> bytes:
        out = bytearray()
        offset = 0
        while offset < nbytes:
            n = min(chunk_size, nbytes - offset)
            is_first = (offset == 0)
            is_last  = (offset + n >= nbytes)
            if is_first:
                raw = self.slave.exchange(bytes([ir, 0x00]) + bytes(n), start=True, stop=is_last, duplex=True)
                out.extend(raw[2:])
            else:
                raw = self.slave.exchange(bytes(n), start=False, stop=is_last, duplex=True)
                out.extend(raw)
            offset += n
        return bytes(out)

    def close(self) -> None:
        self.ctrl.terminate()


class FT245SyncTransport:
    """Phase 2: 60 MHz FT245 Synchronous FIFO (30+ MB/s) via FTDI D2XX."""
    def __init__(self, dev_idx: int = 0):
        import ftd2xx
        from ftd2xx import defines as d
        self.dev = ftd2xx.open(dev_idx)
        self.dev.resetDevice()
        self.dev.setBitMode(0xFF, 0x00)              # Mandatory reset bitmode
        self.dev.setBitMode(0xFF, 0x40)              # Enable FT245 Sync FIFO (60 MHz)
        self.dev.setLatencyTimer(2)                  # Avoid 16 ms short-packet stall
        self.dev.setUSBParameters(65536, 65536)      # 64 KB USB bulk buffers
        self.dev.setFlowControl(d.FLOW_RTS_CTS, 0, 0)
        self.dev.purge(d.PURGE_RX | d.PURGE_TX)

    def write_cmd(self, ir: int, payload: bytes = b"") -> None:
        self.dev.write(bytes([ir]) + payload)

    def read_burst(self, ir: int, nbytes: int) -> bytes:
        self.dev.write(bytes([ir]))
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = self.dev.read(nbytes - len(buf))
            if not chunk:
                raise TimeoutError(f"FT245 read timed out at {len(buf)}/{nbytes} bytes")
            buf.extend(chunk)
        return bytes(buf)

    def close(self) -> None:
        self.dev.close()


class SoftwareEmuTransport:
    """Bit-exact behavioral model of e4_lut_gemm_core.sv for hardware-free verification."""
    def __init__(self):
        self.target = 0
        self.addr = 0
        self.rows = 64
        self.cols = 64
        self.cycles = 0
        self.mems = {
            TARGET_CODEBOOK: bytearray(8192),
            TARGET_ACT:      bytearray(2048),
            TARGET_IDX:      bytearray(65536),
            TARGET_SCALE:    bytearray(512),
            TARGET_OUT:      bytearray(1024),
        }

    def write_cmd(self, ir: int, payload: bytes = b"") -> None:
        if ir == IR_MEM_ADDR:
            w = int.from_bytes(payload[:4], "little")
            self.target = (w >> 28) & 0xF
            self.addr   = w & 0x0FFF_FFFF
        elif ir == IR_MEM_WR256:
            off = self.addr * 32
            self.mems[self.target][off : off + len(payload)] = payload
            self.addr += (len(payload) + 31) // 32
        elif ir == IR_DIM_CFG:
            w = int.from_bytes(payload[:4], "little")
            self.rows = w & 0xFFFF
            self.cols = (w >> 16) & 0xFFFF
        elif ir == IR_CTRL:
            if payload and (payload[0] & 0x1):
                cb = np.frombuffer(self.mems[TARGET_CODEBOOK], dtype=np.int8).reshape(2048, 4)
                act = np.frombuffer(self.mems[TARGET_ACT][:self.cols], dtype=np.int8)
                n_idx_bytes = (self.rows * (self.cols // 4) * 12) // 8
                idxs, sgns = unpack_indices_12bit(bytes(self.mems[TARGET_IDX][:n_idx_bytes]))
                idxs = idxs.reshape(self.rows, self.cols // 4)
                sgns = sgns.reshape(self.rows, self.cols // 4)
                scls = np.frombuffer(self.mems[TARGET_SCALE][:self.rows * 2], dtype=np.int16)
                out = e4_gemv_bitexact(cb, act, idxs, sgns, scls)
                self.mems[TARGET_OUT][:self.rows * 4] = out.tobytes()
                self.cycles = self.rows * ((self.cols // 32) * 11 + 3)

    def read_burst(self, ir: int, nbytes: int) -> bytes:
        if ir == IR_ID:
            return EXPECTED_CHIP_ID.to_bytes(4, "little")[:nbytes]
        if ir == IR_STATUS:
            return (0x2).to_bytes(4, "little")[:nbytes]
        if ir == IR_CYCLES:
            return self.cycles.to_bytes(4, "little")[:nbytes]
        if ir == IR_MEM_RD256:
            off = self.addr * 32
            data = bytes(self.mems[self.target][off : off + nbytes])
            self.addr += (nbytes + 31) // 32
            return data
        return bytes(nbytes)

    def close(self) -> None:
        pass


class DE10E4Accelerator:
    """High-level driver for loading the 8 KB codebook, streaming tiles, and running E4 GEMV."""
    def __init__(self, transport):
        self.t = transport

    def read_reg32(self, ir: int) -> int:
        return int.from_bytes(self.t.read_burst(ir, 4), "little")

    def set_mem_addr(self, target: int, word256_addr: int = 0) -> None:
        addr_word = ((target & 0xF) << 28) | (word256_addr & 0x0FFF_FFFF)
        self.t.write_cmd(IR_MEM_ADDR, addr_word.to_bytes(4, "little"))

    def write_bram(self, target: int, blob: bytes, word256_addr: int = 0) -> float:
        pad = (-len(blob)) % 32
        if pad:
            blob = blob + bytes(pad)
        self.set_mem_addr(target, word256_addr)
        t0 = time.perf_counter()
        self.t.write_cmd(IR_MEM_WR256, blob)
        return time.perf_counter() - t0

    def read_bram(self, target: int, nbytes: int, word256_addr: int = 0):
        self.set_mem_addr(target, word256_addr)
        t0 = time.perf_counter()
        data = self.t.read_burst(IR_MEM_RD256, nbytes)
        return data, time.perf_counter() - t0

    def verify_chip_id(self) -> int:
        cid = self.read_reg32(IR_ID)
        assert cid == EXPECTED_CHIP_ID, f"CHIP_ID mismatch: got 0x{cid:08X}, expected 0x{EXPECTED_CHIP_ID:08X}"
        return cid

    def run_gemv_tile(self, rows: int, cols: int) -> tuple:
        dim_word = ((cols & 0xFFFF) << 16) | (rows & 0xFFFF)
        self.t.write_cmd(IR_DIM_CFG, dim_word.to_bytes(4, "little"))
        t0 = time.perf_counter()
        self.t.write_cmd(IR_CTRL, (1).to_bytes(4, "little"))
        while True:
            st = self.read_reg32(IR_STATUS)
            if (st & 0x2) and not (st & 0x1):
                break
        wall_s = time.perf_counter() - t0
        cycles = self.read_reg32(IR_CYCLES)
        raw_out, t_rd = self.read_bram(TARGET_OUT, rows * 4, 0)
        out_i32 = np.frombuffer(raw_out, dtype=np.int32).copy()
        return out_i32, cycles, wall_s, t_rd


def load_vectors_from_dir(vdir: str) -> dict:
    """Loads real Qwen2.5-3B M1 golden vectors exported by Colab."""
    cb_int8    = np.load(os.path.join(vdir, "cb_int8.npy")).astype(np.int8)
    act_int8   = np.load(os.path.join(vdir, "x_int8.npy")).astype(np.int8)
    scales_q15 = np.load(os.path.join(vdir, "scales_q15.npy")).astype(np.int16)
    y_ref_i32  = np.load(os.path.join(vdir, "y_ref_int32.npy")).astype(np.int32)
    with open(os.path.join(vdir, "idx_u12.bin"), "rb") as f:
        idx_bytes = f.read()

    rows = int(y_ref_i32.shape[0])
    cols = int(act_int8.shape[0])
    expected_idx_bytes = (rows * (cols // 4) * 12) // 8
    assert len(idx_bytes) == expected_idx_bytes, (
        f"idx_u12.bin size mismatch: got {len(idx_bytes)}, expected {expected_idx_bytes} for {rows}x{cols}"
    )
    return {
        "rows": rows, "cols": cols,
        "cb_bytes": cb_int8.tobytes(),
        "act_bytes": act_int8.tobytes(),
        "idx_bytes": idx_bytes,
        "scl_bytes": scales_q15.tobytes(),
        "expected_out": y_ref_i32,
    }


def run_verification(backend: str, rows: int, cols: int, freq_hz: int, vectors_dir: str = None):
    if backend == "emu":
        transport = SoftwareEmuTransport()
    elif backend == "spi":
        transport = PyFtdiSpiTransport(freq_hz=freq_hz)
    elif backend == "ft245":
        transport = FT245SyncTransport()
    else:
        raise ValueError(f"Unknown backend: {backend}")

    accel = DE10E4Accelerator(transport)
    try:
        cid = accel.verify_chip_id()
        print(f"[{backend.upper()}] Connected! CHIP_ID = 0x{cid:08X}")

        if vectors_dir:
            tile = load_vectors_from_dir(vectors_dir)
            rows, cols = tile["rows"], tile["cols"]
            src_label = f"real vectors ({vectors_dir})"
        else:
            tile = generate_golden_tile(rows=rows, cols=cols, seed=42)
            src_label = "synthetic random tile"

        # 1. One-time 8 KB Universal Codebook load (stays pinned across all 36 layers!)
        t_cb  = accel.write_bram(TARGET_CODEBOOK, tile["cb_bytes"])
        # 2. Load tile activations, packed 12-bit indices, and Q1.15 scales
        t_act = accel.write_bram(TARGET_ACT, tile["act_bytes"])
        t_idx = accel.write_bram(TARGET_IDX, tile["idx_bytes"])
        t_scl = accel.write_bram(TARGET_SCALE, tile["scl_bytes"])

        # 3. Execute GEMV on FPGA & read back outputs
        got_out, cycles, wall_s, t_rd = accel.run_gemv_tile(rows, cols)

        # 4. Assert bit-exact equality
        if not np.array_equal(got_out, tile["expected_out"]):
            diffs = np.where(got_out != tile["expected_out"])[0]
            raise AssertionError(
                f"BIT-EXACT MISMATCH on {len(diffs)}/{rows} rows! "
                f"First 3: {[(int(i), int(tile['expected_out'][i]), int(got_out[i])) for i in diffs[:3]]}"
            )

        n_macs   = rows * cols
        fpga_us  = cycles * (1e6 / 50e6)
        eff_gops = (2.0 * n_macs) / (fpga_us * 1e-6) / 1e9
        idx_mbps = (len(tile["idx_bytes"]) / max(t_idx, 1e-9)) / 1e6

        print(f"[{backend.upper()}] Tile {rows}x{cols} from {src_label} ({len(tile['idx_bytes'])/1024:.1f} KB packed indices) -> BIT-EXACT PASS!")
        print(f"    One-time 8 KB CB load : {t_cb*1e3:.2f} ms")
        print(f"    Packed index upload   : {t_idx*1e3:.2f} ms ({idx_mbps:.2f} MB/s)")
        print(f"    Core compute latency  : {cycles:,} cycles @ 50 MHz = {fpga_us:.1f} us ({eff_gops:.3f} GOPS, 4 MACs/clk)")
        print(f"    Activation I/O (R+W)  : {(t_act + t_rd)*1e3:.2f} ms")
    finally:
        transport.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["emu", "spi", "ft245"], default="emu")
    p.add_argument("--vectors-dir", type=str, default=None, help="Path to exported Qwen2.5-3B tile folder (e.g. tile_64x2048)")
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--cols", type=int, default=2048)
    p.add_argument("--freq", type=int, default=30_000_000)
    args = p.parse_args()
    run_verification(args.backend, args.rows, args.cols, args.freq, args.vectors_dir)

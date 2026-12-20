"""Reusable Python Host Transports for Adafruit FT232H <-> DE10-Lite FPGA Bridges.

Supports:
  - Phase 1: `PyFtdiSpiTransport` (up to 30 MHz Mode 0 SPI, 512 B chunked full-duplex RX)
  - Phase 2: `FT245SyncTransport` (60 MHz FT245 Synchronous FIFO via FTDI D2XX, 25-40 MB/s)
"""
from __future__ import annotations


def spi_read_burst(slave, ir: int, nbytes: int, chunk_size: int = 512) -> bytes:
    """Full-duplex SPI read chunked under the FT232H 1 KB RX FIFO limit while holding CS# low."""
    out = bytearray()
    offset = 0
    while offset < nbytes:
        n = min(chunk_size, nbytes - offset)
        is_first = offset == 0
        is_last = offset + n >= nbytes
        if is_first:
            raw = slave.exchange(
                bytes([ir, 0x00]) + bytes(n),
                start=True,
                stop=is_last,
                duplex=True,
            )
            out.extend(raw[2:])
        else:
            raw = slave.exchange(
                bytes(n),
                start=False,
                stop=is_last,
                duplex=True,
            )
            out.extend(raw)
        offset += n
    return bytes(out)


class PyFtdiSpiTransport:
    """Phase 1: 30 MHz FT232H MPSSE SPI using 512-byte chunked full-duplex reads."""

    def __init__(self, url: str = "ftdi://ftdi:232h/1", freq_hz: int = 30_000_000) -> None:
        from pyftdi.spi import SpiController

        self.ctrl = SpiController()
        self.ctrl.configure(url)
        self.slave = self.ctrl.get_port(cs=0, freq=freq_hz, mode=0)

    def write_cmd(self, ir: int, payload: bytes = b"") -> None:
        self.slave.write(bytes([ir]) + payload)

    def read_burst(self, ir: int, nbytes: int, chunk_size: int = 512) -> bytes:
        return spi_read_burst(self.slave, ir, nbytes, chunk_size=chunk_size)

    def close(self) -> None:
        self.ctrl.terminate()


class FT245SyncTransport:
    """Phase 2: 60 MHz FT245 Synchronous FIFO (25-40 MB/s) via FTDI D2XX."""

    def __init__(self, dev_idx: int = 0) -> None:
        import ftd2xx
        from ftd2xx import defines as d

        self.dev = ftd2xx.open(dev_idx)
        self.dev.resetDevice()
        self.dev.setBitMode(0xFF, 0x00)
        self.dev.setBitMode(0xFF, 0x40)
        self.dev.setLatencyTimer(2)
        self.dev.setUSBParameters(65536, 65536)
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

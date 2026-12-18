"""Offline ISO/IEC 18004 Version 4-L QR code generator for EDA traceability."""

from pathlib import Path
from typing import List, Tuple
from PIL import Image


def _gf_tables() -> Tuple[List[int], List[int]]:
    exp_t, log_t = [0] * 512, [0] * 256
    x = 1
    for i in range(255):
        exp_t[i], log_t[x] = x, i
        x = (x << 1) ^ 0x11D if x & 0x80 else (x << 1)
    for i in range(255, 512):
        exp_t[i] = exp_t[i - 255]
    return exp_t, log_t


def _rs_encode(data: List[int], n_ec: int) -> List[int]:
    exp_t, log_t = _gf_tables()
    gen = [1]
    for i in range(n_ec):
        nxt = [0] * (len(gen) + 1)
        for j, g in enumerate(gen):
            nxt[j] ^= g
            if g:
                nxt[j + 1] ^= exp_t[(log_t[g] + i) % 255]
        gen = nxt
    buf = list(data) + [0] * n_ec
    for i in range(len(data)):
        coef = buf[i]
        if coef:
            lcoef = log_t[coef]
            for j, g in enumerate(gen):
                if g:
                    buf[i + j] ^= exp_t[(lcoef + log_t[g]) % 255]
    return buf[len(data):]


def generate_qr_png(text: str, out_path: Path, scale: int = 5) -> str:
    """Render an offline Version 4-L QR code PNG for a URL or traceability string."""
    raw = text.encode("utf-8")[:78]
    bits = "0100" + format(len(raw), "08b") + "".join(format(b, "08b") for b in raw) + "0000"
    bits += "0" * ((8 - len(bits) % 8) % 8)
    cw = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    pads = [0xEC, 0x11]
    while len(cw) < 80:
        cw.append(pads[len(cw) % 2])
    full = cw + _rs_encode(cw, 20)
    stream = "".join(format(b, "08b") for b in full) + "0" * 7

    size = 33
    grid = [[-1] * size for _ in range(size)]
    fixed = [[False] * size for _ in range(size)]

    def _put(r: int, c: int, v: int) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c], fixed[r][c] = v, True

    for tr, tc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for r in range(-1, 8):
            for c in range(-1, 8):
                if 0 <= r <= 6 and 0 <= c <= 6:
                    v = 1 if (r in (0, 6) or c in (0, 6) or (2 <= r <= 4 and 2 <= c <= 4)) else 0
                else:
                    v = 0
                _put(tr + r, tc + c, v)
    for r in range(size - 9, size - 4):
        for c in range(size - 9, size - 4):
            _put(r, c, 1 if (r in (size - 9, size - 5) or c in (size - 9, size - 5) or (r == size - 7 and c == size - 7)) else 0)
    for i in range(8, size - 8):
        _put(6, i, 1 - (i % 2))
        _put(i, 6, 1 - (i % 2))
    _put(size - 8, 8, 1)
    for i in range(9):
        if i != 6:
            _put(8, i, 0)
            _put(i, 8, 0)
    for i in range(8):
        _put(8, size - 1 - i, 0)
        _put(size - 1 - i, 8, 0)

    idx = 0
    up = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not fixed[r][c]:
                    bit = int(stream[idx]) if idx < len(stream) else 0
                    grid[r][c] = bit ^ (1 if (r + c) % 2 == 0 else 0)
                    idx += 1
        col -= 2
        up = not up

    fmt = "111011111000100"
    for i in range(6):
        grid[8][i] = int(fmt[i])
        grid[size - 1 - i][8] = int(fmt[i])
    grid[8][7], grid[8][8], grid[7][8] = int(fmt[6]), int(fmt[7]), int(fmt[8])
    for i in range(9, 15):
        grid[14 - i][8] = int(fmt[i])
    for i in range(6, 15):
        grid[8][size - 15 + i] = int(fmt[i])

    pad = 2
    img = Image.new("RGB", ((size + 2 * pad) * scale, (size + 2 * pad) * scale), "white")
    px = img.load()
    for r in range(size):
        for c in range(size):
            if grid[r][c] == 1:
                for dy in range(scale):
                    for dx in range(scale):
                        px[(c + pad) * scale + dx, (r + pad) * scale + dy] = (15, 23, 42)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))
    return str(out_path)

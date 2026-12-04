"""
JPEG decoder for the attention-as-sensor probe. Stdlib only.

Decodes:
    baseline sequential (SOF0), extended sequential 8-bit (SOF1),
    progressive (SOF2: spectral selection + successive approximation),
    Huffman entropy coding, 8-bit samples, 1 component (gray) or 3 components
    (YCbCr, or RGB when an Adobe APP14 marker says transform 0),
    any sampling factors 1..4 (4:4:4, 4:2:2, 4:2:0, 4:1:1, ...),
    restart markers (DRI / RSTn), EXIF orientation 1..8 (applied, logged).

Refuses (UnsupportedImage, coordinates-only named): arithmetic coding
(SOF9-SOF15), lossless (SOF3/SOF7/SOF11/SOF15), hierarchical (SOF5-7, DHP),
12-bit samples, 2 or 4 components (CMYK/YCCK), truncated or malformed streams.

Declared choices, logged in Frame.bounds so a reader knows what ran:
    idct              integer "islow", the libjpeg default (jidctint.c port)
    chroma_upsampling 2x1 and 2x2 (4:2:2, 4:2:0): triangular, as libjpeg's
                      default; other ratios: box replication. The method
                      used is logged; tests/test_jpeg.py states the tolerance.
    colour            JFIF YCbCr -> RGB (BT.601 full range), libjpeg's
                      fixed-point tables (jdcolor.c)
Speed: pure Python, about 3 s for 1600x1200 and 21 s for 4032x3024 here
(2026-12-04); a 12 MP Frame holds 12 M tuples (~1.4 GB resident). --small downsamples after the full decode.
The decoded pixels are an instrument reading of the file, not the scene: a JPEG
already carries the encoder's quantisation; that loss is upstream of this module.
"""

import struct

_ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]

_ALT = ("convert to PNG or PPM, or run coordinates-only mode (--size W H), "
        "where the physics layer reads UNMEASURED")


class JPEGError(ValueError):
    """Raised for any JPEG this module does not decode; image.py re-raises as UnsupportedImage."""


def _fail(msg):
    raise JPEGError(f"JPEG {msg}; {_ALT}")


class _Huff:
    __slots__ = ("lookup", "fast")

    def __init__(self, counts, symbols):
        # canonical Huffman: (length, code) -> symbol; fast[9-bit prefix] = (length, symbol)
        self.lookup = {}
        self.fast = [None] * 512
        code, k = 0, 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                sym = symbols[k]
                self.lookup[(length, code)] = sym
                if length <= 9:
                    lo = code << (9 - length)
                    for j in range(lo, lo + (1 << (9 - length))):
                        self.fast[j] = (length, sym)
                k += 1
                code += 1
            code <<= 1


class _Bits:
    """Entropy-coded segment reader.

    The segment is de-stuffed once (FF00 -> FF) up to the first non-RST marker;
    RSTn positions are kept as byte offsets into the de-stuffed stream. Bits are
    read through an integer window; past the segment end the window is padded
    with zeros (as libjpeg does), and a file that ends with no marker fails on
    the missing EOI.
    """
    __slots__ = ("s", "p", "acc", "n", "rst", "end")

    def __init__(self, data, pos):
        out = bytearray()
        rst = []
        n = len(data)
        i = pos
        while True:
            j = data.find(b"\xff", i)
            if j < 0 or j + 1 >= n:
                out += data[i:]
                i = n
                break
            out += data[i:j]
            nb = data[j + 1]
            if nb == 0x00:
                out.append(0xFF)
                i = j + 2
            elif 0xD0 <= nb <= 0xD7:
                rst.append(len(out))
                i = j + 2
            elif nb == 0xFF:
                i = j + 1                  # fill byte before a marker
            else:
                i = j
                break
        self.s, self.p, self.acc, self.n, self.rst, self.end = bytes(out), 0, 0, 0, rst, i

    def _fill(self, k):
        s, p, acc, n = self.s, self.p, self.acc, self.n
        while n < k:
            acc = (acc << 8) | (s[p] if p < len(s) else 0)
            p += 1
            n += 8
        self.p, self.acc, self.n = p, acc, n

    def bit(self):
        if self.n < 1:
            self._fill(1)
        self.n -= 1
        return (self.acc >> self.n) & 1

    def bits(self, k):
        if k == 0:
            return 0
        if self.n < k:
            self._fill(k)
        self.n -= k
        v = (self.acc >> self.n) & ((1 << k) - 1)
        self.acc &= (1 << self.n) - 1
        return v

    def decode(self, h):
        if self.n < 16:
            self._fill(16)
        n = self.n
        e = h.fast[(self.acc >> (n - 9)) & 511]
        if e is not None:
            self.n = n - e[0]
            self.acc &= (1 << self.n) - 1
            return e[1]
        lk = h.lookup
        for length in range(10, 17):
            s = lk.get((length, (self.acc >> (n - length)) & ((1 << length) - 1)))
            if s is not None:
                self.n = n - length
                self.acc &= (1 << self.n) - 1
                return s
        _fail("bad Huffman code")

    def receive_extend(self, s):
        if s == 0:
            return 0
        v = self.bits(s)
        return v if v >= (1 << (s - 1)) else v - (1 << s) + 1

    def reset(self):
        """At a restart interval: drop the partial byte, step to the next RSTn boundary."""
        consumed = self.p - (self.n >> 3)
        for b in self.rst:
            if b >= consumed:
                self.p, self.acc, self.n = b, 0, 0
                return
        _fail("restart marker missing")

    def end_pos(self):
        """Position of the marker that ended the scan."""
        return self.end


class _Comp:
    __slots__ = ("cid", "h", "v", "tq", "bw", "bh", "coef", "td", "ta", "pred")

    def __init__(self, cid, h, v, tq):
        self.cid, self.h, self.v, self.tq = cid, h, v, tq
        self.coef = None
        self.td = self.ta = 0
        self.pred = 0


def _exif_orientation(seg):
    """APP1 payload -> orientation 1..8, or None."""
    if not seg.startswith(b"Exif\x00\x00") or len(seg) < 14:
        return None
    t = seg[6:]
    if t[:2] == b"II":
        e = "<"
    elif t[:2] == b"MM":
        e = ">"
    else:
        return None
    try:
        off = struct.unpack(e + "I", t[4:8])[0]
        n = struct.unpack(e + "H", t[off:off + 2])[0]
        for i in range(n):
            ent = t[off + 2 + 12 * i: off + 14 + 12 * i]
            tag, typ = struct.unpack(e + "HH", ent[:4])
            if tag == 0x0112 and typ == 3:
                val = struct.unpack(e + "H", ent[8:10])[0]
                return val if 1 <= val <= 8 else None
    except (struct.error, IndexError):
        return None
    return None


# libjpeg jidctint.c ("islow") constants, CONST_BITS 13, PASS1_BITS 2
_F0298, _F0390, _F0541, _F0765 = 2446, 3196, 4433, 6270
_F0899, _F1175, _F1501, _F1847 = 7373, 9633, 12299, 15137
_F1961, _F2053, _F2562, _F3072 = 16069, 16819, 20995, 25172


def _idct_1d(i0, i1, i2, i3, i4, i5, i6, i7):
    """One 8-point pass of libjpeg's integer islow IDCT, before descale.
    Returns the 8 outputs scaled by 2**13 (even/odd butterfly as in jidctint.c)."""
    z1 = (i2 + i6) * _F0541
    t2 = z1 - i6 * _F1847
    t3 = z1 + i2 * _F0765
    t0 = (i0 + i4) << 13
    t1 = (i0 - i4) << 13
    t10, t13, t11, t12 = t0 + t3, t0 - t3, t1 + t2, t1 - t2
    a0, a1, a2, a3 = i7, i5, i3, i1
    z1, z2, z3, z4 = a0 + a3, a1 + a2, a0 + a2, a1 + a3
    z5 = (z3 + z4) * _F1175
    a0 *= _F0298; a1 *= _F2053; a2 *= _F3072; a3 *= _F1501
    z1 *= -_F0899; z2 *= -_F2562; z3 = z3 * -_F1961 + z5; z4 = z4 * -_F0390 + z5
    a0 += z1 + z3; a1 += z2 + z4; a2 += z2 + z3; a3 += z1 + z4
    return (t10 + a3, t11 + a2, t12 + a1, t13 + a0, t13 - a0, t12 - a1, t11 - a2, t10 - a3)


def _idct_block(blk, q):
    """Dequantise + 8x8 inverse DCT, integer, matching libjpeg's islow method
    (jidctint.c): columns then rows, PASS1_BITS 2, results +128 and clamped."""
    f = [blk[i] * q[i] for i in range(64)]
    ws = [0] * 64
    for c in range(8):
        col = f[c::8]
        if not any(col[1:]):
            d = col[0] << 2
            for r in range(8):
                ws[r * 8 + c] = d
            continue
        o = _idct_1d(*col)
        for r in range(8):
            ws[r * 8 + c] = (o[r] + 1024) >> 11          # DESCALE(x, 13-2)
    out = [0] * 64
    for r in range(8):
        row = ws[r * 8:r * 8 + 8]
        if not any(row[1:]):
            v = ((row[0] + 16) >> 5) + 128               # DESCALE(x, 2+3)
            v = 0 if v < 0 else 255 if v > 255 else v
            out[r * 8:r * 8 + 8] = [v] * 8
            continue
        o = _idct_1d(*row)
        for x in range(8):
            v = ((o[x] + 131072) >> 18) + 128            # DESCALE(x, 13+2+3)
            out[r * 8 + x] = 0 if v < 0 else 255 if v > 255 else v
    return out


# libjpeg jdcolor.c YCbCr->RGB tables (SCALEBITS 16)
def _fix(x):
    return int(x * 65536 + 0.5)


_CR_R = [(_fix(1.40200) * (i - 128) + 32768) >> 16 for i in range(256)]
_CB_B = [(_fix(1.77200) * (i - 128) + 32768) >> 16 for i in range(256)]
_CR_G = [-_fix(0.71414) * (i - 128) for i in range(256)]
_CB_G = [-_fix(0.34414) * (i - 128) + 32768 for i in range(256)]


def _orient(w, h, rgb, o):
    if o in (None, 1):
        return w, h, rgb
    def at(x, y):
        return rgb[y * w + x]
    if o in (2, 3, 4):
        out = []
        for y in range(h):
            for x in range(w):
                sx = w - 1 - x if o in (2, 3) else x
                sy = h - 1 - y if o in (3, 4) else y
                out.append(at(sx, sy))
        return w, h, out
    # 5..8 swap axes: output is h wide, w tall
    nw, nh = h, w
    out = []
    for y in range(nh):
        for x in range(nw):
            if o == 5:   sx, sy = y, x                  # transpose
            elif o == 6: sx, sy = y, h - 1 - x          # rotate 90 CW
            elif o == 7: sx, sy = w - 1 - y, h - 1 - x  # transverse
            else:        sx, sy = w - 1 - y, x          # 8: rotate 90 CCW
            out.append(at(sx, sy))
    return nw, nh, out


def _upsample(plane, pw, dw, dh, sx, sy, fw, fh):
    """Component plane -> fh rows of fw samples.

    2x1 and 2x2 use libjpeg's triangular ("fancy") filter, the libjpeg default
    (jdsample.c h2v1/h2v2_fancy_upsample: 3/4 nearer + 1/4 farther sample, edge
    samples replicated). Any other ratio uses box replication. The method used
    is returned and logged.
    """
    def src(r):
        return plane[r * pw: r * pw + dw]
    if sx == 1 and sy == 1:
        return [src(y) for y in range(fh)], "none"
    if (sx, sy) == (2, 1):
        rows = []
        for y in range(fh):
            s = src(y)
            out = [0] * (2 * dw)
            for i in range(dw):
                t = s[i] * 3
                out[2 * i] = (t + (s[i - 1] if i else s[i]) + 1) >> 2
                out[2 * i + 1] = (t + (s[i + 1] if i < dw - 1 else s[i]) + 2) >> 2
            rows.append(out[:fw])
        return rows, "triangular 2x1 (libjpeg fancy)"
    if (sx, sy) == (2, 2):
        rows = []
        for y in range(fh):
            r = y >> 1
            nb = r - 1 if y % 2 == 0 else r + 1
            nb = 0 if nb < 0 else dh - 1 if nb > dh - 1 else nb
            s0, s1 = src(r), src(nb)
            cs = [3 * s0[i] + s1[i] for i in range(dw)]
            out = [0] * (2 * dw)
            for i in range(dw):
                t = cs[i] * 3
                out[2 * i] = (t + (cs[i - 1] if i else cs[i]) + 8) >> 4
                out[2 * i + 1] = (t + (cs[i + 1] if i < dw - 1 else cs[i]) + 7) >> 4
            rows.append(out[:fw])
        return rows, "triangular 2x2 (libjpeg fancy)"
    rows = []
    for y in range(fh):
        s = plane[(y // sy) * pw:]
        rows.append([s[x // sx] for x in range(fw)])
    return rows, f"box {sx}x{sy} (replication)"


def decode_jpeg(data):
    """bytes -> (width, height, [(r,g,b)...], bounds-extra dict)."""
    if not data.startswith(b"\xff\xd8"):
        _fail("has no SOI marker")
    qt = {}
    hts = {}
    comps = []
    frame = None
    progressive = False
    restart = 0
    adobe = None
    jfif = False
    orientation = None
    scans = 0
    p = 2
    n = len(data)
    while True:
        while p < n and data[p] != 0xFF:
            p += 1
        while p < n and data[p] == 0xFF:
            p += 1
        if p >= n:
            _fail("ended without EOI (truncated)")
        m = data[p]
        p += 1
        if m == 0xD9:                      # EOI
            break
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            continue
        if p + 2 > n:
            _fail("truncated marker length")
        L = struct.unpack(">H", data[p:p + 2])[0]
        seg = data[p + 2:p + L]
        if len(seg) != L - 2:
            _fail(f"segment FF{m:02X} truncated")
        p += L
        if m == 0xDB:                      # DQT
            i = 0
            while i < len(seg):
                pq, tq = seg[i] >> 4, seg[i] & 15
                i += 1
                if pq:
                    vals = struct.unpack(">64H", seg[i:i + 128]); i += 128
                else:
                    vals = seg[i:i + 64]; i += 64
                t = [0] * 64
                for k in range(64):
                    t[_ZIGZAG[k]] = vals[k]
                qt[tq] = t
        elif m == 0xC4:                    # DHT
            i = 0
            while i < len(seg):
                tc, th = seg[i] >> 4, seg[i] & 15
                counts = list(seg[i + 1:i + 17])
                total = sum(counts)
                syms = list(seg[i + 17:i + 17 + total])
                if len(counts) != 16 or len(syms) != total:
                    _fail("DHT truncated")
                hts[(tc, th)] = _Huff(counts, syms)
                i += 17 + total
        elif m == 0xDD:                    # DRI
            restart = struct.unpack(">H", seg[:2])[0]
        elif m == 0xE0 and seg.startswith(b"JFIF\x00"):
            jfif = True
        elif m == 0xE1 and orientation is None:
            orientation = _exif_orientation(seg)
        elif m == 0xEE and seg.startswith(b"Adobe") and len(seg) >= 12:
            adobe = seg[11]
        elif m in (0xC0, 0xC1, 0xC2):
            if frame is not None:
                _fail("has more than one frame header")
            progressive = m == 0xC2
            prec, fh, fw, nc = seg[0], *struct.unpack(">HH", seg[1:5]), seg[5]
            if prec != 8:
                _fail(f"sample precision {prec}: only 8-bit is decoded")
            if nc not in (1, 3):
                _fail(f"{nc} components: only 1 (gray) or 3 (YCbCr/RGB) are decoded")
            if fw == 0 or fh == 0:
                _fail("frame size 0 (DNL) is not decoded")
            for k in range(nc):
                cid, hv, tq = seg[6 + 3 * k], seg[7 + 3 * k], seg[8 + 3 * k]
                h_, v_ = hv >> 4, hv & 15
                if not (1 <= h_ <= 4 and 1 <= v_ <= 4):
                    _fail(f"sampling factor {h_}x{v_} out of range")
                comps.append(_Comp(cid, h_, v_, tq))
            hmax = max(c.h for c in comps)
            vmax = max(c.v for c in comps)
            mcux = -(-fw // (8 * hmax))
            mcuy = -(-fh // (8 * vmax))
            for c in comps:
                c.bw, c.bh = mcux * c.h, mcuy * c.v
                c.coef = [[0] * 64 for _ in range(c.bw * c.bh)]
            frame = (fw, fh, hmax, vmax, mcux, mcuy)
        elif 0xC3 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            kind = ("lossless" if m in (0xC3, 0xC7, 0xCB, 0xCF) else
                    "arithmetic-coded" if m >= 0xC9 else "hierarchical")
            _fail(f"SOF FF{m:02X} ({kind}) is not decoded")
        elif m == 0xDE:
            _fail("hierarchical (DHP) is not decoded")
        elif m == 0xDA:                    # SOS
            if frame is None:
                _fail("scan before frame header")
            ns = seg[0]
            sc = []
            for k in range(ns):
                cid, t = seg[1 + 2 * k], seg[2 + 2 * k]
                c = next((c for c in comps if c.cid == cid), None)
                if c is None:
                    _fail(f"scan names unknown component {cid}")
                c.td, c.ta = t >> 4, t & 15
                sc.append(c)
            ss, se, a = seg[1 + 2 * ns], seg[2 + 2 * ns], seg[3 + 2 * ns]
            ah, al = a >> 4, a & 15
            for c in sc:
                if c.tq not in qt:
                    _fail(f"quantisation table {c.tq} not defined before scan")
            bits = _Bits(data, p)
            _scan(bits, frame, sc, hts, progressive, ss, se, ah, al, restart)
            scans += 1
            p = bits.end_pos()
    if frame is None:
        _fail("has no frame header")
    fw, fh, hmax, vmax, mcux, mcuy = frame
    # IDCT each component into a sample plane
    planes = []
    for c in comps:
        q = qt.get(c.tq)
        if q is None:
            _fail(f"quantisation table {c.tq} missing")
        pw = c.bw * 8
        plane = bytearray(pw * c.bh * 8)
        for by in range(c.bh):
            for bx in range(c.bw):
                s = _idct_block(c.coef[by * c.bw + bx], q)
                base = by * 8 * pw + bx * 8
                for y in range(8):
                    plane[base + y * pw: base + y * pw + 8] = bytes(s[y * 8:y * 8 + 8])
        planes.append((plane, pw, hmax // c.h, vmax // c.v))
    rgb = []
    if len(comps) == 1:
        plane, pw, _, _ = planes[0]
        for y in range(fh):
            row = y * pw
            for x in range(fw):
                g = plane[row + x]
                rgb.append((g, g, g))
        colour = "gray"
        ups = "none (one component)"
    else:
        transform = not (adobe == 0 or (adobe is None and not jfif and
                         [c.cid for c in comps] == [ord("R"), ord("G"), ord("B")]))
        full, methods = [], []
        for c, (plane, pw, sx, sy) in zip(comps, planes):
            dw = -(-fw * c.h // hmax)
            dh = -(-fh * c.v // vmax)
            rows, meth = _upsample(plane, pw, dw, dh, sx, sy, fw, fh)
            full.append(rows)
            methods.append(meth)
        R0, R1, R2 = full
        for y in range(fh):
            a, b_, c_ = R0[y], R1[y], R2[y]
            for x in range(fw):
                Y, cb, cr = a[x], b_[x], c_[x]
                if transform:
                    r = Y + _CR_R[cr]
                    g = Y + ((_CB_G[cb] + _CR_G[cr]) >> 16)
                    b = Y + _CB_B[cb]
                    rgb.append((0 if r < 0 else 255 if r > 255 else r,
                                0 if g < 0 else 255 if g > 255 else g,
                                0 if b < 0 else 255 if b > 255 else b))
                else:
                    rgb.append((Y, cb, cr))
        colour = "YCbCr->RGB (BT.601 full range, libjpeg fixed-point)" if transform else "RGB (Adobe transform 0)"
        ups = ", ".join(sorted(set(m for m in methods if m != "none")) or ["none"])
    w, h, rgb = _orient(fw, fh, rgb, orientation)
    sub = "x".join(f"{c.h}{c.v}" for c in comps)
    extra = {
        "jpeg_process": "progressive" if progressive else "baseline/sequential",
        "jpeg_scans": scans,
        "jpeg_sampling": sub,
        "jpeg_colour": colour,
        "jpeg_restart_interval": restart,
        "jpeg_exif_orientation": orientation,
        "jpeg_orientation_applied": orientation not in (None, 1),
        "jpeg_stored_size": [fw, fh],
        "jpeg_idct": "integer islow (libjpeg jidctint.c)",
        "jpeg_chroma_upsampling": ups,
    }
    return w, h, rgb, extra


def _scan(bits, frame, sc, hts, progressive, ss, se, ah, al, restart):
    fw, fh, hmax, vmax, mcux, mcuy = frame
    for c in sc:
        c.pred = 0
    eobrun = [0]

    def table(kind, t):
        h = hts.get((kind, t))
        if h is None:
            _fail(f"Huffman table {'DC' if kind == 0 else 'AC'}{t} not defined")
        return h

    if not progressive:
        def dec(c, blk):
            t = bits.decode(table(0, c.td))
            c.pred += bits.receive_extend(t) if t else 0
            blk[0] = c.pred
            ac = table(1, c.ta)
            k = 1
            while k < 64:
                rs = bits.decode(ac)
                r, s = rs >> 4, rs & 15
                if s == 0:
                    if r != 15:
                        break
                    k += 16
                    continue
                k += r
                if k > 63:
                    _fail("AC run past block end")
                blk[_ZIGZAG[k]] = bits.receive_extend(s)
                k += 1
    elif ss == 0:
        if se != 0:
            _fail("progressive DC scan with AC coefficients")
        if ah == 0:
            def dec(c, blk):
                t = bits.decode(table(0, c.td))
                c.pred += bits.receive_extend(t) if t else 0
                blk[0] = c.pred << al
        else:
            def dec(c, blk):
                if bits.bit():
                    blk[0] |= 1 << al
    else:
        if len(sc) != 1:
            _fail("progressive AC scan with more than one component")
        p1, m1 = 1 << al, -1 << al
        if ah == 0:
            def dec(c, blk):
                if eobrun[0] > 0:
                    eobrun[0] -= 1
                    return
                ac = table(1, c.ta)
                k = ss
                while k <= se:
                    rs = bits.decode(ac)
                    r, s = rs >> 4, rs & 15
                    if s == 0:
                        if r < 15:
                            eobrun[0] = (1 << r) - 1 + (bits.bits(r) if r else 0)
                            break
                        k += 16
                        continue
                    k += r
                    if k > 63:
                        _fail("AC run past block end")
                    blk[_ZIGZAG[k]] = bits.receive_extend(s) * (1 << al)
                    k += 1
        else:
            def refine(blk, z):
                if bits.bit() and (blk[z] & p1) == 0:
                    blk[z] += p1 if blk[z] >= 0 else m1

            def dec(c, blk):
                k = ss
                if eobrun[0] <= 0:
                    ac = table(1, c.ta)
                    while k <= se:
                        rs = bits.decode(ac)
                        r, s = rs >> 4, rs & 15
                        val = 0
                        if s == 0:
                            if r < 15:
                                eobrun[0] = (1 << r) + (bits.bits(r) if r else 0)
                                break
                        else:
                            if s != 1:
                                _fail("bad refinement magnitude")
                            val = p1 if bits.bit() else m1
                        while k <= se:
                            z = _ZIGZAG[k]
                            if blk[z] != 0:
                                refine(blk, z)
                            else:
                                if r == 0:
                                    if val:
                                        blk[z] = val
                                    k += 1
                                    break
                                r -= 1
                            k += 1
                if eobrun[0] > 0:
                    while k <= se:
                        z = _ZIGZAG[k]
                        if blk[z] != 0:
                            refine(blk, z)
                        k += 1
                    eobrun[0] -= 1

    if len(sc) == 1:
        c = sc[0]
        # non-interleaved: blocks covering the component's own extent
        cw = -(-(-(-fw * c.h // hmax)) // 8)
        ch = -(-(-(-fh * c.v // vmax)) // 8)
        units = [(bx, by) for by in range(ch) for bx in range(cw)]
        for i, (bx, by) in enumerate(units):
            if restart and i and i % restart == 0:
                bits.reset()
                c.pred = 0
                eobrun[0] = 0
            dec(c, c.coef[by * c.bw + bx])
    else:
        for i in range(mcux * mcuy):
            if restart and i and i % restart == 0:
                bits.reset()
                for c in sc:
                    c.pred = 0
                eobrun[0] = 0
            my, mx = divmod(i, mcux)
            for c in sc:
                for v in range(c.v):
                    for h in range(c.h):
                        bx, by = mx * c.h + h, my * c.v + v
                        dec(c, c.coef[by * c.bw + bx])

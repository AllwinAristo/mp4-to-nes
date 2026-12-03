#!/usr/bin/env python3
"""
make_coolgirl_169_blank.py — 8 MiB NES 2.0 Mapper 342 (COOLGIRL)
16:9 Letterboxed Active Band (256x144, scanlines 48..191) + Forced Blanking ($2001=$00)
Double-Buffered Per-Frame Bespoke CHR-RAM Streaming (576 exact tiles/frame) + 33,144 Hz DPCM.
"""

import argparse, os, struct, subprocess, tempfile, wave
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NTSC_FPS = 60.098814
VBLANKS_PER_VIDEO_FRAME = 7
VIDEO_FPS = NTSC_FPS / VBLANKS_PER_VIDEO_FRAME
SAMPLE_RATE = 33144

TOTAL_BLOCKS = 4
BANKS_PER_BLOCK = 256
DATA_BANKS_PER_BLOCK = 255
BANK_SIZE = 8192

# Share each 2 MiB outer block (Blocks 2 & 3) between Audio (banks 0..127 -> $C000 R6)
# and Video (banks 128..254 -> $A000 R7) so DMC audio DMA never collides with video data.
AUDIO_BANKS_PER_BLK = 128
VIDEO_START_BANK = 128
VIDEO_BANKS_PER_BLK = DATA_BANKS_PER_BLOCK - VIDEO_START_BANK  # 127 banks/block (254 total)

ACTIVE_W, ACTIVE_H = 256, 96
PAGES_PER_FRAME = 25                # 24 CHR pages (6,144B) + 1 Attr/Pal page (256B)
FRAME_BYTES = PAGES_PER_FRAME * 256 # 6,400 bytes/frame

NES_RGB = np.array([
    [84,84,84],    [0,30,116],    [8,16,144],    [48,0,136],    [68,0,100],    [92,0,48],     [84,4,0],      [60,24,0],
    [32,42,0],     [8,58,0],      [0,64,0],      [0,60,0],      [0,50,60],     [0,0,0],       [0,0,0],       [0,0,0],
    [152,150,152], [8,76,196],    [48,50,236],   [92,30,228],   [136,20,176],  [160,20,100],  [152,34,32],   [120,60,0],
    [84,90,0],     [40,114,0],    [8,124,0],     [0,118,40],    [0,102,120],   [0,0,0],       [0,0,0],       [0,0,0],
    [236,238,236], [76,154,236],  [120,124,236], [176,98,236],  [228,84,236],  [236,88,180],  [236,106,100], [212,136,32],
    [160,170,0],   [116,196,0],   [76,208,32],   [56,204,108],  [56,180,204],  [60,60,60],    [0,0,0],       [0,0,0],
    [255,255,255], [168,204,236], [188,188,236], [212,178,236], [236,174,236], [236,174,212], [236,180,176], [228,196,144],
    [204,210,120], [180,222,120], [168,226,144], [152,226,180], [160,214,228], [160,162,160], [0,0,0],       [0,0,0],
], dtype=np.float32)

SAFE_NES_IDS = np.array([
    0x0F,
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C,
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C,
    0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D,
], dtype=np.uint8)
N_SAFE = len(SAFE_NES_IDS)
SAFE_RGB = NES_RGB[SAFE_NES_IDS]
NES_LUMA = (0.299 * NES_RGB[:, 0] + 0.587 * NES_RGB[:, 1] + 0.114 * NES_RGB[:, 2]).astype(np.float32)
def _rgb_to_yuv_bal(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 1.25 * (b - y)
    v = 1.25 * (r - y)
    return np.stack([y, u, v], axis=-1).astype(np.float32)

SAFE_YUV = _rgb_to_yuv_bal(SAFE_RGB)
D2_SAFE = np.sum((SAFE_YUV[:, None, :] - SAFE_YUV[None, :, :]) ** 2, axis=-1).astype(np.float32)

BAYER4 = np.array([
    [0,  8,  2, 10],
    [12, 4, 14,  6],
    [3, 11,  1,  9],
    [15, 7, 13,  5],
], dtype=np.float32)
BAYER_ACT = np.tile((BAYER4 - 7.5) / 7.5, (ACTIVE_H // 4, ACTIVE_W // 4))[:, :, None].astype(np.float32)


def build_raw_rgb_safe_lut():
    vals = (np.arange(32, dtype=np.int32) << 3) | (np.arange(32, dtype=np.int32) >> 2)
    r, g, b = np.meshgrid(vals, vals, vals, indexing="ij")
    grid = _rgb_to_yuv_bal(np.stack([r, g, b], axis=-1).reshape(-1, 3).astype(np.float32))
    return np.argmin(np.sum((grid[:, None, :] - SAFE_YUV[None, :, :]) ** 2, axis=-1), axis=1).astype(np.uint8)


def _fit_3_colors_for_weights(weights_55, bg_sidx):
    cur_d = D2_SAFE[bg_sidx].copy()
    chosen = []
    for _ in range(3):
        cand_err = np.minimum(cur_d[None, :], D2_SAFE) @ weights_55
        cand_err[bg_sidx] = np.inf
        for c in chosen:
            cand_err[c] = np.inf
        best = int(np.argmin(cand_err))
        chosen.append(best)
        cur_d = np.minimum(cur_d, D2_SAFE[best])

    for pos in range(3):
        others = [bg_sidx] + [chosen[j] for j in range(3) if j != pos]
        base_d = np.min(D2_SAFE[others], axis=0)
        cand_err = np.minimum(base_d[None, :], D2_SAFE) @ weights_55
        for o in others:
            cand_err[o] = np.inf
        chosen[pos] = int(np.argmin(cand_err))

    chosen.sort(key=lambda si: float(NES_LUMA[SAFE_NES_IDS[si]]))
    return [bg_sidx, chosen[0], chosen[1], chosen[2]]


def compute_block_optimal_palettes_169(img_u8, safe_lut, lock_bg_black=False, prev_pals_sidx=None, reuse_tol=1.08):
    lut_idx = (
        ((img_u8[:, :, 0].astype(np.int32) >> 3) << 10)
        | ((img_u8[:, :, 1].astype(np.int32) >> 3) << 5)
        | (img_u8[:, :, 2].astype(np.int32) >> 3)
    )
    snapped = safe_lut[lut_idx]

    blk_pix = snapped.reshape(6, 16, 16, 16)[:, ::2, :, ::2].transpose(0, 2, 1, 3).reshape(96, 64)
    H = np.zeros((96, N_SAFE), dtype=np.float32)
    rows = np.repeat(np.arange(96), 64)
    np.add.at(H, (rows, blk_pix.ravel()), 1.0)

    if lock_bg_black:
        bg_sidx = 0
    else:
        block_presence = np.sum(H > 0, axis=0)
        total_counts = np.sum(H, axis=0)
        bg_sidx = int(np.argmax(block_presence * 10000.0 + total_counts))

    pals_sidx = np.zeros((4, 4), dtype=np.int32)
    pals_sidx[0] = _fit_3_colors_for_weights(np.sum(H, axis=0), bg_sidx)

    best_blk_err = H @ np.min(D2_SAFE[pals_sidx[0]], axis=0)
    for k in range(1, 4):
        worst_blk = int(np.argmax(best_blk_err))
        if best_blk_err[worst_blk] <= 0.0:
            pals_sidx[k] = pals_sidx[0]
            continue
        seed_w = H[worst_blk].copy()
        overlap = H @ (seed_w > 0).astype(np.float32)
        focus_mask = (overlap >= 8.0) & (best_blk_err > 0.25 * best_blk_err[worst_blk])
        cluster_w = np.sum(H[focus_mask], axis=0) if np.any(focus_mask) else seed_w
        pals_sidx[k] = _fit_3_colors_for_weights(cluster_w, bg_sidx)
        best_blk_err = np.minimum(best_blk_err, H @ np.min(D2_SAFE[pals_sidx[k]], axis=0))

    for _ in range(4):
        err_mat = np.empty((4, 96), dtype=np.float32)
        for k in range(4):
            err_mat[k] = H @ np.min(D2_SAFE[pals_sidx[k]], axis=0)
        assign = np.argmin(err_mat, axis=0)
        for k in range(4):
            m = (assign == k)
            if np.any(m):
                pals_sidx[k] = _fit_3_colors_for_weights(np.sum(H[m], axis=0), bg_sidx)
            else:
                cur_err = err_mat[assign, np.arange(96)]
                wb = int(np.argmax(cur_err))
                pals_sidx[k] = _fit_3_colors_for_weights(H[wb], bg_sidx)

    if prev_pals_sidx is not None:
        cold_err = float(np.sum(np.min(np.stack([H @ np.min(D2_SAFE[pals_sidx[k]], axis=0) for k in range(4)]), axis=0)))
        prev_err = float(np.sum(np.min(np.stack([H @ np.min(D2_SAFE[prev_pals_sidx[k]], axis=0) for k in range(4)]), axis=0)))
        if prev_err <= cold_err * reuse_tol:
            pals_sidx = prev_pals_sidx

    return SAFE_NES_IDS[pals_sidx].astype(np.uint8), pals_sidx


def quantize_active_169_blocks(dith_img, pal_rgbs):
    blocks = dith_img.reshape(6, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(96 * 256, 3)
    c16 = pal_rgbs.reshape(16, 3)
    c_norm2 = np.sum(c16 * c16, axis=1)
    scores = (c_norm2[None, :] - 2.0 * (blocks @ c16.T)).reshape(96, 256, 4, 4)
    q_idx = np.argmin(scores, axis=-1).astype(np.uint8)
    min_scores = np.min(scores, axis=-1)
    block_err = np.sum(min_scores, axis=1)
    best_p = np.argmin(block_err, axis=1).astype(np.uint8)
    q_blocks = q_idx[np.arange(96), :, best_p]
    q_act = q_blocks.reshape(6, 16, 16, 16).transpose(0, 2, 1, 3).reshape(ACTIVE_H, ACTIVE_W)
    return best_p.reshape(6, 16), q_act


def pack_attr_table_169(best_p_9x16):
    bp_pad = np.zeros((8, 16), dtype=np.uint8)
    bp_pad[1:7, :] = best_p_9x16
    g = bp_pad.reshape(4, 2, 8, 2)
    attr = g[:, 0, :, 0] | (g[:, 0, :, 1] << 2) | (g[:, 1, :, 0] << 4) | (g[:, 1, :, 1] << 6)
    return attr.astype(np.uint8).tobytes() + b"\x00" * 16


def pack_2bpp_tiles(q_tiles_Nx8x8):
    N = q_tiles_Nx8x8.shape[0]
    p0 = np.packbits(q_tiles_Nx8x8 & 1, axis=2).reshape(N, 8)
    p1 = np.packbits((q_tiles_Nx8x8 >> 1) & 1, axis=2).reshape(N, 8)
    return np.concatenate([p0, p1], axis=1).astype(np.uint8).tobytes()


def _encode_chunk_worker(args):
    f0, f1, vb_chunk, safe_lut, dither_amp, lock_bg_black = args
    bpf = ACTIVE_W * ACTIVE_H * 3
    out_packets = []
    prev_pals_sidx = None
    for i in range(f1 - f0):
        img_u8 = np.frombuffer(vb_chunk, dtype=np.uint8, count=bpf, offset=i * bpf).reshape(ACTIVE_H, ACTIVE_W, 3)
        pals, prev_pals_sidx = compute_block_optimal_palettes_169(img_u8, safe_lut, lock_bg_black=lock_bg_black, prev_pals_sidx=prev_pals_sidx)
        pal_rgbs = NES_RGB[pals]

        img_f = img_u8.astype(np.float32)
        dith_img = img_f + BAYER_ACT * dither_amp if dither_amp > 0.0 else img_f
        best_p, q_act = quantize_active_169_blocks(dith_img, pal_rgbs)

        q_tiles = q_act.reshape(12, 8, 32, 8).transpose(0, 2, 1, 3)
        chr_bytes = pack_2bpp_tiles(q_tiles.reshape(384, 8, 8))

        attr_bytes = pack_attr_table_169(best_p)
        meta_page = attr_bytes + pals.tobytes() + (b"\x00" * 192)
        out_packets.append(chr_bytes + meta_page)
    return f0, f1, out_packets


def encode_frames_169(vb, nf, dither_amp, lock_bg_black):
    safe_lut = build_raw_rgb_safe_lut()
    bpf = ACTIVE_W * ACTIVE_H * 3
    frame_packets = [None] * nf
    workers = max(1, min(4, os.cpu_count() or 1, nf))
    if workers > 1 and nf >= 8:
        edges = np.linspace(0, nf, workers * 2 + 1, dtype=int)
        tasks = [
            (int(edges[i]), int(edges[i + 1]), vb[int(edges[i]) * bpf : int(edges[i + 1]) * bpf], safe_lut, dither_amp, lock_bg_black)
            for i in range(len(edges) - 1)
            if edges[i + 1] > edges[i]
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f0, f1, pkts in ex.map(_encode_chunk_worker, tasks):
                frame_packets[f0:f1] = pkts
    else:
        _, _, pkts = _encode_chunk_worker((0, nf, vb, safe_lut, dither_amp, lock_bg_black))
        frame_packets = pkts
    print(f"Encoded {nf} frames ({nf / VIDEO_FPS:.2f}s) @ 256x144 (384 exact bespoke tiles/frame, zero lossy merging).")
    return frame_packets


def encode_dpcm(mp4_path, max_aud):
    with tempfile.TemporaryDirectory() as td:
        rw = os.path.join(td, "a.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", mp4_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-af", "highpass=f=110,acompressor=threshold=-18dB:ratio=6:attack=2:release=45:makeup=5dB,alimiter=limit=0.96",
                "-c:a", "pcm_s16le", rw,
            ],
            check=True, capture_output=True,
        )
        with wave.open(rw, "rb") as wf:
            ai = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

    dpcm_buf = bytearray(max_aud)
    dac = 64
    s = ai.astype(np.float32) / 32768.0
    chunk_len = 4081
    n_chunks = min((len(s) + chunk_len * 8 - 1) // (chunk_len * 8), max_aud // 4096)
    for c_i in range(n_chunks):
        dst_off = c_i * 4096
        for b_i in range(chunk_len):
            out_b = 0
            base = (c_i * chunk_len + b_i) * 8
            for bit in range(8):
                idx = base + bit
                sample = s[idx] if idx < len(s) else 0.0
                target = int((sample * 0.92 + 1.0) * 63.5)
                if target >= dac:
                    out_b |= (1 << bit)
                    if dac <= 125:
                        dac += 2
                else:
                    if dac >= 2:
                        dac -= 2
            dpcm_buf[dst_off + b_i] = out_b
    return bytes(dpcm_buf)


class Mini6502:
    def __init__(self, org=0xE000):
        self.org, self.buf, self.labels, self.fixups = org, bytearray(), {}, []
    def label(self, n): self.labels[n] = self.org + len(self.buf)
    def emit(self, *bs): self.buf.extend(bs)
    def rel(self, op, t): self.emit(op, 0); self.fixups.append((len(self.buf) - 1, t, "rel"))
    def abs_op(self, op, t): self.emit(op, 0, 0); self.fixups.append((len(self.buf) - 2, t, "abs"))
    def finalize(self):
        for off, n, m in self.fixups:
            ad = self.labels[n]
            if m == "rel":
                d = ad - (self.org + off + 1)
                assert -128 <= d <= 127, f"Branch out of range for {n}: {d}"
                self.buf[off] = d & 0xFF
            else:
                self.buf[off] = ad & 0xFF
                self.buf[off + 1] = (ad >> 8) & 0xFF
        return bytes(self.buf)


def build_fixed_bank_coolgirl(nf, init_bg_color):
    a = Mini6502(0xE000)
    nlo, nhi = nf & 0xFF, (nf >> 8) & 0xFF

    a.label("RESET")
    a.emit(0x78, 0xD8, 0xA2, 0x40, 0x8E, 0x17, 0x40, 0xA2, 0xFF, 0x9A, 0xE8)
    a.emit(0x8E, 0x00, 0x20, 0x8E, 0x01, 0x20, 0x8E, 0x15, 0x40)
    a.emit(0xA9, 0x0F, 0x8D, 0x10, 0x40, 0xA9, 0x40, 0x8D, 0x17, 0x40)

    a.label("vb1"); a.emit(0x2C, 0x02, 0x20); a.rel(0x10, "vb1")
    a.label("vb2"); a.emit(0x2C, 0x02, 0x20); a.rel(0x10, "vb2")

    a.emit(0xA9, 0x00, 0xAA)
    a.label("czp"); a.emit(0x95, 0x00, 0xE8); a.rel(0xD0, "czp")

    # Install 16-way unrolled page copy stub into RAM $0300..$0367
    a.emit(0xA2, 0x00, 0xA0, 0x00)
    a.label("build_stub")
    a.emit(0xA9, 0xBD, 0x9D, 0x00, 0x03)
    a.emit(0x98, 0x9D, 0x01, 0x03)
    a.emit(0xA9, 0xA0, 0x9D, 0x02, 0x03)
    a.emit(0xA9, 0x8D, 0x9D, 0x03, 0x03)
    a.emit(0xA9, 0x07, 0x9D, 0x04, 0x03)
    a.emit(0xA9, 0x20, 0x9D, 0x05, 0x03)
    a.emit(0xC8, 0x8A, 0x18, 0x69, 0x06, 0xAA, 0xC9, 0x60); a.rel(0xD0, "build_stub")
    a.emit(0xA9, 0x8A, 0x8D, 0x60, 0x03)
    a.emit(0xA9, 0x18, 0x8D, 0x61, 0x03)
    a.emit(0xA9, 0x69, 0x8D, 0x62, 0x03)
    a.emit(0xA9, 0x10, 0x8D, 0x63, 0x03)
    a.emit(0xA9, 0xAA, 0x8D, 0x64, 0x03)
    a.emit(0xA9, 0xD0, 0x8D, 0x65, 0x03)
    a.emit(0xA9, 0x99, 0x8D, 0x66, 0x03)
    a.emit(0xA9, 0x60, 0x8D, 0x67, 0x03)

    # Unmask 2 MiB PRG ($5002=$00) & unlock COOLGIRL ($5007=$03: PRG + CHR-RAM writes ON)
    a.emit(0xA9, 0x00, 0x8D, 0x02, 0x50, 0x8D, 0x04, 0x50, 0x8D, 0x06, 0x50)
    a.emit(0xA9, 0x01, 0x8D, 0x00, 0x50, 0xA9, 0x00, 0x8D, 0x01, 0x50)
    a.emit(0xA9, 0x03, 0x8D, 0x07, 0x50)

    # Switch COOLGIRL to MMC3 mode keeping $5007=$03 (CHR-RAM writes enabled)
    a.emit(0xA9, 0x01, 0x8D, 0x00, 0x50, 0xA9, 0x00, 0x8D, 0x01, 0x50, 0x8D, 0x02, 0x50)
    a.emit(0xA9, 0xA0, 0x8D, 0x03, 0x50, 0xA9, 0x40, 0x8D, 0x04, 0x50, 0xA9, 0x14, 0x8D, 0x06, 0x50, 0xA9, 0x03, 0x8D, 0x07, 0x50)
    a.emit(0xA9, 0x46, 0x8D, 0x00, 0x80, 0xA9, 0x00, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x47, 0x8D, 0x00, 0x80, 0xA9, VIDEO_START_BANK, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x00, 0x8D, 0x00, 0xA0)

    # Clear CHR-RAM 1K pages 0..28 to 0
    a.emit(0xA9, 0x00, 0x85, 0x08)
    a.label("clr_chr_bank")
    a.emit(0xA9, 0x42, 0x8D, 0x00, 0x80, 0xA5, 0x08, 0x8D, 0x01, 0x80)
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x10, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA2, 0x04, 0xA0, 0x00)
    a.label("clr_chr_lp")
    a.emit(0x8D, 0x07, 0x20, 0xC8); a.rel(0xD0, "clr_chr_lp"); a.emit(0xCA); a.rel(0xD0, "clr_chr_lp")
    a.emit(0xE6, 0x08, 0xA5, 0x08, 0xC9, 29); a.rel(0xD0, "clr_chr_bank")

    # Map R5 ($45) = bank 28 for Sprite 0, and write 1px sync bar to tile $FF ($13F0) in banks 3, 19, 28
    a.emit(0xA9, 0x45, 0x8D, 0x00, 0x80, 0xA9, 28, 0x8D, 0x01, 0x80)
    for sb in (3, 19, 28):
        a.emit(0xA9, 0x42, 0x8D, 0x00, 0x80, 0xA9, sb, 0x8D, 0x01, 0x80)
        a.emit(0x2C, 0x02, 0x20, 0xA9, 0x13, 0x8D, 0x06, 0x20, 0xA9, 0xF0, 0x8D, 0x06, 0x20)
        a.emit(0xA9, 0x80, 0xA2, 0x08)
        a.label(f"s0t_{sb}"); a.emit(0x8D, 0x07, 0x20, 0xCA); a.rel(0xD0, f"s0t_{sb}")

    # Hide all 64 OAM sprites ($FF)
    a.emit(0xA9, 0x00, 0x8D, 0x03, 0x20, 0xA9, 0xFF, 0xA2, 0x00)
    a.label("clr_oam"); a.emit(0x8D, 0x04, 0x20, 0xCA); a.rel(0xD0, "clr_oam")

    # Initialize both Nametables ($2000 and $2400): rows 0..5 & 24..29 = tile 255, rows 6..23 = 3x(0..191)
    for nt_hi in (0x20, 0x24):
        tag = f"nt{nt_hi:02x}"
        a.emit(0x2C, 0x02, 0x20, 0xA9, nt_hi, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
        a.emit(0xA9, 0xFE, 0xA0, 0x00)
        a.label(f"{tag}_top")
        a.emit(0x8D, 0x07, 0x20, 0xC8, 0xC0, 192); a.rel(0xD0, f"{tag}_top")
        a.emit(0xA2, 0x03)
        a.label(f"{tag}_act_z")
        a.emit(0xA0, 0x00)
        a.label(f"{tag}_act_t")
        a.emit(0x8C, 0x07, 0x20, 0xC8, 0xC0, 128); a.rel(0xD0, f"{tag}_act_t")
        a.emit(0xCA); a.rel(0xD0, f"{tag}_act_z")
        a.emit(0xA9, 0xFE, 0xA0, 0x00)
        a.label(f"{tag}_bot")
        a.emit(0x8D, 0x07, 0x20, 0xC8, 0xC0, 192); a.rel(0xD0, f"{tag}_bot")
        a.emit(0x2C, 0x02, 0x20, 0xA9, nt_hi, 0x8D, 0x06, 0x20, 0xA9, 0xA2, 0x8D, 0x06, 0x20, 0xA9, 0xFF, 0x8D, 0x07, 0x20)

    # Load all-black initial palette ($3F00-$3F1F)
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x0F, 0xA2, 0x20)
    a.label("bpal"); a.emit(0x8D, 0x07, 0x20, 0xCA); a.rel(0xD0, "bpal")

    # Initial displayed CHR pages (Buffer A: 0,2 / 4,6 / 8,10), video bank $05 = 128 ($80)
    a.emit(0xA9, 0, 0x85, 0x15, 0xA9, 2, 0x85, 0x16)
    a.emit(0xA9, 4, 0x85, 0x17, 0xA9, 6, 0x85, 0x18)
    a.emit(0xA9, 8, 0x85, 0x19, 0xA9, 10, 0x85, 0x1A)
    a.emit(0xA9, 0xA0, 0x85, 0x04)
    a.emit(0xA9, VIDEO_START_BANK, 0x85, 0x05, 0xA9, 0x02, 0x85, 0x0B)
    a.emit(0xA9, init_bg_color, 0x85, 0x20)

    # Start 33,144 Hz DMC
    a.emit(0xA9, 0x40, 0x8D, 0x11, 0x40, 0xA9, 0x0F, 0x8D, 0x10, 0x40)
    a.emit(0xA9, 0x00, 0x8D, 0x12, 0x40, 0xA9, 0xFF, 0x8D, 0x13, 0x40)
    a.emit(0xA9, 0x10, 0x8D, 0x15, 0x40)

    a.emit(0xA9, 0x88, 0x8D, 0x00, 0x20, 0x58)
    a.label("LOOP"); a.abs_op(0x4C, "LOOP")

    # =========================================================================
    # NMI (Scanline 241): Force blank ($2001=$00, $3F00=$0F), stream 3 CHR pages
    # cleanly without PPU bus conflict, align to Scanline 47 HBlank (~7,735 cyc)
    # =========================================================================
    a.label("NMI")
    a.emit(0x78, 0x48, 0x8A, 0x48, 0x98, 0x48)

    a.emit(0xA9, 0x00, 0x8D, 0x01, 0x20)
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x0F, 0x8D, 0x07, 0x20)

    a.emit(0xA5, 0x06, 0xC9, 0x06, 0xD0, 0x03)
    a.abs_op(0x4C, "nmi_slice7")

    # Slices 0..8: 2 CHR uploads (~4,946 cyc) + ~2,330 cyc coarse wait -> ~Scanline 43
    a.abs_op(0x20, "upload_next_chr_page")
    a.abs_op(0x20, "upload_next_chr_page")

    a.emit(0xA0, 0x05)
    a.label("s08_w_out"); a.emit(0xA2, 92)
    a.label("s08_w_in"); a.emit(0xCA); a.rel(0xD0, "s08_w_in")
    a.emit(0x88); a.rel(0xD0, "s08_w_out")
    a.abs_op(0x4C, "nmi_enable_active")

    # Slice 9: 0 CHR uploads + 40B Attr + 16B Pal + flip (~1,190 cyc) + ~6,072 cyc wait -> ~Scanline 43
    a.label("nmi_slice7")

    a.emit(0x2C, 0x02, 0x20, 0xA5, 0x1E); a.rel(0xD0, "s7_attr_nt0")
    a.emit(0xA9, 0x27); a.rel(0xD0, "s7_set_attr")
    a.label("s7_attr_nt0"); a.emit(0xA9, 0x23)
    a.label("s7_set_attr"); a.emit(0x8D, 0x06, 0x20, 0xA9, 0xC8, 0x8D, 0x06, 0x20)

    a.emit(0xA9, 0x00, 0x85, 0x07, 0xA5, 0x04, 0x85, 0x08)
    a.emit(0xA0, 0x00)
    a.label("s7_acopy")
    a.emit(0xB1, 0x07, 0x8D, 0x07, 0x20, 0xC8, 0xC0, 40); a.rel(0xD0, "s7_acopy")
    a.emit(0xA0, 48)

    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xB1, 0x07, 0x85, 0x20)
    a.label("s7_pcopy")
    a.emit(0xB1, 0x07, 0x8D, 0x07, 0x20, 0xC8, 0xC0, 64); a.rel(0xD0, "s7_pcopy")
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20, 0xA9, 0x0F, 0x8D, 0x07, 0x20)

    a.abs_op(0x20, "advance_src_page")

    a.emit(0xA5, 0x1E, 0x49, 0x01, 0x85, 0x1E)
    a.emit(0xA5, 0x1D, 0x49, 0x01, 0x85, 0x1D); a.rel(0xD0, "set_disp_buf_b")
    a.emit(0xA9, 0, 0x85, 0x15, 0xA9, 2, 0x85, 0x16)
    a.emit(0xA9, 4, 0x85, 0x17, 0xA9, 6, 0x85, 0x18)
    a.emit(0xA9, 8, 0x85, 0x19, 0xA9, 10, 0x85, 0x1A)
    a.rel(0xD0, "s7_wait_top")
    a.label("set_disp_buf_b")
    a.emit(0xA9, 16, 0x85, 0x15, 0xA9, 18, 0x85, 0x16)
    a.emit(0xA9, 20, 0x85, 0x17, 0xA9, 22, 0x85, 0x18)
    a.emit(0xA9, 24, 0x85, 0x19, 0xA9, 26, 0x85, 0x1A)

    a.label("s7_wait_top")
    a.emit(0xA0, 0x0C)
    a.label("s7_w_out"); a.emit(0xA2, 100)
    a.label("s7_w_in"); a.emit(0xCA); a.rel(0xD0, "s7_w_in")
    a.emit(0x88); a.rel(0xD0, "s7_w_out")

    # Restore universal scene tone ($20) into $3F00, map Zone 0 CHR ($15,$16), set scroll=0, enable BG!
    a.label("nmi_enable_active")
    a.emit(0xA9, 0x40, 0x8D, 0x00, 0x80, 0xA5, 0x15, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x41, 0x8D, 0x00, 0x80, 0xA5, 0x16, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x00, 0x8D, 0x03, 0x20)
    a.emit(0xA9, 46, 0x8D, 0x04, 0x20, 0xA9, 0xFF, 0x8D, 0x04, 0x20)
    a.emit(0xA9, 0x00, 0x8D, 0x04, 0x20, 0xA9, 16, 0x8D, 0x04, 0x20)
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x20, 0x8D, 0x06, 0x20, 0xA9, 0xA0, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x88, 0x8D, 0x00, 0x20, 0xA9, 0x1E, 0x8D, 0x01, 0x20)
    a.label("s0_wait"); a.emit(0x2C, 0x02, 0x20); a.rel(0x50, "s0_wait")
    a.emit(0xA9, 0x00, 0x8D, 0x01, 0x20)
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA5, 0x20, 0x8D, 0x07, 0x20)

    a.emit(0x2C, 0x02, 0x20, 0xA5, 0x1E); a.rel(0xD0, "act_nt24")
    a.emit(0xA9, 0x20); a.rel(0xD0, "act_set_vhi")
    a.label("act_nt24"); a.emit(0xA9, 0x24)
    a.label("act_set_vhi"); a.emit(0x8D, 0x06, 0x20, 0xA9, 0xC0, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x00, 0x8D, 0x05, 0x20, 0xA9, 48, 0x8D, 0x05, 0x20)
    a.emit(0xA9, 0x00, 0x85, 0x10)
    a.emit(0xA9, 0x88, 0x05, 0x1E, 0x8D, 0x00, 0x20)
    a.emit(0xA9, 0x0A, 0x8D, 0x01, 0x20)

    a.emit(0xA9, 0x01, 0x8D, 0x01, 0xE0, 0xA9, 30, 0x8D, 0x00, 0xC0, 0x8D, 0x01, 0xC0, 0x8D, 0x01, 0xE0)

    # Fractional 33,144 Hz DMC streamer (R6 at $C000-$DFFF, banks 0..127)
    a.emit(0x18, 0xA5, 0x00, 0x69, 0x53, 0x85, 0x00)
    a.emit(0xA5, 0x01, 0x69, 0x04, 0x85, 0x01); a.rel(0x90, "dmc_done")
    a.emit(0xA5, 0x1F, 0x49, 0x01, 0x85, 0x1F); a.rel(0xD0, "dmc_hi")
    a.emit(0xE6, 0x02, 0xA9, 0x46, 0x8D, 0x00, 0x80, 0xA5, 0x02, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x00); a.rel(0xF0, "dmc_fire")
    a.label("dmc_hi"); a.emit(0xA9, 0x40)
    a.label("dmc_fire")
    a.emit(0x8D, 0x12, 0x40, 0xA9, 0xFF, 0x8D, 0x13, 0x40)
    a.emit(0xA9, 0x00, 0x8D, 0x15, 0x40, 0xA9, 0x10, 0x8D, 0x15, 0x40)
    a.label("dmc_done")
    a.emit(0xA9, 0x40, 0x8D, 0x00, 0x80)
    a.emit(0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40)

    # =========================================================================
    # IRQ: State 0 = Scanline 96 (Zone 1 CHR), State 1 = Scanline 144 (Zone 2 CHR),
    #      State 2 = Scanline 192 (Bottom Blank + 2 CHR pages + slice/frame advance)
    # =========================================================================
    a.label("IRQ")
    a.emit(0x48, 0xA5, 0x10); a.rel(0xD0, "irq_chk1")
    a.emit(0xA5, 0x17, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x41, 0x8D, 0x00, 0x80, 0xA5, 0x18, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x40, 0x8D, 0x00, 0x80)
    a.emit(0x8D, 0x00, 0xE0, 0xA9, 0x01, 0x85, 0x10)
    a.emit(0xA9, 31, 0x8D, 0x00, 0xC0, 0x8D, 0x01, 0xC0, 0x8D, 0x01, 0xE0)
    a.emit(0x68, 0x40)

    a.label("irq_chk1")
    a.emit(0xC9, 0x01); a.rel(0xD0, "irq_bot_blank")
    a.emit(0xA5, 0x19, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x41, 0x8D, 0x00, 0x80, 0xA5, 0x1A, 0x8D, 0x01, 0x80)
    a.emit(0x8D, 0x00, 0xE0, 0xA9, 0x02, 0x85, 0x10)
    a.emit(0xA9, 31, 0x8D, 0x00, 0xC0, 0x8D, 0x01, 0xC0, 0x8D, 0x01, 0xE0)
    a.emit(0x68, 0x40)

    # State 2 -> Scanline 192: force $2001=$00 immediately in HBlank, then save X/Y
    a.label("irq_bot_blank")
    a.emit(0xA9, 0x00, 0x8D, 0x01, 0x20)
    a.emit(0x8A, 0x48, 0x98, 0x48, 0x8D, 0x00, 0xE0)
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x0F, 0x8D, 0x07, 0x20)

    a.emit(0xA5, 0x06, 0xC9, 0x06, 0xF0, 0x03); a.abs_op(0x4C, "bot_do_copy")
    a.abs_op(0x4C, "bot_advance_frame")

    a.label("bot_do_copy")
    a.abs_op(0x20, "upload_next_chr_page")
    a.abs_op(0x20, "upload_next_chr_page")
    a.emit(0xE6, 0x06)
    a.emit(0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40)

    a.label("bot_advance_frame")
    a.emit(0xA9, 0x00, 0x85, 0x06, 0x85, 0x07)
    a.emit(0xE6, 0x09); a.rel(0xD0, "bot_chk_end"); a.emit(0xE6, 0x0A)
    a.label("bot_chk_end")
    a.emit(0xA5, 0x0A, 0xC9, nhi); a.rel(0xD0, "bot_ret")
    a.emit(0xA5, 0x09, 0xC9, nlo); a.rel(0xD0, "bot_ret")
    a.emit(0xA9, 0x00, 0x85, 0x09, 0x85, 0x0A, 0x85, 0x00, 0x85, 0x01, 0x85, 0x02, 0x85, 0x1F)
    a.emit(0xA9, 0xA0, 0x85, 0x04)
    a.emit(0xA9, VIDEO_START_BANK, 0x85, 0x05, 0xA9, 0x02, 0x85, 0x0B)
    a.emit(0xA9, 0x01, 0x8D, 0x00, 0x50, 0xA9, 0x00, 0x8D, 0x01, 0x50)
    a.emit(0xA9, 0x46, 0x8D, 0x00, 0x80, 0xA9, 0x00, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x47, 0x8D, 0x00, 0x80, 0xA9, VIDEO_START_BANK, 0x8D, 0x01, 0x80)
    a.label("bot_ret")
    a.emit(0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40)

    # =========================================================================
    # Subroutine: upload_next_chr_page
    # =========================================================================
    a.label("upload_next_chr_page")
    a.emit(0xA5, 0x07, 0xC9, 8); a.rel(0xB0, "uchr_chk_z1")
    a.emit(0xAA)
    a.emit(0xA5, 0x1D); a.rel(0xD0, "uchr_z0_a")
    a.emit(0xA9, 16); a.rel(0xD0, "uchr_map")
    a.label("uchr_z0_a"); a.emit(0xA9, 0); a.rel(0xF0, "uchr_map")

    a.label("uchr_chk_z1")
    a.emit(0xC9, 16); a.rel(0xB0, "uchr_z2")
    a.emit(0x38, 0xE9, 8, 0xAA)
    a.emit(0xA5, 0x1D); a.rel(0xD0, "uchr_z1_a")
    a.emit(0xA9, 20); a.rel(0xD0, "uchr_map")
    a.label("uchr_z1_a"); a.emit(0xA9, 4); a.rel(0xD0, "uchr_map")

    a.label("uchr_z2")
    a.emit(0x38, 0xE9, 16, 0xAA)
    a.emit(0xA5, 0x1D); a.rel(0xD0, "uchr_z2_a")
    a.emit(0xA9, 24); a.rel(0xD0, "uchr_map")
    a.label("uchr_z2_a"); a.emit(0xA9, 8)

    a.label("uchr_map")
    a.emit(0xA8)
    a.emit(0xA9, 0x42, 0x8D, 0x00, 0x80, 0x8C, 0x01, 0x80, 0xC8)
    a.emit(0xA9, 0x43, 0x8D, 0x00, 0x80, 0x8C, 0x01, 0x80, 0xC8)
    a.emit(0xA9, 0x44, 0x8D, 0x00, 0x80, 0x8C, 0x01, 0x80)

    a.emit(0x2C, 0x02, 0x20, 0x8A, 0x18, 0x69, 0x10, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x00, 0x8D, 0x06, 0x20)

    a.emit(0xA5, 0x04)
    for k in range(16):
        a.emit(0x8D, 0x02 + k * 6, 0x03)
    a.emit(0xA2, 0x00, 0x20, 0x00, 0x03)
    a.emit(0xE6, 0x07, 0xA5, 0x07, 0xC9, 24); a.rel(0x90, "uchr_done")
    a.emit(0xA9, 23, 0x85, 0x07)
    a.label("uchr_done")

    a.label("advance_src_page")
    a.emit(0xE6, 0x04, 0xA5, 0x04, 0xC9, 0xC0); a.rel(0xD0, "asp_done")
    a.emit(0xA9, 0xA0, 0x85, 0x04)
    a.emit(0xE6, 0x05, 0xA5, 0x05, 0xC9, DATA_BANKS_PER_BLOCK); a.rel(0x90, "asp_bank")
    a.emit(0xA9, VIDEO_START_BANK, 0x85, 0x05)
    a.emit(0xE6, 0x0B, 0xA5, 0x0B, 0x4A, 0x8D, 0x00, 0x50, 0xA9, 0x00, 0x6A, 0x8D, 0x01, 0x50)
    a.label("asp_bank")
    a.emit(0xA9, 0x47, 0x8D, 0x00, 0x80, 0xA5, 0x05, 0x8D, 0x01, 0x80)
    a.label("asp_done")
    a.emit(0x60)

    code = a.finalize()
    assert len(code) <= 0x1FFA, f"Fixed bank overflow: {len(code)} bytes"
    bank = bytearray(BANK_SIZE)
    bank[0:len(code)] = code
    struct.pack_into("<H", bank, 0x1FFA, a.labels["NMI"])
    struct.pack_into("<H", bank, 0x1FFC, a.labels["RESET"])
    struct.pack_into("<H", bank, 0x1FFE, a.labels["IRQ"])
    return bytes(bank)


def build_rom(mp4_path, output_nes, aspect="fit", dither=0.0, lock_bg_black=False):
    with tempfile.TemporaryDirectory() as td:
        rv = os.path.join(td, "v.rgb")
        if aspect == "crop":
            vf = f"format=rgb24,scale={ACTIVE_W}:{ACTIVE_H}:force_original_aspect_ratio=increase:flags=bicubic,crop={ACTIVE_W}:{ACTIVE_H}"
        else:
            vf = f"format=rgb24,scale={ACTIVE_W}:{ACTIVE_H}:force_original_aspect_ratio=decrease:flags=bicubic,pad={ACTIVE_W}:{ACTIVE_H}:(ow-iw)/2:(oh-ih)/2:color=black"
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-an", "-r", f"{VIDEO_FPS:.6f}", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", rv],
            check=True, capture_output=True,
        )
        vb = open(rv, "rb").read()

    bpf = ACTIVE_W * ACTIVE_H * 3
    nf = len(vb) // bpf
    need_vid_banks = (nf * FRAME_BYTES + BANK_SIZE - 1) // BANK_SIZE
    need_data_blks = max(1, (need_vid_banks + VIDEO_BANKS_PER_BLK - 1) // VIDEO_BANKS_PER_BLK)
    need_total_blks = 2 + need_data_blks
    if need_total_blks > 64:
        max_frames_128m = (62 * VIDEO_BANKS_PER_BLK * BANK_SIZE) // FRAME_BYTES
        raise SystemExit(
            f"Error: Video is too long ({nf} frames / {nf / VIDEO_FPS:.1f}s) and exceeds the 128 MiB COOLGIRL limit "
            f"(max {max_frames_128m} frames / {max_frames_128m / VIDEO_FPS:.1f}s at {VIDEO_FPS:.2f} FPS)."
        )
    total_blocks = 4
    while total_blocks < need_total_blks:
        total_blocks *= 2
    rom_mib = total_blocks * 2
    print(f"Dynamic COOLGIRL allocation: {rom_mib} MiB ({total_blocks} blocks) for {nf} frames ({nf / VIDEO_FPS:.2f}s).")

    frame_packets = encode_frames_169(vb[: nf * bpf], nf, dither, lock_bg_black)
    max_aud = AUDIO_BANKS_PER_BLK * BANK_SIZE
    dpcm = encode_dpcm(mp4_path, max_aud)

    init_bg_color = frame_packets[0][6144 + 48]
    fbank = build_fixed_bank_coolgirl(nf, init_bg_color)

    rom = bytearray(total_blocks * BANKS_PER_BLOCK * BANK_SIZE)

    # Mirror 1,024 KiB DPCM audio in banks 0..127 of BOTH Block 2 and Block 3
    for blk in range(2, total_blocks):
        for ab in range(AUDIO_BANKS_PER_BLK):
            dst = (blk * BANKS_PER_BLOCK + ab) * BANK_SIZE
            rom[dst : dst + BANK_SIZE] = dpcm[ab * BANK_SIZE : (ab + 1) * BANK_SIZE]

    # Video stream: banks 128..254 of Block 2, then banks 128..254 of Block 3
    vid_stream = b"".join(frame_packets)
    n_vid_banks = (len(vid_stream) + BANK_SIZE - 1) // BANK_SIZE
    for vb_idx in range(n_vid_banks):
        blk = 2 + (vb_idx // VIDEO_BANKS_PER_BLK)
        bslot = VIDEO_START_BANK + (vb_idx % VIDEO_BANKS_PER_BLK)
        dst = (blk * BANKS_PER_BLOCK + bslot) * BANK_SIZE
        chunk = vid_stream[vb_idx * BANK_SIZE : (vb_idx + 1) * BANK_SIZE]
        rom[dst : dst + len(chunk)] = chunk

    for slot in (1, 3, 7, 15, 31, 63, 127, 255):
        rom[slot * BANK_SIZE : (slot + 1) * BANK_SIZE] = fbank
    for blk in range(total_blocks):
        dst = (blk * BANKS_PER_BLOCK + 255) * BANK_SIZE
        rom[dst : dst + BANK_SIZE] = fbank

    hdr = bytearray(16)
    hdr[0:4] = b"NES\x1a"
    prg_16k = total_blocks * 128
    hdr[5] = 0x00
    hdr[6] = ((342 & 0x0F) << 4) | 0x01
    hdr[7] = (342 & 0xF0) | 0x08
    hdr[8] = (342 >> 8) & 0x0F
    if prg_16k < 0xF00:
        hdr[4] = prg_16k & 0xFF
        hdr[9] = (prg_16k >> 8) & 0x0F
    else:
        exp = (total_blocks * BANKS_PER_BLOCK * BANK_SIZE).bit_length() - 1
        hdr[4] = (exp << 2) & 0xFF
        hdr[9] = 0x0F
    hdr[10] = 0x09
    hdr[11] = 0x0D

    with open(output_nes, "wb") as f:
        f.write(hdr)
        f.write(rom)
    print(f"Compiled {output_nes} ({os.path.getsize(output_nes)//1024} KB) -> {nf} frames @ {VIDEO_FPS:.2f} FPS (576 bespoke CHR-RAM tiles/frame)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input_mp4")
    ap.add_argument("output_nes")
    ap.add_argument("--aspect", choices=["fit", "crop"], default="fit")
    ap.add_argument("--dither", type=float, default=0.0)
    ap.add_argument("--lock-black", action="store_true")
    args = ap.parse_args()
    build_rom(args.input_mp4, args.output_nes, aspect=args.aspect, dither=args.dither, lock_bg_black=args.lock_black)

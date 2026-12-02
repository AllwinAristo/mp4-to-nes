#!/usr/bin/env python3
"""
make_32mb_onebus.py — 32 MiB NES 2.0 Mapper 256 (VT02+ OneBus, Submapper 0)
Full-Screen 256x240 Per-Frame CHR-ROM Video + 7,212 Hz $4011 PCM Encoder.

Key architecture:
- Unified 32 MiB OneBus ROM (16 x 2 MiB outer blocks via $4100):
    * Block 0        : Boot block (fixed 6502 code mirrored at slot 63 & slot 255)
    * Block 1        : 7,212 Hz DPCM audio (up to 255 banks = 2,088,960 B = 4m 49s)
    * Block 2 (+3)   : Per-frame Nametable (960B) + Attr (64B) + Palette (16B) + CHR descriptors (16B)
    * Remaining blks : Pure per-frame 2bpp CHR-ROM tiles (zero $2007 tile copying!)
- 3-Zone Split-Screen (--zones 3, default):
    * 768 fresh unique 8x8 tiles EVERY frame (256 top / 256 mid / 256 bottom)
      switched cleanly at scanlines 80 and 160 via MMC3/VT02 scanline IRQ!
    * Double-buffered nametables ($2000 <-> $2400) flip atomically on VBlank 6
      for zero tearing and zero half-written frame glitches.
- Raw-RGB Block-Optimal Palette Engine (NumPy):
    * Zero ffmpeg contrast/saturation filters (raw rgb24 -> 55 CRT-safe NES colors).
    * Worst-error block seeding + coordinate-descent sub-palette optimization keeps
      small high-contrast features (eyes, mouth, stars) intact instead of letting
      large background regions steal all 4 sub-palettes.

Emulator compatibility:
- Reference: NintendulatorNRS (full VT02+ OneBus support)
- Also: FCEUX / RetroArch FCEUmm (2bpp OneBus / Mapper 256)
- Note: Mesen does NOT implement Mapper 256 (UNL-OneBus).
"""

import argparse, math, os, struct, subprocess, sys, tempfile, wave
import numpy as np

NTSC_FPS = 60.098814
VBLANKS_PER_VIDEO_FRAME = 7
VIDEO_FPS = NTSC_FPS / VBLANKS_PER_VIDEO_FRAME   # 8.585545 FPS
IRQS_PER_FRAME = 120                              # 240 / 2 scanlines = 120 IRQs/frame
SAMPLE_RATE = 33144

TOTAL_BLOCKS = 16          # 16 x 2 MiB = 32 MiB exact OneBus address space
BANKS_PER_BLOCK = 256      # 256 x 8 KiB = 2 MiB per outer block
DATA_BANKS_PER_BLOCK = 255 # Slot 255 ($FF) holds the mirrored fixed 6502 code bank
BANK_SIZE = 8192

FRAME_W, FRAME_H = 256, 240
NT_BYTES = 960             # 32x30 tiles (6 slices of 160 bytes)
ATTR_BYTES = 64            # 64-byte attribute table ($23C0 or $27C0)
PAL_BYTES = 16             # 4 BG sub-palettes x 4 colors ($3F00-$3F0F)
CHR_DESC_BYTES = 16        # 10-byte CHR zone descriptor + 6-byte pad
FRAME_BYTES = NT_BYTES + ATTR_BYTES + PAL_BYTES + CHR_DESC_BYTES  # 1,056 bytes/frame
SLICE_BYTES = 160
FRAMES_PER_BANK = BANK_SIZE // FRAME_BYTES        # 7 frames/bank (7,392 B -> $BCE0 wrap)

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

# All 55 CRT-safe NES colors (includes $0F black and $2D/$3D grays; excludes $0D sync-killer)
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
D2_SAFE = np.sum((SAFE_RGB[:, None, :] - SAFE_RGB[None, :, :]) ** 2, axis=-1).astype(np.float32)

BAYER4 = np.array([
    [0,  8,  2, 10],
    [12, 4, 14,  6],
    [3, 11,  1,  9],
    [15, 7, 13,  5],
], dtype=np.float32)
BAYER_FULL = np.tile((BAYER4 - 7.5) / 7.5, (FRAME_H // 4, FRAME_W // 4))[:, :, None].astype(np.float32)


def build_raw_rgb_safe_lut():
    """Direct 5-bit/channel raw RGB -> SAFE_NES_IDS index (0..54), zero filter bias."""
    vals = (np.arange(32, dtype=np.int32) << 3) | (np.arange(32, dtype=np.int32) >> 2)
    r, g, b = np.meshgrid(vals, vals, vals, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3).astype(np.float32)
    d2 = np.sum((grid[:, None, :] - SAFE_RGB[None, :, :]) ** 2, axis=-1)
    return np.argmin(d2, axis=1).astype(np.uint8)


def get_mp4_duration(mp4_path: str) -> float:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            mp4_path,
        ],
        check=True, capture_output=True, text=True,
    )
    return float(res.stdout.strip())


def plan_onebus_32mb_layout(duration_sec: float, zones: int):
    """Allocate 16 x 2 MiB outer blocks inside the 32 MiB OneBus space."""
    est_frames = math.ceil((duration_sec + 1.0) * VIDEO_FPS)
    est_audio_bytes = math.ceil((duration_sec + 1.0) * (SAMPLE_RATE / 8.0))

    audio_banks = max(1, math.ceil(est_audio_bytes / BANK_SIZE))
    audio_blocks = math.ceil(audio_banks / DATA_BANKS_PER_BLOCK)

    nt_banks = max(1, math.ceil(est_frames / FRAMES_PER_BANK))
    nt_blocks = math.ceil(nt_banks / DATA_BANKS_PER_BLOCK)

    # Each 2 MiB block holds 2,040 KiB of CHR data (leaving slot 255 = 8 KiB free for fixed code)
    # zones=3 -> 12 KiB/frame -> 170 frames/block (2,040 KiB exact)
    # zones=3 ->  4 KiB/frame -> 510 frames/block (2,040 KiB exact)
    chr_frames_per_block = 168 if zones == 3 else 510
    chr_blocks_needed = max(1, math.ceil(est_frames / chr_frames_per_block))

    # Block 0 = boot safety block; Block 1.. = audio; next = NT/Attr/Pal; rest = CHR-ROM
    audio_start = 1
    nt_start = audio_start + audio_blocks
    chr_start = nt_start + nt_blocks
    chr_avail = TOTAL_BLOCKS - chr_start

    if chr_blocks_needed > chr_avail:
        max_frames = chr_avail * chr_frames_per_block
        raise ValueError(
            f"MP4 too long ({duration_sec:.1f}s, ~{est_frames} frames) for 32 MiB OneBus with --zones {zones}: "
            f"needs {chr_blocks_needed} CHR blocks, only {chr_avail} available "
            f"(max ~{max_frames / VIDEO_FPS:.0f}s with --zones {zones}). "
            + ("Try --zones 1 for up to ~11.8 min." if zones == 3 else "")
        )

    return {
        "audio_start": audio_start,
        "audio_blocks": audio_blocks,
        "nt_start": nt_start,
        "nt_blocks": nt_blocks,
        "chr_start": chr_start,
        "chr_blocks": chr_avail,
        "chr_frames_per_block": chr_frames_per_block,
    }


def _fit_3_colors_for_weights(weights_55, bg_sidx):
    """Pick 3 NES safe-indices minimizing squared RGB error against a 55-bin pixel histogram."""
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

    # 1 coordinate-refinement pass: re-optimize each of the 3 colors holding the other 2 fixed
    for pos in range(3):
        others = [bg_sidx] + [chosen[j] for j in range(3) if j != pos]
        base_d = np.min(D2_SAFE[others], axis=0)
        cand_err = np.minimum(base_d[None, :], D2_SAFE) @ weights_55
        for o in others:
            cand_err[o] = np.inf
        chosen[pos] = int(np.argmin(cand_err))

    chosen.sort(key=lambda si: float(NES_LUMA[SAFE_NES_IDS[si]]))
    return [bg_sidx, chosen[0], chosen[1], chosen[2]]


def compute_block_optimal_palettes(img_u8, safe_lut, lock_bg_black=False):
    """
    Block-driven raw-RGB 4-subpalette solver:
    - Computes per-16x16-block histograms (240 x 55) directly from raw RGB.
    - Selects universal BG ($3F00) by cross-block coverage (or locks $0F black).
    - Uses worst-error block seeding so small high-contrast facial regions (eyes, mouth)
      receive dedicated sub-palettes instead of getting drowned out by background area.
    """
    lut_idx = (
        ((img_u8[:, :, 0].astype(np.int32) >> 3) << 10)
        | ((img_u8[:, :, 1].astype(np.int32) >> 3) << 5)
        | (img_u8[:, :, 2].astype(np.int32) >> 3)
    )
    snapped = safe_lut[lut_idx]  # (240, 256) values in 0..54

    # Subsample 2x2 inside each 16x16 block -> (240, 64) for fast exact block histograms
    blk_pix = snapped.reshape(15, 16, 16, 16)[:, ::2, :, ::2].transpose(0, 2, 1, 3).reshape(240, 64)
    H = np.zeros((240, N_SAFE), dtype=np.float32)
    rows = np.repeat(np.arange(240), 64)
    np.add.at(H, (rows, blk_pix.ravel()), 1.0)

    if lock_bg_black:
        bg_sidx = 0  # SAFE_NES_IDS[0] == 0x0F (deep black)
    else:
        # Pick universal BG that appears across the most 16x16 blocks (tie-broken by pixel count)
        block_presence = np.sum(H > 0, axis=0)
        total_counts = np.sum(H, axis=0)
        bg_sidx = int(np.argmax(block_presence * 10000.0 + total_counts))

    # Worst-error block seeding (4 sub-palettes)
    pals_sidx = np.zeros((4, 4), dtype=np.int32)
    pals_sidx[0] = _fit_3_colors_for_weights(np.sum(H, axis=0), bg_sidx)

    # Track per-block error under current sub-palettes
    min_d0 = np.min(D2_SAFE[pals_sidx[0]], axis=0)  # (55,)
    best_blk_err = H @ min_d0                       # (240,)

    for k in range(1, 4):
        worst_blk = int(np.argmax(best_blk_err))
        if best_blk_err[worst_blk] <= 0.0:
            pals_sidx[k] = pals_sidx[0]
            continue
        # Weight blocks by their current unmet error + proximity to the worst block's colors
        seed_w = H[worst_blk].copy()
        # Pull in other poorly-represented blocks sharing significant color overlap with worst_blk
        overlap = H @ (seed_w > 0).astype(np.float32)
        focus_mask = (overlap >= 8.0) & (best_blk_err > 0.25 * best_blk_err[worst_blk])
        cluster_w = np.sum(H[focus_mask], axis=0) if np.any(focus_mask) else seed_w
        pals_sidx[k] = _fit_3_colors_for_weights(cluster_w, bg_sidx)

        min_dk = np.min(D2_SAFE[pals_sidx[k]], axis=0)
        err_k = H @ min_dk
        best_blk_err = np.minimum(best_blk_err, err_k)

    # 4 iterations of Lloyd block-coordinate descent across all 240 blocks
    for _ in range(4):
        err_mat = np.empty((4, 240), dtype=np.float32)
        for k in range(4):
            err_mat[k] = H @ np.min(D2_SAFE[pals_sidx[k]], axis=0)
        assign = np.argmin(err_mat, axis=0)

        for k in range(4):
            m = (assign == k)
            if np.any(m):
                pals_sidx[k] = _fit_3_colors_for_weights(np.sum(H[m], axis=0), bg_sidx)
            else:
                # Re-seed empty cluster from highest-error block
                cur_err = err_mat[assign, np.arange(240)]
                wb = int(np.argmax(cur_err))
                pals_sidx[k] = _fit_3_colors_for_weights(H[wb], bg_sidx)

    return SAFE_NES_IDS[pals_sidx].astype(np.uint8)


def quantize_frame_blocks(dith_img, pal_rgbs):
    """Assign each 16x16 block to its lowest-error sub-palette and quantize all 256x240 pixels via BLAS."""
    blocks = dith_img.reshape(15, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(240 * 256, 3)
    c16 = pal_rgbs.reshape(16, 3)                           # 4 sub-palettes x 4 colors
    c_norm2 = np.sum(c16 * c16, axis=1)                     # (16,)
    # ||x - c||^2 up to constant ||x||^2: c_norm2 - 2*(x @ c.T) -> single BLAS matmul!
    scores = (c_norm2[None, :] - 2.0 * (blocks @ c16.T)).reshape(240, 256, 4, 4)
    q_idx = np.argmin(scores, axis=-1).astype(np.uint8)     # (240, 256, 4)
    min_scores = np.min(scores, axis=-1)                    # (240, 256, 4)
    block_err = np.sum(min_scores, axis=1)                  # (240, 4)
    best_p = np.argmin(block_err, axis=1).astype(np.uint8)  # (240,)
    q_blocks = q_idx[np.arange(240), :, best_p]             # (240, 256)
    q_img = q_blocks.reshape(15, 16, 16, 16).transpose(0, 2, 1, 3).reshape(FRAME_H, FRAME_W)
    return best_p.reshape(15, 16), q_img


def pack_attr_table(best_p_15x16):
    bp_pad = np.zeros((16, 16), dtype=np.uint8)
    bp_pad[:15, :] = best_p_15x16
    g = bp_pad.reshape(8, 2, 8, 2)
    attr = g[:, 0, :, 0] | (g[:, 0, :, 1] << 2) | (g[:, 1, :, 0] << 4) | (g[:, 1, :, 1] << 6)
    return attr.astype(np.uint8).tobytes()


def compress_zone_to_256_tiles(q_tiles_Nx8x8, tile_pals_N, pal_rgbs):
    """
    Pack N quantized 8x8 tiles (320 per zone in 3-zone mode, or 960 in 1-zone mode)
    into <= 256 bespoke 2bpp NES CHR tiles (4,096 bytes) + N nametable indices.
    - When unique tiles <= 256: 100.0% lossless 1x1 pixel-exact output!
    - When unique tiles > 256: merges only the lowest RGB-error near-duplicate pairs.
    """
    N = q_tiles_Nx8x8.shape[0]
    p0 = np.packbits(q_tiles_Nx8x8 & 1, axis=2).reshape(N, 8)
    p1 = np.packbits((q_tiles_Nx8x8 >> 1) & 1, axis=2).reshape(N, 8)
    packed = np.concatenate([p0, p1], axis=1)  # (N, 16) uint8

    # Fast deduplication via structured 16-byte view
    packed_view = np.ascontiguousarray(packed).view(np.dtype((np.void, 16))).ravel()
    uniq_void, first_idx, inv_idx, counts = np.unique(
        packed_view, return_index=True, return_inverse=True, return_counts=True
    )
    U = len(uniq_void)
    uniq_bytes = packed[first_idx]  # (U, 16)

    if U <= 256:
        chr_4k = bytearray(4096)
        chr_4k[:U * 16] = uniq_bytes.tobytes()
        return bytes(chr_4k), inv_idx.astype(np.uint8)

    # Merge lowest-error near-duplicate tiles until U == 256 (at most 64 merges in 3-zone mode)
    # Build RGB vectors (U, 192) using each unique tile's representative sub-palette
    u_q = q_tiles_Nx8x8[first_idx].reshape(U, 64)
    u_pal = tile_pals_N[first_idx]
    u_rgb = pal_rgbs[u_pal[:, None], u_q].reshape(U, 192).astype(np.float32)

    norms = np.sum(u_rgb * u_rgb, axis=1)
    dist_mat = np.maximum(0.0, norms[:, None] + norms[None, :] - 2.0 * (u_rgb @ u_rgb.T))
    np.fill_diagonal(dist_mat, np.inf)

    # Agglomerative greedy merge: drop the lower-frequency tile into its closest partner
    alive = np.ones(U, dtype=bool)
    parent = np.arange(U, dtype=np.int32)
    w = counts.astype(np.float32).copy()
    merges_needed = U - 256

    for _ in range(merges_needed):
        # Cost of merging tile i into tile j is w[i] * dist[i, j]
        # Find minimum weighted merge across alive tiles
        best_j = np.argmin(dist_mat, axis=1)
        best_d = dist_mat[np.arange(U), best_j]
        merge_cost = np.where(alive, w * best_d, np.inf)
        src = int(np.argmin(merge_cost))
        dst = int(best_j[src])

        alive[src] = False
        parent[src] = dst
        w[dst] += w[src]
        dist_mat[src, :] = np.inf
        dist_mat[:, src] = np.inf

    # Resolve parent chains to surviving tile IDs 0..255
    for i in range(U):
        r = i
        while not alive[r]:
            r = parent[r]
        parent[i] = r

    survivors = np.flatnonzero(alive)
    remap = np.zeros(U, dtype=np.uint8)
    remap[survivors] = np.arange(len(survivors), dtype=np.uint8)
    nt_indices = remap[parent[inv_idx]]

    chr_4k = bytearray(4096)
    chr_4k[:len(survivors) * 16] = uniq_bytes[survivors].tobytes()
    return bytes(chr_4k), nt_indices


def encode_video_and_audio(mp4_path, layout, zones, aspect_mode, dither_amp, lock_bg_black):
    safe_lut = build_raw_rgb_safe_lut()
    with tempfile.TemporaryDirectory() as td:
        rv, rw = os.path.join(td, "v.rgb"), os.path.join(td, "a.wav")
        # Pure raw RGB scaling/framing — zero eq/contrast/saturation filters
        if aspect_mode == "crop":
            vf = (
                f"format=rgb24,scale=292:{FRAME_H}:force_original_aspect_ratio=increase:flags=bicubic,"
                f"crop=292:{FRAME_H},scale={FRAME_W}:{FRAME_H}:flags=bicubic"
            )
        else:
            vf = (
                f"format=rgb24,scale=292:{FRAME_H}:force_original_aspect_ratio=decrease:flags=bicubic,"
                f"pad=292:{FRAME_H}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"scale={FRAME_W}:{FRAME_H}:flags=bicubic"
            )
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-an", "-r", f"{VIDEO_FPS:.6f}", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", rv],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-af", "highpass=f=110,acompressor=threshold=-18dB:ratio=6:attack=2:release=45:makeup=5dB,alimiter=limit=0.96",
             "-c:a", "pcm_s16le", rw],
            check=True, capture_output=True,
        )
        vb = open(rv, "rb").read()
        with wave.open(rw, "rb") as wf:
            ar = wf.readframes(wf.getnframes())
            ai = np.frombuffer(ar, dtype="<i2")

    bpf = FRAME_W * FRAME_H * 3
    nf = len(vb) // bpf
    max_vid_frames = min(
        layout["nt_blocks"] * DATA_BANKS_PER_BLOCK * FRAMES_PER_BANK,
        layout["chr_blocks"] * layout["chr_frames_per_block"],
    )
    max_aud = layout["audio_blocks"] * DATA_BANKS_PER_BLOCK * BANK_SIZE
    if nf > max_vid_frames:
        raise ValueError(f"Decoded {nf} frames, exceeding 32 MiB layout capacity ({max_vid_frames} frames).")
    if len(ai) > max_aud * 8:
        raise ValueError(f"Decoded {len(ai)} audio samples, exceeding allocated audio capacity ({max_aud} bytes).")

    dpcm_buf = bytearray(max_aud)
    dac = 64
    s = ai.astype(np.float32) / 32768.0
    chunk_len = 4081
    max_chunks = max_aud // 4096
    n_chunks = min((len(s) + chunk_len * 8 - 1) // (chunk_len * 8), max_chunks)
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
    pcm = bytes(dpcm_buf)

    chr_per_blk = layout["chr_frames_per_block"]
    chr_start = layout["chr_start"]
    tiles_per_frame_label = "768 fresh tiles/frame (3-zone)" if zones == 3 else "256 fresh tiles/frame (1-zone)"
    print(f"Encoding {nf} frames ({nf/VIDEO_FPS:.2f}s) @ {VIDEO_FPS:.2f} FPS, {tiles_per_frame_label} + {SAMPLE_RATE} Hz DPCM...")

    frame_packets = []
    chr_chunks = []  # list of (chr_outer_blk, base_1k, bytes_4k_or_12k)
    exact_zone_hits = 0
    total_zones_encoded = 0

    for f in range(nf):
        img_u8 = np.frombuffer(vb, dtype=np.uint8, count=bpf, offset=f * bpf).reshape(FRAME_H, FRAME_W, 3)
        pals = compute_block_optimal_palettes(img_u8, safe_lut, lock_bg_black=lock_bg_black)
        pal_rgbs = NES_RGB[pals]

        img_f = img_u8.astype(np.float32)
        dith_img = img_f + BAYER_FULL * dither_amp if dither_amp > 0.0 else img_f

        best_p, q_img = quantize_frame_blocks(dith_img, pal_rgbs)
        attr_out = pack_attr_table(best_p)
        tile_pal = np.repeat(np.repeat(best_p, 2, axis=0), 2, axis=1)  # (30, 32)
        q_tiles = q_img.reshape(30, 8, 32, 8).transpose(0, 2, 1, 3)    # (30, 32, 8, 8)

        chr_blk = chr_start + (f // chr_per_blk)
        f_in_blk = f % chr_per_blk

        if zones == 3:
            base_1k = (f_in_blk // 21) * 256 + (f_in_blk % 21) * 12
            nt_2d = np.zeros((30, 32), dtype=np.uint8)
            z_chr = []
            z_regs = []
            for z in range(3):
                r0, r1 = z * 10, (z + 1) * 10
                c4k, nt_z = compress_zone_to_256_tiles(
                    q_tiles[r0:r1].reshape(320, 8, 8),
                    tile_pal[r0:r1].reshape(320),
                    pal_rgbs,
                )
                nt_2d[r0:r1] = nt_z.reshape(10, 32)
                z_chr.append(c4k)
                bk = base_1k + z * 4
                inter = (bk >> 8) & 0x07
                inner = bk & 0xFF
                even_b = inner & 0xFE
                z_regs.extend([inter << 4, even_b, (even_b + 2) & 0xFF])
                total_zones_encoded += 1
                if c4k[-16:] == b"\x00" * 16:
                    exact_zone_hits += 1
            chr_chunks.append((chr_blk, base_1k, b"".join(z_chr)))
        else:
            base_1k = f_in_blk * 4
            c4k, nt_flat = compress_zone_to_256_tiles(
                q_tiles.reshape(960, 8, 8),
                tile_pal.reshape(960),
                pal_rgbs,
            )
            nt_2d = nt_flat.reshape(30, 32)
            bk = base_1k
            inter = (bk >> 8) & 0x07
            inner = bk & 0xFF
            even_b = inner & 0xFE
            z_regs = [inter << 4, even_b, (even_b + 2) & 0xFF] * 3
            chr_chunks.append((chr_blk, base_1k, c4k))
            total_zones_encoded += 1

        # 16-byte CHR zone descriptor: [chr_outer, z0_i, z0_r0, z0_r1, z1_i, z1_r0, z1_r1, z2_i, z2_r0, z2_r1, 0..0]
        chr_desc = bytes([chr_blk & 0x0F] + z_regs + [0] * 6)
        frame_packets.append(nt_2d.tobytes() + attr_out + pals.tobytes() + chr_desc)

        if (f + 1) % 250 == 0 or (f + 1) == nf:
            print(f"  [{f + 1}/{nf}] frames encoded...")

    if zones == 3:
        print(f"  3-zone lossless exact-tile rate: ~{100.0 * exact_zone_hits / max(1, total_zones_encoded):.1f}% of zones needed zero tile merging.")

    return pcm, frame_packets, chr_chunks, nf


class Mini6502:
    def __init__(self, org=0xE000):
        self.org, self.buf, self.labels, self.fixups = org, bytearray(), {}, []
    def label(self, n): self.labels[n] = self.org + len(self.buf)
    def emit(self, *bs): self.buf.extend(bs)
    def rel(self, op, t): self.emit(op, 0); self.fixups.append((len(self.buf)-1, t, "rel"))
    def abs_op(self, op, t): self.emit(op, 0, 0); self.fixups.append((len(self.buf)-2, t, "abs"))
    def finalize(self):
        for off, n, m in self.fixups:
            ad = self.labels[n]
            if m == "rel":
                d = ad - (self.org + off + 1)
                assert -128 <= d <= 127, f"Branch out of range for {n}: {d}"
                self.buf[off] = d & 0xFF
            else:
                self.buf[off] = ad & 0xFF; self.buf[off+1] = (ad >> 8) & 0xFF
        return bytes(self.buf)


def build_fixed_bank_onebus(nf, layout, init_chr_desc, pcm_bytes=b""):
    """
    Assemble 6502 fixed bank ($E000-$FFFF) for NES 2.0 Mapper 256 (VT02+ OneBus Submapper 0).
    Zero-Page Map:
      $00:$01 = Audio PRG pointer ($8000..$9FFF)
      $02     = Audio PRG inner 8 KiB bank ($4107, 0..254)
      $03:$04 = Video NT PRG pointer ($A000..$BCE0)
      $05     = Video NT PRG inner 8 KiB bank ($4108, 0..254)
      $06     = VBlank slice counter (0..5 = 160B NT, 6 = 64B Attr + 16B Pal + 10B CHR desc + flip)
      $07:$08 = Back-buffer VRAM write pointer ($2000..$23BF or $2400..$27BF)
      $09:$0A = Frame counter (0..nf-1)
      $0E     = Video NT PRG outer block << 4 (for $4100 upper nibble)
      $0F     = Audio PRG outer block << 4 (for $4100 upper nibble)
      $10     = Scanline-pair IRQ counter (40 = scanline 80 Zone 1, 80 = scanline 160 Zone 2)
      $14     = Active CHR outer block (0..15, for $4100 lower nibble)
      $15..$17= Active Zone 0 CHR regs: $2018 (inter<<4), $2016 (r0), $2017 (r1)
      $18..$1A= Active Zone 1 CHR regs: $2018 (inter<<4), $2016 (r0), $2017 (r1)
      $1B..$1D= Active Zone 2 CHR regs: $2018 (inter<<4), $2016 (r0), $2017 (r1)
      $1E     = Displayed nametable toggle (0 = displaying $2000 / writing $2400; 1 = displaying $2400 / writing $2000)
    """
    a = Mini6502(0xE000)
    nlo, nhi = nf & 0xFF, (nf >> 8) & 0xFF
    aud_start_hi = (layout["audio_start"] & 0x0F) << 4
    aud_end_hi = ((layout["audio_start"] + layout["audio_blocks"]) & 0x0F) << 4
    nt_start_hi = (layout["nt_start"] & 0x0F) << 4

    a.label("RESET")
    a.emit(0x78, 0xD8, 0xA2, 0x40, 0x8E, 0x17, 0x40, 0xA2, 0xFF, 0x9A, 0xE8)
    a.emit(0x8E, 0x00, 0x20, 0x8E, 0x01, 0x20, 0x8E, 0x15, 0x40)
    a.emit(0xA9, 0x0F, 0x8D, 0x10, 0x40)  # Enable DMC ($4011 direct PCM)
    a.emit(0xA9, 0x40, 0x8D, 0x17, 0x40)  # Disable APU frame IRQ

    # Configure VT02+ OneBus registers immediately (safe from any boot bank since fixed bank is mirrored):
    # $410B = $07 (2 MiB inner PRG bank size: AND mask=$FF, Middle=$00, $E000=$FF)
    # $410A = $00 (Middle PRG = 0)
    # $4105 = $00 (Normal MMC3 layout, no A12/A14 inversion, no NTRAM-as-CHR-RAM)
    # $4106 = $00 (Vertical mirroring: $2000 and $2400 are 2 distinct nametables for double buffering!)
    # $2010 = $00 (Standard 2bpp NES mode, Address Extension OFF)
    # $201A = $00 (256 KiB inner CHR bank size: AND mask=$FF, Middle=$00)
    a.emit(0xA9, 0x07, 0x8D, 0x0B, 0x41)
    a.emit(0xA9, 0x00)
    a.emit(0x8D, 0x0A, 0x41, 0x8D, 0x06, 0x41)
    a.emit(0xA9, 0x40, 0x8D, 0x05, 0x41)
    a.emit(0xA9, 0x00)
    a.emit(0x8D, 0x10, 0x20, 0x8D, 0x1A, 0x20, 0x8D, 0x18, 0x20)
    a.emit(0x8D, 0x07, 0x41, 0x8D, 0x08, 0x41)  # $8000 = bank 0, $A000 = bank 0
    a.emit(0xA9, aud_start_hi | (init_chr_desc[0] & 0x0F), 0x8D, 0x00, 0x41)

    a.label("vb1"); a.emit(0x2C, 0x02, 0x20); a.rel(0x10, "vb1")
    a.label("vb2"); a.emit(0x2C, 0x02, 0x20); a.rel(0x10, "vb2")

    # Clear Zero Page
    a.emit(0xA9, 0x00, 0xAA)
    a.label("czp"); a.emit(0x95, 0x00, 0xE8); a.rel(0xD0, "czp")

    # Initialize active CHR descriptor ($14..$1D) to Frame 0's CHR banks
    a.emit(0xA2, 0x00)
    a.label("icdesc")
    a.abs_op(0xBD, "INIT_CHR_DESC")
    a.emit(0x95, 0x14, 0xE8, 0xE0, 0x0A); a.rel(0xD0, "icdesc")

    # Program initial Zone 0 CHR banks
    a.emit(0xA5, 0x15, 0x8D, 0x18, 0x20)
    a.emit(0xA5, 0x16, 0x8D, 0x16, 0x20)
    a.emit(0xA5, 0x17, 0x8D, 0x17, 0x20)

    # Load all-black initial palette ($3F00-$3F1F) so first 7 VBlanks stay cleanly black
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x0F, 0xA2, 0x20)
    a.label("bpal"); a.emit(0x8D, 0x07, 0x20, 0xCA); a.rel(0xD0, "bpal")

    # Clear BOTH nametables ($2000-$27FF = 8 pages) to tile 0
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x20, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA2, 0x08, 0xA0, 0x00)
    a.label("cnt"); a.emit(0x8D, 0x07, 0x20, 0xC8); a.rel(0xD0, "cnt"); a.emit(0xCA); a.rel(0xD0, "cnt")

    # Init pointers:
    # Audio: $00:$01 = $8000, $02 = 0, $0F = aud_start_hi
    # Video NT: $03:$04 = $A000, $05 = 0, $0E = nt_start_hi
    # Double-buffer: disp_nt ($1E) = 0 (showing $2000), back-buffer write ptr ($07:$08) = $2400
    a.emit(0xA9, 0x00, 0x85, 0x00, 0x85, 0x01, 0x85, 0x1F, 0xA9, aud_start_hi, 0x85, 0x0F)
    a.emit(0xA9, 0xA0, 0x85, 0x04, 0xA9, nt_start_hi, 0x85, 0x0E)
    a.emit(0xA9, 0x00, 0x85, 0x07, 0xA9, 0x24, 0x85, 0x08)
    a.emit(0xA9, 0x40, 0x8D, 0x11, 0x40)
    a.emit(0xA9, 0x0F, 0x8D, 0x10, 0x40)
    a.emit(0xA9, 0x00, 0x8D, 0x12, 0x40)
    a.emit(0xA9, 0xFF, 0x8D, 0x13, 0x40)
    a.emit(0xA9, 0x10, 0x8D, 0x15, 0x40)  # Center $4011 PCM DAC at 32

    # Enable NMI ($2000=$88: BG=$0000, Sprites=$1000, NT=$2000) & BG rendering ($2001=$0A)
    a.emit(0xA9, 0x88, 0x8D, 0x00, 0x20, 0xA9, 0x0A, 0x8D, 0x01, 0x20)
    # Arm scanline IRQ every 2 scanlines ($C000=$01, $C001, $E001 -> 7,212 Hz) and CLI
    a.emit(0xA9, 0x01, 0x8D, 0x00, 0xC0, 0x8D, 0x01, 0xC0, 0x8D, 0x01, 0xE0, 0x58)
    a.label("LOOP"); a.abs_op(0x4C, "LOOP")

    # =========================================================================
    # NMI: Double-buffered 256x240 nametable/attribute/palette + CHR-ROM flip
    # =========================================================================
    a.label("NMI")
    a.emit(0x78, 0x48, 0x8A, 0x48, 0x98, 0x48)  # SEI + save A,X,Y

    # Switch PRG outer bank to Video NT ($0E) while preserving active CHR outer ($14)
    a.emit(0xA5, 0x0E, 0x05, 0x14, 0x8D, 0x00, 0x41)

    a.emit(0xA5, 0x06, 0xC9, 0x06, 0xD0, 0x03)
    a.abs_op(0x4C, "slice_attr_pal")

    # --- Slices 0..5: 160-byte unrolled nametable copy to HIDDEN nametable ---
    a.emit(0x2C, 0x02, 0x20, 0xA5, 0x08, 0x8D, 0x06, 0x20, 0xA5, 0x07, 0x8D, 0x06, 0x20)
    a.emit(0xA0, 0x00, 0xA2, SLICE_BYTES // 8)
    a.label("vcopy")
    for _ in range(8):
        a.emit(0xB1, 0x03, 0x8D, 0x07, 0x20, 0xC8)
    a.emit(0xCA); a.rel(0xD0, "vcopy")

    a.emit(0x18, 0xA5, 0x03, 0x69, SLICE_BYTES, 0x85, 0x03); a.rel(0x90, "avram"); a.emit(0xE6, 0x04)
    a.label("avram")
    a.emit(0x18, 0xA5, 0x07, 0x69, SLICE_BYTES, 0x85, 0x07); a.rel(0x90, "go_sdone"); a.emit(0xE6, 0x08)
    a.label("go_sdone")
    a.abs_op(0x4C, "slice_done")

    # --- Slice 6: 64B Hidden Attributes + 16B Palette + 10B CHR Descriptor + Atomic Flip ---
    a.label("slice_attr_pal")
    # Compute hidden attribute table high byte: $27 if disp_nt==0 (back=$2400), $23 if disp_nt==1 (back=$2000)
    a.emit(0x2C, 0x02, 0x20)
    a.emit(0xA5, 0x1E); a.rel(0xD0, "attr_nt0")
    a.emit(0xA9, 0x27); a.rel(0xD0, "set_attr_hi")  # Always taken (Z=0)
    a.label("attr_nt0")
    a.emit(0xA9, 0x23)
    a.label("set_attr_hi")
    a.emit(0x8D, 0x06, 0x20, 0xA9, 0xC0, 0x8D, 0x06, 0x20)

    a.emit(0xA0, 0x00, 0xA2, ATTR_BYTES // 8)
    a.label("acopy")
    for _ in range(8):
        a.emit(0xB1, 0x03, 0x8D, 0x07, 0x20, 0xC8)
    a.emit(0xCA); a.rel(0xD0, "acopy")

    a.emit(0x18, 0xA5, 0x03, 0x69, ATTR_BYTES, 0x85, 0x03); a.rel(0x90, "spal"); a.emit(0xE6, 0x04)
    a.label("spal")
    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20)
    a.emit(0xA0, 0x00, 0xA2, PAL_BYTES // 8)
    a.label("pcopy")
    for _ in range(8):
        a.emit(0xB1, 0x03, 0x8D, 0x07, 0x20, 0xC8)
    a.emit(0xCA); a.rel(0xD0, "pcopy")

    a.emit(0x18, 0xA5, 0x03, 0x69, PAL_BYTES, 0x85, 0x03); a.rel(0x90, "load_chr_desc"); a.emit(0xE6, 0x04)

    # Copy 10-byte CHR zone descriptor into ZP $14..$1D, then advance $03:$04 by 16 bytes
    a.label("load_chr_desc")
    a.emit(0xA0, 0x00)
    a.label("cdcopy")
    a.emit(0xB1, 0x03, 0x99, 0x14, 0x00, 0xC8, 0xC0, 0x0A); a.rel(0xD0, "cdcopy")
    a.emit(0x18, 0xA5, 0x03, 0x69, CHR_DESC_BYTES, 0x85, 0x03); a.rel(0x90, "flip_nt"); a.emit(0xE6, 0x04)

    # Atomic Double-Buffer Page Flip ($1E ^= 1)
    a.label("flip_nt")
    a.emit(0xA5, 0x1E, 0x49, 0x01, 0x85, 0x1E)

    # --- Restore Audio PRG outer + Active CHR outer, load Zone 0 CHR, set display NT & scroll ---
    a.label("slice_done")
    a.emit(0xA5, 0x0F, 0x05, 0x14, 0x8D, 0x00, 0x41)
    a.emit(0xA5, 0x15, 0x8D, 0x18, 0x20)
    a.emit(0xA5, 0x16, 0x8D, 0x16, 0x20)
    a.emit(0xA5, 0x17, 0x8D, 0x17, 0x20)

    a.emit(0x2C, 0x02, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20, 0x8D, 0x06, 0x20, 0x8D, 0x05, 0x20, 0x8D, 0x05, 0x20)
    a.emit(0x85, 0x10)  # Reset scanline-pair IRQ counter for top of frame
    a.emit(0xA9, 0x88, 0x05, 0x1E, 0x8D, 0x00, 0x20)  # $2000 = $88 | disp_nt

    a.emit(0xE6, 0x06, 0xA5, 0x06, 0xC9, VBLANKS_PER_VIDEO_FRAME, 0xF0, 0x03); a.abs_op(0x4C, "nmi_end")
    # Frame complete -> reset slice=0 and set next back-buffer VRAM pointer ($2400 if disp==0, $2000 if disp==1)
    a.emit(0xA9, 0x00, 0x85, 0x06, 0x85, 0x07)
    a.emit(0xA5, 0x1E); a.rel(0xD0, "back_is_2000")
    a.emit(0xA9, 0x24); a.rel(0xD0, "set_back_hi")
    a.label("back_is_2000")
    a.emit(0xA9, 0x20)
    a.label("set_back_hi")
    a.emit(0x85, 0x08)

    a.emit(0xE6, 0x09); a.rel(0xD0, "chk_end"); a.emit(0xE6, 0x0A)

    a.label("chk_end")
    a.emit(0xA5, 0x0A, 0xC9, nhi); a.rel(0xD0, "chk_vb")
    a.emit(0xA5, 0x09, 0xC9, nlo); a.rel(0xD0, "chk_vb")
    # Movie loop reset: reset frame counter, audio & video NT pointers/banks/blocks cleanly
    a.emit(0xA9, 0x00, 0x85, 0x09, 0x85, 0x0A, 0x85, 0x03, 0x85, 0x00, 0x85, 0x02, 0x85, 0x05)
    a.emit(0x8D, 0x07, 0x41, 0x8D, 0x08, 0x41)
    a.emit(0xA9, 0x00, 0x85, 0x00, 0x85, 0x01, 0x85, 0x1F, 0xA9, aud_start_hi, 0x85, 0x0F)
    a.emit(0xA9, 0xA0, 0x85, 0x04, 0xA9, nt_start_hi, 0x85, 0x0E)
    a.emit(0xA5, 0x0F, 0x05, 0x14, 0x8D, 0x00, 0x41)
    a.abs_op(0x4C, "nmi_end")

    a.label("chk_vb")
    # 7 frames * 1,056 B = 7,392 B ($1CE0) -> wraps at $A000 + $1CE0 = $BCE0
    a.emit(0xA5, 0x04, 0xC9, 0xBC); a.rel(0xD0, "nmi_end")
    a.emit(0xA5, 0x03, 0xC9, 0xE0); a.rel(0xD0, "nmi_end")
    a.emit(0xA9, 0x00, 0x85, 0x03, 0xA9, 0xA0, 0x85, 0x04)
    a.emit(0xE6, 0x05, 0xA5, 0x05, 0xC9, DATA_BANKS_PER_BLOCK); a.rel(0x90, "load_vb")
    a.emit(0xA9, 0x00, 0x85, 0x05)
    a.emit(0x18, 0xA5, 0x0E, 0x69, 0x10, 0x85, 0x0E)  # Next 2 MiB PRG outer block

    a.label("load_vb")
    a.emit(0xA5, 0x05, 0x8D, 0x08, 0x41)  # Direct VT02 $A000-$BFFF bank register

    a.label("nmi_end")
    # 16-bit fractional DMC chunk streamer: +$0453/NMI -> 59.20 frames per 4,081-byte chunk @ 33,144 Hz
    a.emit(0x18, 0xA5, 0x00, 0x69, 0x53, 0x85, 0x00)
    a.emit(0xA5, 0x01, 0x69, 0x04, 0x85, 0x01)
    a.rel(0x90, "dmc_done")
    a.emit(0xA5, 0x1F, 0x49, 0x01, 0x85, 0x1F)
    a.rel(0xD0, "dmc_hi_half")
    a.emit(0xE6, 0x02, 0xA5, 0x02, 0x8D, 0x07, 0x41)
    a.emit(0xA9, 0x00)
    a.rel(0xF0, "dmc_fire")
    a.label("dmc_hi_half")
    a.emit(0xA9, 0x40)
    a.label("dmc_fire")
    a.emit(0x8D, 0x12, 0x40)
    a.emit(0xA9, 0xFF, 0x8D, 0x13, 0x40)
    a.emit(0xA9, 0x00, 0x8D, 0x15, 0x40)
    a.emit(0xA9, 0x10, 0x8D, 0x15, 0x40)
    a.label("dmc_done")
    a.emit(0x8D, 0x00, 0xE0, 0xA9, 0x01, 0x8D, 0x00, 0xC0, 0x8D, 0x01, 0xC0, 0x8D, 0x01, 0xE0)
    a.emit(0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40)

    # =========================================================================
    # IRQ: Scanline 80 / 160 CHR-ROM Zone Splits (first, tight HBlank) + 7,212 Hz DPCM
    # =========================================================================
    a.label("IRQ")
    a.emit(0x48, 0x98, 0x48, 0x8D, 0x00, 0xE0, 0x8D, 0x01, 0xE0)

    # Check CHR zone split via MMC3 $8000/$8001 (never touches PPU $2006/$2007 mid-frame)
    a.emit(0xE6, 0x10, 0xA5, 0x10)
    a.emit(0xC9, 40); a.rel(0xD0, "chk_z2")
    a.emit(0xA9, 0x40, 0x8D, 0x00, 0x80, 0xA5, 0x19, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x41, 0x8D, 0x00, 0x80, 0xA5, 0x1A, 0x8D, 0x01, 0x80)
    a.abs_op(0x4C, "do_pcm")

    a.label("chk_z2")
    a.emit(0xC9, 80); a.rel(0xD0, "do_pcm")
    a.emit(0xA9, 0x40, 0x8D, 0x00, 0x80, 0xA5, 0x1C, 0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x41, 0x8D, 0x00, 0x80, 0xA5, 0x1D, 0x8D, 0x01, 0x80)

    a.label("do_pcm")
    a.label("irq_exit")
    a.emit(0x68, 0xA8, 0x68, 0x40)

    a.label("INIT_CHR_DESC")
    a.emit(*init_chr_desc[:10])

    code = a.finalize()
    assert len(code) <= 0x1FFA, f"Fixed bank overflow: {len(code)} bytes"
    bank = bytearray(BANK_SIZE)
    bank[0:len(code)] = code
    struct.pack_into("<H", bank, 0x1FFA, a.labels["NMI"])
    struct.pack_into("<H", bank, 0x1FFC, a.labels["RESET"])
    struct.pack_into("<H", bank, 0x1FFE, a.labels["IRQ"])
    return bytes(bank)


def build_rom(mp4_path, output_nes, zones=3, aspect="fit", dither=0.0, lock_bg_black=False):
    duration_sec = get_mp4_duration(mp4_path)
    layout = plan_onebus_32mb_layout(duration_sec, zones)
    print(
        f"MP4 duration: {duration_sec:.2f}s -> 32.0 MiB VT02+ OneBus (Mapper 256, --zones {zones}): "
        f"Audio blk {layout['audio_start']}..{layout['audio_start']+layout['audio_blocks']-1}, "
        f"NT blk {layout['nt_start']}..{layout['nt_start']+layout['nt_blocks']-1}, "
        f"CHR blk {layout['chr_start']}..{TOTAL_BLOCKS-1}"
    )

    pcm, frame_packets, chr_chunks, nf = encode_video_and_audio(
        mp4_path, layout, zones, aspect, dither, lock_bg_black
    )
    init_chr_desc = list(frame_packets[0][-CHR_DESC_BYTES:])
    fbank_bytes = build_fixed_bank_onebus(nf, layout, init_chr_desc, pcm)

    rom = bytearray(TOTAL_BLOCKS * BANKS_PER_BLOCK * BANK_SIZE)  # Exact 32 MiB

    # 1. Write PCM audio banks into Audio outer blocks
    total_audio_banks = layout["audio_blocks"] * DATA_BANKS_PER_BLOCK
    for ab in range(total_audio_banks):
        blk = layout["audio_start"] + (ab // DATA_BANKS_PER_BLOCK)
        slot = ab % DATA_BANKS_PER_BLOCK
        dst = (blk * BANKS_PER_BLOCK + slot) * BANK_SIZE
        rom[dst:dst + BANK_SIZE] = pcm[ab * BANK_SIZE:(ab + 1) * BANK_SIZE]

    # 2. Write Video Nametable + Attribute + Palette + CHR Descriptor packets
    for i, pkt in enumerate(frame_packets):
        vb = i // FRAMES_PER_BANK
        fslot = i % FRAMES_PER_BANK
        blk = layout["nt_start"] + (vb // DATA_BANKS_PER_BLOCK)
        bslot = vb % DATA_BANKS_PER_BLOCK
        dst = (blk * BANKS_PER_BLOCK + bslot) * BANK_SIZE + fslot * FRAME_BYTES
        rom[dst:dst + FRAME_BYTES] = pkt

    # 3. Write per-frame bespoke CHR-ROM tiles into CHR outer blocks (0..2040 KiB per block)
    for chr_blk, base_1k, cdata in chr_chunks:
        dst = (chr_blk * BANKS_PER_BLOCK * BANK_SIZE) + (base_1k * 1024)
        rom[dst:dst + len(cdata)] = cdata

    # 4. Mirror fixed 6502 code bank into slot 255 ($FF) of EVERY 2 MiB block
    #    PLUS slot 63 ($3F) of Block 0 for universal power-on boot safety ($410B=0 or 7)
    rom[63 * BANK_SIZE:64 * BANK_SIZE] = fbank_bytes
    for blk in range(TOTAL_BLOCKS):
        dst = (blk * BANKS_PER_BLOCK + 255) * BANK_SIZE
        rom[dst:dst + BANK_SIZE] = fbank_bytes

    # NES 2.0 Header: Mapper 256 (Submapper 0), 32 MiB PRG-ROM, 0 CHR-ROM (OneBus), VT02 ($06)
    hdr = bytearray(16)
    hdr[0:4] = b"NES\x1a"
    prg_16k_units = TOTAL_BLOCKS * 128  # 16 * 128 = 2,048 (0x800) = 32 MiB
    hdr[4] = prg_16k_units & 0xFF       # 0x00
    hdr[5] = 0x00                       # 0 CHR-ROM (OneBus unified space)
    hdr[6] = ((256 & 0x0F) << 4) | 0x01 # Mapper low=0, Vertical mirroring=1
    hdr[7] = (256 & 0xF0) | 0x08 # NES 2.0 ID + Extended Console Type (3)
    hdr[8] = (256 >> 8) & 0x0F          # Mapper high=1 (256), Submapper=0
    hdr[9] = (prg_16k_units >> 8) & 0x0F# PRG MSB=8 (32 MiB)
    hdr[11] = 0x00                      # No CHR-RAM
    hdr[13] = 0x00                      # Extended Console Type $06 = V.R. Technology VT02

    with open(output_nes, "wb") as f:
        f.write(hdr)
        f.write(rom)
    print(
        f"Compiled {output_nes} ({os.path.getsize(output_nes) // 1024} KB) -> "
        f"{nf} frames ({nf / VIDEO_FPS:.2f}s) 256x240 OneBus Mapper 256 "
        f"({768 if zones == 3 else 256} fresh tiles/frame) @ {VIDEO_FPS:.2f} FPS + {SAMPLE_RATE} Hz DPCM"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert MP4 to 32 MiB VT02+ OneBus (Mapper 256) NES ROM with per-frame CHR-ROM")
    ap.add_argument("input_mp4")
    ap.add_argument("output_nes")
    ap.add_argument("--zones", type=int, choices=[1, 3], default=3, help="3 = 768 fresh tiles/frame (up to ~4m17s), 1 = 256 fresh tiles/frame (up to ~11m48s)")
    ap.add_argument("--aspect", choices=["fit", "crop"], default="fit", help="fit = black letterbox, crop = full-bleed 4:3")
    ap.add_argument("--dither", type=float, default=0.0, help="Raw RGB Bayer dither amplitude (0=clean cel, 20=output_d20, 36=output_d36)")
    ap.add_argument("--lock-black", action="store_true", help="Lock universal BG ($3F00) to $0F black instead of auto-selecting by block coverage")
    args = ap.parse_args()
    build_rom(args.input_mp4, args.output_nes, zones=args.zones, aspect=args.aspect, dither=args.dither, lock_bg_black=args.lock_black)

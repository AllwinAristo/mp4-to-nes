#!/usr/bin/env python3
"""
mp4_to_nes.py — Full 2m 10s+ Video (.mp4/.gif/.mkv) + 7-bit Raw PCM ($4011) NES ROM compiler.
Strict 3-color palette: Black ($0F), Bright Red ($16), and Pure White ($30) only.
  - Video: 192x96 (24x12 tiles) centered cinema box @ 5.4635 FPS (locked to 11 NTSC VBlanks)
           Up to 756 frames = 138.4 seconds (2m 18s)
  - Audio: 2,043 Hz 7-bit raw PCM ($4011) @ 34 IRQs/frame (1 IRQ every 7 scanlines)
           Up to 294,912 samples = 144.3 seconds (2m 24s)
"""

import argparse
import os
import struct
import subprocess
import tempfile
import wave

NTSC_FPS = 60.098814
VBLANKS_PER_VIDEO_FRAME = 11
VIDEO_FPS = NTSC_FPS / VBLANKS_PER_VIDEO_FRAME   # 5.463529 FPS
IRQS_PER_FRAME = 34                               # 240 visible scanlines / 7 scanlines per IRQ
SAMPLE_RATE = round(NTSC_FPS * IRQS_PER_FRAME)    # 2,043 Hz exact hardware rate

AUDIO_BANKS = 36           # Banks 0..35  (294,912 B @ 2,043 Hz = 144.35s = 2m 24s)
VIDEO_BANKS = 27           # Banks 36..62 (756 frames @ 5.4635 FPS = 138.37s = 2m 18s)
BANK_SIZE = 8192
FRAME_W = 192              # 24 tiles wide (cols 4..27)
FRAME_H = 96               # 12 tiles tall (rows 9..20)
FRAME_BYTES = 288          # 24 * 12 = 288 tiles per frame (3 slices of 96 bytes)
SLICE_BYTES = 96           # 4 rows * 24 cols = 96 bytes per VBlank upload
FRAMES_PER_BANK = BANK_SIZE // FRAME_BYTES        # 28 frames per 8 KB bank
MAX_VIDEO_FRAMES = VIDEO_BANKS * FRAMES_PER_BANK  # 756 frames (138.37 seconds)
MAX_AUDIO_BYTES = AUDIO_BANKS * BANK_SIZE         # 294,912 bytes (144.35 seconds)


def build_256_tile_dictionary():
    """
    Generates 256 8x8 2-bit tiles using ONLY 3 color indices:
      0 = Black ($0F), 1 = Bright Red ($16), 2 = Pure White ($30)
    """
    bayer4 = [
        [0,  8,  2, 10],
        [12, 4, 14,  6],
        [3, 11,  1,  9],
        [15, 7, 13,  5],
    ]
    patterns = []
    colors = (0, 1, 2)  # 0=Black, 1=Bright Red, 2=White

    # 1. Pure solid tiles + 2-color Bayer dither ramps (Black<->White, Black<->Red, Red<->White)
    for c_a, c_b in ((0, 2), (0, 1), (1, 2)):
        for lvl in range(9):  # 0/8 .. 8/8 mix
            frac = lvl / 8.0
            tile = []
            for y in range(8):
                for x in range(8):
                    thresh = (bayer4[y & 3][x & 3] + 0.5) / 16.0
                    tile.append(c_b if frac > thresh else c_a)
            patterns.append(tile)

    # 2. Horizontal split tiles across (0=Black, 1=Bright Red, 2=White) -> 6 * 7 = 42 tiles
    for a in colors:
        for b in colors:
            if a == b:
                continue
            for split in (1, 2, 3, 4, 5, 6, 7):
                patterns.append([a if y < split else b for y in range(8) for x in range(8)])

    # 3. Vertical split tiles across (0=Black, 1=Bright Red, 2=White) -> 6 * 7 = 42 tiles
    for a in colors:
        for b in colors:
            if a == b:
                continue
            for split in (1, 2, 3, 4, 5, 6, 7):
                patterns.append([a if x < split else b for y in range(8) for x in range(8)])

    # 4. Diagonal slash & backslash edges across (0=Black, 1=Bright Red, 2=White) -> 6 * 12 = 72 tiles
    for a in colors:
        for b in colors:
            if a == b:
                continue
            for bias in (-4, -2, 0, 2, 4, 6):
                patterns.append([a if (x + y) < (7 + bias) else b for y in range(8) for x in range(8)])
                patterns.append([a if (x - y) < bias else b for y in range(8) for x in range(8)])

    # 5. Corner/quadrant blocks for sharp anime/vector line art
    for a in colors:
        for b in colors:
            if a == b:
                continue
            patterns.append([a if (x < 4 and y < 4) else b for y in range(8) for x in range(8)])
            patterns.append([a if (x >= 4 and y < 4) else b for y in range(8) for x in range(8)])
            patterns.append([a if (x < 4 and y >= 4) else b for y in range(8) for x in range(8)])
            patterns.append([a if (x >= 4 and y >= 4) else b for y in range(8) for x in range(8)])

    # Deduplicate while preserving order and cap at 256 tiles
    seen = set()
    unique_patterns = []
    for p in patterns:
        t = tuple(p)
        if t not in seen:
            seen.add(t)
            unique_patterns.append(p)
        if len(unique_patterns) == 256:
            break

    while len(unique_patterns) < 256:
        unique_patterns.append([0] * 64)

    chr_rom = bytearray(8192)
    for idx, pat in enumerate(unique_patterns):
        base = idx * 16
        for y in range(8):
            p0 = 0
            p1 = 0
            for x in range(8):
                v = pat[y * 8 + x]
                bit = 7 - x
                if v & 1:
                    p0 |= (1 << bit)
                if v & 2:
                    p1 |= (1 << bit)
            chr_rom[base + y] = p0
            chr_rom[base + 8 + y] = p1

    return bytes(chr_rom), unique_patterns


def extract_video_and_audio(mp4_path, tile_patterns):
    """Decodes RGB24 video strictly into Black (0), Bright Red (1), and Pure White (2) + 2,043 Hz PCM."""
    if not os.path.exists(mp4_path):
        raise FileNotFoundError(f"Video file not found: '{mp4_path}'")

    # Map palette index (0=Black, 1=Bright Red, 2=White) to perceptual RGB weights for accurate tile matching
    PAL_RGB = (
        (0.0, 0.0, 0.0),      # 0: Black ($0F)
        (220.0, 20.0, 20.0),  # 1: Bright Red ($16)
        (255.0, 255.0, 255.0) # 2: Pure White ($30)
    )

    def block16_rgb(pat):
        vec = []
        for by in range(0, 8, 2):
            for bx in range(0, 8, 2):
                r_sum = g_sum = b_sum = 0.0
                for dy in (0, 1):
                    for dx in (0, 1):
                        pr, pg, pb = PAL_RGB[pat[(by + dy) * 8 + (bx + dx)]]
                        r_sum += pr
                        g_sum += pg
                        b_sum += pb
                vec.append((r_sum, g_sum, b_sum))
        return tuple(vec)

    dict_vecs = [block16_rgb(p) for p in tile_patterns]
    match_cache = {}
    bayer4 = [
        [0,  8,  2, 10],
        [12, 4, 14,  6],
        [3, 11,  1,  9],
        [15, 7, 13,  5],
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_vid = os.path.join(tmpdir, "video.rgb")
        raw_wav = os.path.join(tmpdir, "audio.wav")

        print(f"Extracting {FRAME_W}x{FRAME_H} @ {VIDEO_FPS:.4f} FPS RGB video stream...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", mp4_path,
                "-an", "-r", f"{VIDEO_FPS:.6f}",
                "-vf", f"scale={FRAME_W}:{FRAME_H}:flags=bicubic,eq=contrast=1.35:saturation=1.5",
                "-frames:v", str(MAX_VIDEO_FRAMES),
                "-pix_fmt", "rgb24",
                "-f", "rawvideo", raw_vid,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        print(f"Extracting {SAMPLE_RATE} Hz 7-bit PCM audio stream...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", mp4_path,
                "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-af", "highpass=f=110,acompressor=threshold=-18dB:ratio=6:attack=2:release=45:makeup=5dB,alimiter=limit=0.96",
                "-c:a", "pcm_s16le", raw_wav,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        with open(raw_vid, "rb") as vf:
            vid_bytes = vf.read()

        with wave.open(raw_wav, "rb") as wf:
            aud_raw = wf.readframes(wf.getnframes())
            aud_ints = struct.unpack(f"<{len(aud_raw)//2}h", aud_raw)

    bytes_per_frame = FRAME_W * FRAME_H * 3
    num_frames = min(len(vid_bytes) // bytes_per_frame, MAX_VIDEO_FRAMES)
    if num_frames == 0:
        raise RuntimeError("No video frames decoded from input file.")

    target_audio_samples = min(
        len(aud_ints),
        int(round(num_frames * IRQS_PER_FRAME * VBLANKS_PER_VIDEO_FRAME)),
        MAX_AUDIO_BYTES,
    )
    pcm = bytearray([32] * MAX_AUDIO_BYTES)
    for i in range(target_audio_samples):
        s = aud_ints[i] / 32768.0
        if abs(s) < 0.025:
            s = 0.0
        val = int(round((s * 0.96 + 1.0) * 31.5))
        pcm[i] = max(0, min(63, val))

    print(f"Encoding {num_frames} strict Black/Bright-Red/White NES frames ({num_frames / VIDEO_FPS:.2f}s / {num_frames / VIDEO_FPS / 60:.2f} min)...")
    encoded_frames = []
    px_per_frame = FRAME_W * FRAME_H

    for f in range(num_frames):
        f_off = f * bytes_per_frame
        quantized = bytearray(px_per_frame)
        for y in range(FRAME_H):
            row_off = f_off + y * FRAME_W * 3
            q_row = y * FRAME_W
            brow = bayer4[y & 3]
            for x in range(FRAME_W):
                p = row_off + x * 3
                r = vid_bytes[p]
                g = vid_bytes[p + 1]
                b = vid_bytes[p + 2]
                thresh = (brow[x & 3] + 0.5) / 16.0

                redness = r - max(g, b)
                luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0

                if redness > 42:
                    # Red pixel -> dither cleanly between Black (0) and Bright Red (1)
                    quantized[q_row + x] = 1 if (r / 255.0) > (0.22 + thresh * 0.35) else 0
                else:
                    # Neutral / B&W pixel -> dither strictly between Black (0) and Pure White (2)
                    quantized[q_row + x] = 2 if luma > (0.20 + thresh * 0.60) else 0

        tilemap = bytearray(FRAME_BYTES)
        t_idx = 0
        for ty in range(0, FRAME_H, 8):
            for tx in range(0, FRAME_W, 8):
                # Quick solid-tile fast path
                first = quantized[ty * FRAME_W + tx]
                is_solid = True
                vec = []
                for by in range(0, 8, 2):
                    r0 = (ty + by) * FRAME_W + tx
                    r1 = (ty + by + 1) * FRAME_W + tx
                    for bx in range(0, 8, 2):
                        c0 = quantized[r0 + bx]
                        c1 = quantized[r0 + bx + 1]
                        c2 = quantized[r1 + bx]
                        c3 = quantized[r1 + bx + 1]
                        if c0 != first or c1 != first or c2 != first or c3 != first:
                            is_solid = False
                        p0, p1, p2, p3 = PAL_RGB[c0], PAL_RGB[c1], PAL_RGB[c2], PAL_RGB[c3]
                        vec.append((
                            p0[0] + p1[0] + p2[0] + p3[0],
                            p0[1] + p1[1] + p2[1] + p3[1],
                            p0[2] + p1[2] + p2[2] + p3[2],
                        ))
                sig = tuple(vec)
                best_tile = match_cache.get(sig)
                if best_tile is None:
                    best_dist = 10**12
                    best_tile = 0
                    for idx, dvec in enumerate(dict_vecs):
                        dist = 0.0
                        for (ar, ag, ab), (br, bg, bb) in zip(sig, dvec):
                            dr = ar - br
                            dg = ag - bg
                            db = ab - bb
                            dist += dr * dr + dg * dg + db * db
                        if dist < best_dist:
                            best_dist = dist
                            best_tile = idx
                            if dist == 0.0:
                                break
                    match_cache[sig] = best_tile
                tilemap[t_idx] = best_tile
                t_idx += 1
        encoded_frames.append(bytes(tilemap))

    video_rom = bytearray(VIDEO_BANKS * BANK_SIZE)
    for i, fmap in enumerate(encoded_frames):
        bank_idx = i // FRAMES_PER_BANK
        slot_idx = i % FRAMES_PER_BANK
        off = bank_idx * BANK_SIZE + slot_idx * FRAME_BYTES
        video_rom[off : off + FRAME_BYTES] = fmap

    return bytes(pcm), bytes(video_rom), num_frames


class Mini6502:
    """Minimal 6502 assembler with label resolution."""

    def __init__(self, org=0xE000):
        self.org = org
        self.buf = bytearray()
        self.labels = {}
        self.fixups = []

    def pc(self):
        return self.org + len(self.buf)

    def label(self, name):
        self.labels[name] = self.pc()

    def emit(self, *bs):
        self.buf.extend(bs)

    def rel(self, opcode, target):
        self.emit(opcode, 0x00)
        self.fixups.append((len(self.buf) - 1, target, "rel"))

    def abs_op(self, opcode, target):
        self.emit(opcode, 0x00, 0x00)
        self.fixups.append((len(self.buf) - 2, target, "abs"))

    def finalize(self):
        for off, name, mode in self.fixups:
            addr = self.labels[name]
            if mode == "rel":
                diff = addr - (self.org + off + 1)
                assert -128 <= diff <= 127, f"Branch '{name}' out of range: {diff}"
                self.buf[off] = diff & 0xFF
            elif mode == "abs":
                self.buf[off] = addr & 0xFF
                self.buf[off + 1] = (addr >> 8) & 0xFF
        return bytes(self.buf)

def build_fixed_bank(num_video_frames):
    """Assembles the 8 KB fixed PRG bank ($E000-$FFFF) with Black ($0F), Bright Red ($16), White ($30) palette."""
    a = Mini6502(0xE000)
    num_lo = num_video_frames & 0xFF
    num_hi = (num_video_frames >> 8) & 0xFF

    # ==================== RESET ($E000) ====================
    a.label("RESET")
    a.emit(0x78)
    a.emit(0xD8)
    a.emit(0xA2, 0x40)
    a.emit(0x8E, 0x17, 0x40)
    a.emit(0xA2, 0xFF)
    a.emit(0x9A)
    a.emit(0xE8)
    a.emit(0x8E, 0x00, 0x20)
    a.emit(0x8E, 0x01, 0x20)
    a.emit(0x8E, 0x10, 0x40)
    a.emit(0x8E, 0x15, 0x40)

    a.label("vb1")
    a.emit(0x2C, 0x02, 0x20)
    a.rel(0x10, "vb1")
    a.label("vb2")
    a.emit(0x2C, 0x02, 0x20)
    a.rel(0x10, "vb2")

    a.emit(0xA9, 0x00)
    a.emit(0xAA)
    a.label("clr_zp")
    a.emit(0x95, 0x00)
    a.emit(0xE8)
    a.rel(0xD0, "clr_zp")

    for reg, val in [(0, 0), (1, 2), (2, 4), (3, 5), (4, 6), (5, 7)]:
        a.emit(0xA9, reg)
        a.emit(0x8D, 0x00, 0x80)
        a.emit(0xA9, val)
        a.emit(0x8D, 0x01, 0x80)

    a.emit(0xA9, 0x07)
    a.emit(0x8D, 0x00, 0x80)
    a.emit(0xA9, AUDIO_BANKS)
    a.emit(0x8D, 0x01, 0x80)

    a.emit(0xA9, 0x06)
    a.emit(0x8D, 0x00, 0x80)
    a.emit(0xA9, 0x00)
    a.emit(0x8D, 0x01, 0x80)
    a.emit(0x8D, 0x00, 0xA0)

    a.emit(0x2C, 0x02, 0x20)
    a.emit(0xA9, 0x3F)
    a.emit(0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x00)
    a.emit(0x8D, 0x06, 0x20)
    a.emit(0xA2, 0x00)
    a.label("load_pal")
    a.abs_op(0xBD, "PALETTE")
    a.emit(0x8D, 0x07, 0x20)
    a.emit(0xE8)
    a.emit(0xE0, 0x20)
    a.rel(0xD0, "load_pal")

    a.emit(0x2C, 0x02, 0x20)
    a.emit(0xA9, 0x20)
    a.emit(0x8D, 0x06, 0x20)
    a.emit(0xA9, 0x00)
    a.emit(0x8D, 0x06, 0x20)
    a.emit(0xA2, 0x04)
    a.emit(0xA0, 0x00)
    a.label("clr_nt")
    a.emit(0x8D, 0x07, 0x20)
    a.emit(0xC8)
    a.rel(0xD0, "clr_nt")
    a.emit(0xCA)
    a.rel(0xD0, "clr_nt")

    a.emit(0xA9, 0x80)
    a.emit(0x85, 0x01)
    a.emit(0xA9, 0xA0)
    a.emit(0x85, 0x04)
    a.emit(0xA9, AUDIO_BANKS)
    a.emit(0x85, 0x05)
    a.emit(0xA9, 0x20)
    a.emit(0x8D, 0x11, 0x40)

    a.emit(0xA9, 0x80)
    a.emit(0x8D, 0x00, 0x20)
    a.emit(0xA9, 0x0A)
    a.emit(0x8D, 0x01, 0x20)

    a.emit(0xA9, 0x06)
    a.emit(0x8D, 0x00, 0xC0)
    a.emit(0x8D, 0x01, 0xC0)
    a.emit(0x8D, 0x01, 0xE0)
    a.emit(0x58)

    a.label("LOOP")
    a.abs_op(0x4C, "LOOP")

# ==================== NMI ====================
    a.label("NMI")
    a.emit(0x48)
    a.emit(0x8A)
    a.emit(0x48)
    a.emit(0x98)
    a.emit(0x48)

    a.emit(0xA5, 0x06)
    a.emit(0xC9, 0x03)
    a.rel(0x90, "do_upload")
    a.abs_op(0x4C, "skip_upload")

    a.label("do_upload")
    a.emit(0xAA)
    a.abs_op(0xBD, "SLICE_VRAM_HI")
    a.emit(0x85, 0x08)
    a.abs_op(0xBD, "SLICE_VRAM_LO")
    a.emit(0x85, 0x07)

    a.emit(0xA0, 0x00)
    a.emit(0xA2, 0x04)
    a.label("row_loop")
    a.emit(0x2C, 0x02, 0x20)
    a.emit(0xA5, 0x08)
    a.emit(0x8D, 0x06, 0x20)
    a.emit(0xA5, 0x07)
    a.emit(0x8D, 0x06, 0x20)

    for _ in range(24):
        a.emit(0xB1, 0x03)
        a.emit(0x8D, 0x07, 0x20)
        a.emit(0xC8)

    a.emit(0x18)
    a.emit(0xA5, 0x07)
    a.emit(0x69, 0x20)
    a.emit(0x85, 0x07)
    a.rel(0x90, "next_row")
    a.emit(0xE6, 0x08)
    a.label("next_row")
    a.emit(0xCA)
    a.rel(0xF0, "row_done")
    a.abs_op(0x4C, "row_loop")
    a.label("row_done")

    a.emit(0x2C, 0x02, 0x20)
    a.emit(0xA9, 0x00)
    a.emit(0x8D, 0x05, 0x20)
    a.emit(0x8D, 0x05, 0x20)

    a.emit(0x18)
    a.emit(0xA5, 0x03)
    a.emit(0x69, SLICE_BYTES)
    a.emit(0x85, 0x03)
    a.rel(0x90, "skip_upload")
    a.emit(0xE6, 0x04)

    a.label("skip_upload")
    a.emit(0xE6, 0x06)
    a.emit(0xA5, 0x06)
    a.emit(0xC9, VBLANKS_PER_VIDEO_FRAME)
    a.rel(0xF0, "frame_tick")
    a.abs_op(0x4C, "nmi_irq_arm")

    a.label("frame_tick")
    a.emit(0xA9, 0x00)
    a.emit(0x85, 0x06)

    a.emit(0xE6, 0x09)
    a.rel(0xD0, "chk_movie_end")
    a.emit(0xE6, 0x0A)

    a.label("chk_movie_end")
    a.emit(0xA5, 0x0A)
    a.emit(0xC9, num_hi)
    a.rel(0xD0, "chk_vbank")
    a.emit(0xA5, 0x09)
    a.emit(0xC9, num_lo)
    a.rel(0xD0, "chk_vbank")

    a.emit(0x78)
    a.emit(0xA9, 0x00)
    a.emit(0x85, 0x09)
    a.emit(0x85, 0x0A)
    a.emit(0x85, 0x03)
    a.emit(0x85, 0x00)
    a.emit(0x85, 0x02)
    a.emit(0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x80)
    a.emit(0x85, 0x01)
    a.emit(0xA9, 0xA0)
    a.emit(0x85, 0x04)
    a.emit(0xA9, AUDIO_BANKS)
    a.emit(0x85, 0x05)
    a.emit(0x58)
    a.abs_op(0x4C, "load_vbank")

    a.label("chk_vbank")
    a.emit(0xA5, 0x04)
    a.emit(0xC9, 0xBF)
    a.rel(0xD0, "nmi_irq_arm")
    a.emit(0xA5, 0x03)
    a.emit(0xC9, 0x80)
    a.rel(0xD0, "nmi_irq_arm")

    a.emit(0xA9, 0x00)
    a.emit(0x85, 0x03)
    a.emit(0xA9, 0xA0)
    a.emit(0x85, 0x04)
    a.emit(0xE6, 0x05)

    a.label("load_vbank")
    a.emit(0x78)
    a.emit(0xA9, 0x07)
    a.emit(0x8D, 0x00, 0x80)
    a.emit(0xA5, 0x05)
    a.emit(0x8D, 0x01, 0x80)
    a.emit(0xA9, 0x06)
    a.emit(0x8D, 0x00, 0x80)
    a.emit(0x58)

    a.label("nmi_irq_arm")
    a.emit(0x8D, 0x00, 0xE0)
    a.emit(0xA9, 0x06)
    a.emit(0x8D, 0x00, 0xC0)
    a.emit(0x8D, 0x01, 0xC0)
    a.emit(0x8D, 0x01, 0xE0)

    a.emit(0x68)
    a.emit(0xA8)
    a.emit(0x68)
    a.emit(0xAA)
    a.emit(0x68)
    a.emit(0x40)

    # ==================== MMC3 SCANLINE IRQ ====================
    a.label("IRQ")
    a.emit(0x48)
    a.emit(0x98)
    a.emit(0x48)

    a.emit(0x8D, 0x00, 0xE0)
    a.emit(0x8D, 0x01, 0xE0)

    a.emit(0xA0, 0x00)
    a.emit(0xB1, 0x00)
    a.emit(0x8D, 0x11, 0x40)

    a.emit(0xE6, 0x00)
    a.rel(0xD0, "irq_done")
    a.emit(0xE6, 0x01)
    a.emit(0xA5, 0x01)
    a.emit(0xC9, 0xA0)
    a.rel(0xD0, "irq_done")

    a.emit(0xA9, 0x80)
    a.emit(0x85, 0x01)
    a.emit(0xE6, 0x02)
    a.emit(0xA5, 0x02)
    a.emit(0xC9, AUDIO_BANKS)
    a.rel(0x90, "swap_abank")
    a.emit(0xA9, 0x00)
    a.emit(0x85, 0x02)

    a.label("swap_abank")
    a.emit(0x8D, 0x01, 0x80)

    a.label("irq_done")
    a.emit(0x68)
    a.emit(0xA8)
    a.emit(0x68)
    a.emit(0x40)

    # ==================== TABLES & STRICT 3-COLOR PALETTE ====================
    a.label("SLICE_VRAM_HI")
    a.emit(0x21, 0x21, 0x22)
    a.label("SLICE_VRAM_LO")
    a.emit(0x24, 0xA4, 0x24)

    a.label("PALETTE")
    a.emit(
        0x0F, 0x16, 0x30, 0x0F,     # 0 = Black ($0F), 1 = Bright Red ($16), 2 = Pure White ($30)
        0x0F, 0x16, 0x30, 0x0F,
        0x0F, 0x16, 0x30, 0x0F,
        0x0F, 0x16, 0x30, 0x0F,
        0x0F, 0x16, 0x30, 0x0F,
        0x0F, 0x16, 0x30, 0x0F,
        0x0F, 0x16, 0x30, 0x0F,
        0x0F, 0x16, 0x30, 0x0F,
    )

    code = a.finalize()
    bank = bytearray(BANK_SIZE)
    bank[0 : len(code)] = code
    struct.pack_into("<H", bank, 0x1FFA, a.labels["NMI"])
    struct.pack_into("<H", bank, 0x1FFC, a.labels["RESET"])
    struct.pack_into("<H", bank, 0x1FFE, a.labels["IRQ"])
    return bytes(bank)


def compile_mp4_to_nes(mp4_path, output_nes):
    chr_rom, tile_patterns = build_256_tile_dictionary()
    pcm_rom, video_rom, num_frames = extract_video_and_audio(mp4_path, tile_patterns)
    fixed_bank = build_fixed_bank(num_frames)

    header = bytearray(16)
    header[0:4] = b"NES\x1a"
    header[4] = 32
    header[5] = 1
    header[6] = 0x41
    header[7] = 0x00

    with open(output_nes, "wb") as f:
        f.write(header)
        f.write(pcm_rom)
        f.write(video_rom)
        f.write(fixed_bank)
        f.write(chr_rom)

    print(f"Successfully compiled '{output_nes}' ({os.path.getsize(output_nes) // 1024} KB) -> {num_frames} frames ({num_frames / VIDEO_FPS:.2f}s / {num_frames / VIDEO_FPS / 60:.2f} min) in Black/Bright-Red/White.")


def main():
    parser = argparse.ArgumentParser(
        description="Convert an MP4 video (up to 2m 18s) into a strict Black/Bright-Red/White 512 KB MMC3 .nes ROM."
    )
    parser.add_argument("input", help="Input video file (.mp4, .gif, .mkv, .webm)")
    parser.add_argument("output", help="Output .nes ROM path")
    args = parser.parse_args()
    compile_mp4_to_nes(args.input, args.output)


if __name__ == "__main__":
    main()

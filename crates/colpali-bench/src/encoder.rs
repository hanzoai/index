// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Deterministic stand-in pixel-patch encoder emitting native `D=128` L2-normalized vectors.
//!
//! IMPORTANT LIMITATION: This encoder extracts real pixel-level color, variance, edge/gradient,
//! spatial position, and luminance descriptors directly from rendered page images. It is NOT a
//! vision-language model (`ColQwen2` / `ColPali`) and therefore cannot perform open-vocabulary
//! semantic matching between arbitrary text tokens and rendered glyphs — a deliberate, honestly
//! measured limitation demonstrated in `text_query_to_pixel_negative_control`.

use crate::types::{fnv1a64, PATCH_DIM};

const GRID: usize = 8; // 8x8 spatial patches per page -> 64 patches/page

fn l2_normalize(v: &mut [f32; PATCH_DIM]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn pixel_rgb(pixels: &[u8], w: usize, x: usize, y: usize) -> (f32, f32, f32) {
    let idx = (y * w + x) * 3;
    (pixels[idx] as f32 / 255.0, pixels[idx + 1] as f32 / 255.0, pixels[idx + 2] as f32 / 255.0)
}

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// Encodes actual rendered RGB page pixels into `64` (`8x8`) `D=128` multi-vector patch
/// embeddings paired with each patch's pixel variance (for salient-patch query selection).
pub fn encode_page_patches_with_salience(
    w: usize,
    h: usize,
    rgb: &[u8],
) -> Vec<([f32; PATCH_DIM], f32)> {
    let pw = (w / GRID).max(1);
    let ph = (h / GRID).max(1);
    let mut out = Vec::with_capacity(GRID * GRID);

    for gy in 0..GRID {
        for gx in 0..GRID {
            let x0 = gx * pw;
            let y0 = gy * ph;
            let x1 = ((gx + 1) * pw).min(w);
            let y1 = ((gy + 1) * ph).min(h);

            let mut v = [0.0f32; PATCH_DIM];
            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_l = 0.0f32;
            let mut sum_l2 = 0.0f32;
            let mut grad_x = 0.0f32;
            let mut grad_y = 0.0f32;
            let mut dark_frac = 0.0f32;
            let mut sat_sum = 0.0f32;
            let mut count = 0.0f32;

            // 16 raw pixel RGB samples (4x4 patch = 48 dims starting at offset 0)
            let mut raw_idx = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (r, g, b) = pixel_rgb(rgb, w, x, y);
                    let l = luma(r, g, b);
                    let maxc = r.max(g).max(b);
                    let minc = r.min(g).min(b);
                    let sat = maxc - minc;
                    // Center around neutral white background so blank margins contribute less norm
                    if raw_idx + 2 < 48 {
                        v[raw_idx] = (r - 0.90) * 1.4;
                        v[raw_idx + 1] = (g - 0.90) * 1.4;
                        v[raw_idx + 2] = (b - 0.90) * 1.4;
                        raw_idx += 3;
                    }
                    sum_r += r;
                    sum_g += g;
                    sum_b += b;
                    sum_l += l;
                    sum_l2 += l * l;
                    sat_sum += sat;
                    if l < 0.72 {
                        dark_frac += 1.0;
                    }
                    if x + 1 < x1 {
                        let (nr, ng, nb) = pixel_rgb(rgb, w, x + 1, y);
                        grad_x += (luma(nr, ng, nb) - l).abs();
                    }
                    if y + 1 < y1 {
                        let (nr, ng, nb) = pixel_rgb(rgb, w, x, y + 1);
                        grad_y += (luma(nr, ng, nb) - l).abs();
                    }
                    count += 1.0;
                }
            }

            let inv_c = if count > 0.0 { 1.0 / count } else { 1.0 };
            let mr = sum_r * inv_c;
            let mg = sum_g * inv_c;
            let mb = sum_b * inv_c;
            let ml = sum_l * inv_c;
            let var_l = (sum_l2 * inv_c - ml * ml).max(0.0);
            let mean_sat = sat_sum * inv_c;
            let gx_norm = grad_x * inv_c;
            let gy_norm = grad_y * inv_c;
            let dark_ratio = dark_frac * inv_c;

            // Color contrast & chroma descriptors (dims 48..64)
            v[48] = (mr - 0.90) * 2.5;
            v[49] = (mg - 0.90) * 2.5;
            v[50] = (mb - 0.90) * 2.5;
            v[51] = (mr - mg) * 4.0;
            v[52] = (mg - mb) * 4.0;
            v[53] = (mb - mr) * 4.0;
            v[54] = mean_sat * 3.5;
            v[55] = var_l.sqrt() * 3.0;
            v[56] = gx_norm * 4.0;
            v[57] = gy_norm * 4.0;
            v[58] = (gx_norm - gy_norm) * 4.0;
            v[59] = dark_ratio * 2.0;
            v[60] = (ml - 0.85) * 2.2;
            v[61] = (mr * 2.0 - mg - mb) * 2.5;
            v[62] = (mg * 2.0 - mr - mb) * 2.5;
            v[63] = (mb * 2.0 - mr - mg) * 2.5;

            // Explicit spatial grid one-hot / smooth neighborhood encoding (dims 64..96)
            let row_slot = 64 + gy;
            let col_slot = 72 + gx;
            v[row_slot] = 0.65;
            v[col_slot] = 0.65;
            if gy > 0 {
                v[64 + gy - 1] = 0.20;
            }
            if gy + 1 < GRID {
                v[64 + gy + 1] = 0.20;
            }
            if gx > 0 {
                v[72 + gx - 1] = 0.20;
            }
            if gx + 1 < GRID {
                v[72 + gx + 1] = 0.20;
            }

            // Sinusoidal 2D positional features (dims 80..96)
            let fx = (gx as f32 + 0.5) / GRID as f32;
            let fy = (gy as f32 + 0.5) / GRID as f32;
            for k in 0..4 {
                let freq = (k + 1) as f32 * std::f32::consts::PI;
                v[80 + k * 4] = (fx * freq).sin() * 0.35;
                v[81 + k * 4] = (fx * freq).cos() * 0.35;
                v[82 + k * 4] = (fy * freq).sin() * 0.35;
                v[83 + k * 4] = (fy * freq).cos() * 0.35;
            }

            // Color-bin histogram over quantized RGB (dims 96..128)
            for y in y0..y1 {
                for x in x0..x1 {
                    let (r, g, b) = pixel_rgb(rgb, w, x, y);
                    let ri = (r * 3.99) as usize;
                    let gi = (g * 3.99) as usize;
                    let bi = (b * 1.99) as usize;
                    let bin = (ri * 8 + gi * 2 + bi) % 32;
                    v[96 + bin] += 0.35 * inv_c;
                }
            }

            l2_normalize(&mut v);
            let salience = var_l.sqrt() + mean_sat + dark_ratio * 0.5;
            out.push((v, salience));
        }
    }

    out
}

pub fn encode_page_patches(w: usize, h: usize, rgb: &[u8]) -> Vec<[f32; PATCH_DIM]> {
    encode_page_patches_with_salience(w, h, rgb).into_iter().map(|(v, _)| v).collect()
}

/// Selects the `max_patches` most salient (non-blank) patches from a perturbed query image
/// to mirror ColPali token-to-patch MaxSim late interaction.
pub fn encode_query_visual_patches(
    w: usize,
    h: usize,
    rgb: &[u8],
    max_patches: usize,
) -> Vec<[f32; PATCH_DIM]> {
    let mut scored = encode_page_patches_with_salience(w, h, rgb);
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().take(max_patches.max(1)).map(|(v, _)| v).collect()
}

/// Pure text tokenization used by both the `milli`-style BM25 baseline and the
/// text-to-pixel negative control.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Encodes plain text query tokens into `D=128` vectors via hashed n-grams.
/// Because a pixel-patch stand-in encoder does NOT share a VLM cross-modal embedding space
/// with text tokens, feeding these into `visual_fp32_maxsim` deliberately tests the honest
/// negative regime.
pub fn encode_text_query_negative_control(query_text: &str) -> Vec<[f32; PATCH_DIM]> {
    tokenize(query_text)
        .into_iter()
        .map(|tok| {
            let mut v = [0.0f32; PATCH_DIM];
            let h = fnv1a64(tok.as_bytes(), 0xA1B2_C3D4_E5F6_0718);
            v[(h as usize) % PATCH_DIM] += 2.0;
            v[((h >> 17) as usize) % PATCH_DIM] -= 1.4;
            for win in tok.as_bytes().windows(3) {
                let hw = fnv1a64(win, 0x55AA_1122_3344_7788);
                v[(hw as usize) % PATCH_DIM] += 0.4;
            }
            l2_normalize(&mut v);
            v
        })
        .collect()
}

// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Native `D=128` masked `MaxSim`, 1-bit binary Hamming quantization, and SQ8 reranking.

use crate::types::PATCH_DIM;

/// Exact masked `MaxSim` over native `D=128` patch vectors:
/// `sum_{i=0..Q-1} max_{j=0..valid_doc_len-1} dot(q_i, d_j)`.
///
/// Explicitly tracks `valid_doc_len` so padded zero vectors never masquerade as `0.0`
/// winners when all valid patch dot products for a query token are negative (fixes the
/// padding-rank corruption pitfall observed on `hanzoai/index#23`).
pub fn maxsim_d128_masked(
    query_vecs: &[[f32; PATCH_DIM]],
    doc_vecs: &[[f32; PATCH_DIM]],
    valid_doc_len: usize,
) -> Option<f32> {
    let active_len = valid_doc_len.min(doc_vecs.len());
    if query_vecs.is_empty() || active_len == 0 {
        return None;
    }
    let active = &doc_vecs[..active_len];
    let mut total = 0.0f32;
    for q in query_vecs {
        let mut best = f32::NEG_INFINITY;
        for d in active {
            let dot = dot_d128(q, d);
            if dot > best {
                best = dot;
            }
        }
        total += best;
    }
    Some(total)
}

/// Intentionally UNMASKED `MaxSim` kept solely for the zero-padding negative regression test.
pub fn maxsim_d128_unmasked_naive(
    query_vecs: &[[f32; PATCH_DIM]],
    padded_doc_vecs: &[[f32; PATCH_DIM]],
) -> f32 {
    if query_vecs.is_empty() || padded_doc_vecs.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    for q in query_vecs {
        let mut best = f32::NEG_INFINITY;
        for d in padded_doc_vecs {
            let dot = dot_d128(q, d);
            if dot > best {
                best = dot;
            }
        }
        total += best;
    }
    total
}

#[inline]
pub fn dot_d128(a: &[f32; PATCH_DIM], b: &[f32; PATCH_DIM]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i < PATCH_DIM {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}

/// 1-bit sign-quantized `D=128` patch vector (`16 bytes` vs `512 bytes` FP32 = `32.0x` reduction).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryPatch128 {
    pub lo: u64,
    pub hi: u64,
}

impl BinaryPatch128 {
    pub const BYTE_SIZE: usize = 16;

    pub fn quantize(v: &[f32; PATCH_DIM]) -> Self {
        let mut lo = 0u64;
        let mut hi = 0u64;
        for (i, &val) in v.iter().enumerate() {
            if val >= 0.0 {
                if i < 64 {
                    lo |= 1u64 << i;
                } else {
                    hi |= 1u64 << (i - 64);
                }
            }
        }
        Self { lo, hi }
    }

    #[inline]
    pub fn hamming_dist(self, other: Self) -> u32 {
        (self.lo ^ other.lo).count_ones() + (self.hi ^ other.hi).count_ones()
    }

    /// Convert Hamming distance into normalized similarity in `[-1.0, +1.0]`.
    #[inline]
    pub fn similarity(self, other: Self) -> f32 {
        1.0 - (2.0 * self.hamming_dist(other) as f32 / PATCH_DIM as f32)
    }

    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..].copy_from_slice(&self.hi.to_le_bytes());
        out
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Self {
        let lo = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        let hi = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        Self { lo, hi }
    }
}

pub fn maxsim_binary_masked(
    query_bits: &[BinaryPatch128],
    doc_bits: &[BinaryPatch128],
    valid_doc_len: usize,
) -> Option<f32> {
    let active_len = valid_doc_len.min(doc_bits.len());
    if query_bits.is_empty() || active_len == 0 {
        return None;
    }
    let active = &doc_bits[..active_len];
    let mut total = 0.0f32;
    for q in query_bits {
        let mut best = f32::NEG_INFINITY;
        for d in active {
            let sim = q.similarity(*d);
            if sim > best {
                best = sim;
            }
        }
        total += best;
    }
    Some(total)
}

/// Scalar 8-bit quantized `D=128` patch vector (`136 bytes`: `min` + `scale` + `128 u8` codes).
/// Strictly accounted for in `measured_ram_bytes` whenever resident in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Sq8Patch128 {
    pub min_val: f32,
    pub scale: f32,
    pub codes: [u8; PATCH_DIM],
}

impl Sq8Patch128 {
    pub const BYTE_SIZE: usize = 4 + 4 + PATCH_DIM;

    pub fn quantize(v: &[f32; PATCH_DIM]) -> Self {
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &x in v {
            if x < min_val {
                min_val = x;
            }
            if x > max_val {
                max_val = x;
            }
        }
        let span = (max_val - min_val).max(1e-9);
        let scale = span / 255.0;
        let mut codes = [0u8; PATCH_DIM];
        for (i, &x) in v.iter().enumerate() {
            codes[i] = ((x - min_val) / scale).round().clamp(0.0, 255.0) as u8;
        }
        Self { min_val, scale, codes }
    }

    #[inline]
    pub fn dot_with_fp32(&self, q: &[f32; PATCH_DIM]) -> f32 {
        let mut q_sum = 0.0f32;
        let mut q_code_sum = 0.0f32;
        for i in 0..PATCH_DIM {
            let qi = q[i];
            q_sum += qi;
            q_code_sum += qi * self.codes[i] as f32;
        }
        self.min_val * q_sum + self.scale * q_code_sum
    }

    pub fn to_le_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut out = [0u8; Self::BYTE_SIZE];
        out[0..4].copy_from_slice(&self.min_val.to_le_bytes());
        out[4..8].copy_from_slice(&self.scale.to_le_bytes());
        out[8..].copy_from_slice(&self.codes);
        out
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Self {
        let min_val = f32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes"));
        let scale = f32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        let mut codes = [0u8; PATCH_DIM];
        codes.copy_from_slice(&bytes[8..Self::BYTE_SIZE]);
        Self { min_val, scale, codes }
    }
}

pub fn maxsim_sq8_masked(
    query_vecs: &[[f32; PATCH_DIM]],
    doc_sq8: &[Sq8Patch128],
    valid_doc_len: usize,
) -> Option<f32> {
    let active_len = valid_doc_len.min(doc_sq8.len());
    if query_vecs.is_empty() || active_len == 0 {
        return None;
    }
    let active = &doc_sq8[..active_len];
    let mut total = 0.0f32;
    for q in query_vecs {
        let mut best = f32::NEG_INFINITY;
        for d in active {
            let dot = d.dot_with_fp32(q);
            if dot > best {
                best = dot;
            }
        }
        total += best;
    }
    Some(total)
}

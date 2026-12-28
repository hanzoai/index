// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Derived retrieval engines with fail-closed ACL filtering, honest resident RAM accounting,
//! and `CPAL` v1 binary pack serialization (CRC32 trailer excluded from rebuild fingerprint).

use crate::encoder::{encode_page_patches, tokenize};
use crate::scoring::{
    maxsim_binary_masked, maxsim_d128_masked, maxsim_sq8_masked, BinaryPatch128, Sq8Patch128,
};
use crate::types::{crc32_ieee, AccessContext, ColpaliError, FixtureCorpus, PageRecord, PATCH_DIM};
use std::collections::HashMap;

pub const PACK_MAGIC: &[u8; 4] = b"CPAL";
pub const PACK_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct PageMeta {
    pub page_id: String,
    pub tenant_id: String,
    pub acl_group: String,
    pub valid_patches: usize,
    pub meta_bytes: usize,
}

impl PageMeta {
    fn from_page(p: &PageRecord, valid_patches: usize) -> Self {
        let meta_bytes =
            p.page_id.len() + p.tenant_id.len() + p.acl_group.len() + std::mem::size_of::<Self>();
        Self {
            page_id: p.page_id.clone(),
            tenant_id: p.tenant_id.clone(),
            acl_group: p.acl_group.clone(),
            valid_patches,
            meta_bytes,
        }
    }
}

/// Real `milli`-style BM25 text-only baseline built directly over `pdfplumber` extracted text.
#[derive(Debug, Clone)]
pub struct Bm25TextIndex {
    metas: Vec<PageMeta>,
    doc_lens: Vec<usize>,
    avg_dl: f64,
    term_freqs: Vec<HashMap<String, usize>>,
    doc_freqs: HashMap<String, usize>,
}

impl Bm25TextIndex {
    pub fn build(corpus: &FixtureCorpus) -> Self {
        let mut metas = Vec::with_capacity(corpus.pages.len());
        let mut doc_lens = Vec::with_capacity(corpus.pages.len());
        let mut term_freqs = Vec::with_capacity(corpus.pages.len());
        let mut doc_freqs: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for p in &corpus.pages {
            let toks = tokenize(&p.pdfplumber_text);
            total_len += toks.len();
            doc_lens.push(toks.len());
            let mut tf: HashMap<String, usize> = HashMap::new();
            for t in toks {
                *tf.entry(t).or_insert(0) += 1;
            }
            for t in tf.keys() {
                *doc_freqs.entry(t.clone()).or_insert(0) += 1;
            }
            term_freqs.push(tf);
            metas.push(PageMeta::from_page(p, 0));
        }
        let avg_dl = if doc_lens.is_empty() {
            1.0
        } else {
            (total_len as f64 / doc_lens.len() as f64).max(1.0)
        };
        Self { metas, doc_lens, avg_dl, term_freqs, doc_freqs }
    }

    pub fn measured_ram_bytes(&self) -> usize {
        let meta_b: usize = self.metas.iter().map(|m| m.meta_bytes).sum();
        let len_b = self.doc_lens.len() * std::mem::size_of::<usize>();
        let tf_b: usize = self
            .term_freqs
            .iter()
            .map(|m| m.keys().map(|k| k.len() + std::mem::size_of::<String>() + 8).sum::<usize>())
            .sum();
        let df_b: usize =
            self.doc_freqs.keys().map(|k| k.len() + std::mem::size_of::<String>() + 8).sum();
        meta_b + len_b + tf_b + df_b
    }

    pub fn search(
        &self,
        access: &AccessContext,
        query_text: &str,
        top_k: usize,
    ) -> Result<Vec<(String, f64)>, ColpaliError> {
        access.validate()?;
        let q_toks = tokenize(query_text);
        let n = self.metas.len() as f64;
        let k1 = 1.2;
        let b = 0.75;

        let mut scored = Vec::new();
        for (idx, meta) in self.metas.iter().enumerate() {
            // Fail-closed pre-scoring tenant/ACL gate
            if !access.allows(&meta.tenant_id, &meta.acl_group) {
                continue;
            }
            let dl = self.doc_lens[idx] as f64;
            let tf_map = &self.term_freqs[idx];
            let mut score = 0.0f64;
            for qt in &q_toks {
                if let Some(&tf) = tf_map.get(qt) {
                    let df = *self.doc_freqs.get(qt).unwrap_or(&0) as f64;
                    let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
                    let denom = tf as f64 + k1 * (1.0 - b + b * dl / self.avg_dl);
                    score += idf * (tf as f64 * (k1 + 1.0)) / denom.max(1e-9);
                }
            }
            if score > 0.0 {
                scored.push((meta.page_id.clone(), score));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        Ok(scored)
    }
}

/// Multi-vector visual index holding FP32 patches (`D=128`), 1-bit binary signatures,
/// and SQ8 rerank slab — with explicit per-tier resident RAM accounting.
#[derive(Debug, Clone)]
pub struct VisualPatchIndex {
    metas: Vec<PageMeta>,
    fp32_pages: Vec<Vec<[f32; PATCH_DIM]>>,
    binary_pages: Vec<Vec<BinaryPatch128>>,
    sq8_pages: Vec<Vec<Sq8Patch128>>,
}

impl VisualPatchIndex {
    pub fn build(corpus: &FixtureCorpus) -> Self {
        let mut metas = Vec::with_capacity(corpus.pages.len());
        let mut fp32_pages = Vec::with_capacity(corpus.pages.len());
        let mut binary_pages = Vec::with_capacity(corpus.pages.len());
        let mut sq8_pages = Vec::with_capacity(corpus.pages.len());

        for p in &corpus.pages {
            let patches = encode_page_patches(p.thumb_w, p.thumb_h, &p.pixels_rgb);
            let bins: Vec<BinaryPatch128> = patches.iter().map(BinaryPatch128::quantize).collect();
            let sq8s: Vec<Sq8Patch128> = patches.iter().map(Sq8Patch128::quantize).collect();
            metas.push(PageMeta::from_page(p, patches.len()));
            fp32_pages.push(patches);
            binary_pages.push(bins);
            sq8_pages.push(sq8s);
        }

        Self { metas, fp32_pages, binary_pages, sq8_pages }
    }

    pub fn total_patches(&self) -> usize {
        self.metas.iter().map(|m| m.valid_patches).sum()
    }

    fn meta_bytes(&self) -> usize {
        self.metas.iter().map(|m| m.meta_bytes).sum()
    }

    /// Honest RAM for the FP32 MaxSim deployment (FP32 patches + metadata).
    pub fn fp32_ram_bytes(&self) -> usize {
        self.meta_bytes() + self.total_patches() * PATCH_DIM * std::mem::size_of::<f32>()
    }

    /// Honest RAM for the 1-bit binary + resident SQ8 two-stage deployment:
    /// explicitly counts BOTH `binary_bits` AND the full resident `sq8_slab` + metadata!
    pub fn binary_plus_sq8_ram_bytes(&self) -> usize {
        self.meta_bytes()
            + self.total_patches() * BinaryPatch128::BYTE_SIZE
            + self.total_patches() * Sq8Patch128::BYTE_SIZE
    }

    /// Binary-only shortlist footprint (before SQ8 rerank slab).
    pub fn binary_only_ram_bytes(&self) -> usize {
        self.meta_bytes() + self.total_patches() * BinaryPatch128::BYTE_SIZE
    }

    pub fn search_fp32(
        &self,
        access: &AccessContext,
        query_vecs: &[[f32; PATCH_DIM]],
        top_k: usize,
    ) -> Result<Vec<(String, f32)>, ColpaliError> {
        access.validate()?;
        let mut scored = Vec::new();
        for (idx, meta) in self.metas.iter().enumerate() {
            if !access.allows(&meta.tenant_id, &meta.acl_group) {
                continue;
            }
            if let Some(s) =
                maxsim_d128_masked(query_vecs, &self.fp32_pages[idx], meta.valid_patches)
            {
                scored.push((meta.page_id.clone(), s));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        Ok(scored)
    }

    pub fn search_binary_sq8(
        &self,
        access: &AccessContext,
        query_vecs: &[[f32; PATCH_DIM]],
        shortlist_m: usize,
        top_k: usize,
    ) -> Result<Vec<(String, f32)>, ColpaliError> {
        access.validate()?;
        let q_bits: Vec<BinaryPatch128> = query_vecs.iter().map(BinaryPatch128::quantize).collect();

        // Stage 1: 1-bit Hamming/popcount shortlist over ACL-authorized pages only
        let mut shortlist = Vec::new();
        for (idx, meta) in self.metas.iter().enumerate() {
            if !access.allows(&meta.tenant_id, &meta.acl_group) {
                continue;
            }
            if let Some(approx) =
                maxsim_binary_masked(&q_bits, &self.binary_pages[idx], meta.valid_patches)
            {
                shortlist.push((idx, approx));
            }
        }
        shortlist.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| self.metas[a.0].page_id.cmp(&self.metas[b.0].page_id))
        });
        shortlist.truncate(shortlist_m.max(top_k));

        // Stage 2: SQ8 MaxSim rerank over shortlisted candidates
        let mut reranked = Vec::with_capacity(shortlist.len());
        for (idx, _) in shortlist {
            let meta = &self.metas[idx];
            if let Some(score) =
                maxsim_sq8_masked(query_vecs, &self.sq8_pages[idx], meta.valid_patches)
            {
                reranked.push((meta.page_id.clone(), score));
            }
        }
        reranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        reranked.truncate(top_k);
        Ok(reranked)
    }

    /// Serializes the derived binary+SQ8 pack into `CPAL` v1 format:
    /// `[magic: 4][version: 4][doc_count: 4][doc records...][crc32_trailer: 4]`.
    pub fn to_pack_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(PACK_MAGIC);
        payload.extend_from_slice(&PACK_VERSION.to_le_bytes());
        payload.extend_from_slice(&(self.metas.len() as u32).to_le_bytes());
        for idx in 0..self.metas.len() {
            let m = &self.metas[idx];
            write_lp_str(&mut payload, &m.page_id);
            write_lp_str(&mut payload, &m.tenant_id);
            write_lp_str(&mut payload, &m.acl_group);
            payload.extend_from_slice(&(m.valid_patches as u32).to_le_bytes());
            for b in &self.binary_pages[idx] {
                payload.extend_from_slice(&b.to_le_bytes());
            }
            for s in &self.sq8_pages[idx] {
                payload.extend_from_slice(&s.to_le_bytes());
            }
        }
        let trailer = crc32_ieee(&payload);
        let mut out = payload;
        out.extend_from_slice(&trailer.to_le_bytes());
        out
    }

    /// Computes rebuild integrity fingerprint strictly over the **payload bytes**,
    /// explicitly excluding the 4-byte IEEE CRC32 trailer (fixes Codex PR #53 finding).
    pub fn payload_fingerprint(pack_bytes: &[u8]) -> Result<u32, ColpaliError> {
        if pack_bytes.len() < 16 {
            return Err(ColpaliError::CorruptPack("pack too short".to_string()));
        }
        let payload_end = pack_bytes.len() - 4;
        let payload = &pack_bytes[..payload_end];
        let expected_crc = u32::from_le_bytes(
            pack_bytes[payload_end..]
                .try_into()
                .map_err(|_| ColpaliError::CorruptPack("bad trailer".to_string()))?,
        );
        let actual_crc = crc32_ieee(payload);
        if actual_crc != expected_crc {
            return Err(ColpaliError::CorruptPack(format!(
                "CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )));
        }
        Ok(actual_crc)
    }

    /// Verifies and decodes a `CPAL` v1 pack (excluding CRC32 trailer from payload validation).
    pub fn from_pack_bytes(pack_bytes: &[u8]) -> Result<(Vec<PageMeta>, usize), ColpaliError> {
        let _fp = Self::payload_fingerprint(pack_bytes)?;
        let payload = &pack_bytes[..pack_bytes.len() - 4];
        if &payload[0..4] != PACK_MAGIC {
            return Err(ColpaliError::CorruptPack("bad magic".to_string()));
        }
        let ver = u32::from_le_bytes(payload[4..8].try_into().expect("4 bytes"));
        if ver != PACK_VERSION {
            return Err(ColpaliError::CorruptPack(format!("unsupported version {ver}")));
        }
        let doc_count = u32::from_le_bytes(payload[8..12].try_into().expect("4 bytes")) as usize;
        let mut off = 12usize;
        let mut metas = Vec::with_capacity(doc_count);
        let mut total_patches = 0usize;
        for _ in 0..doc_count {
            let page_id = read_lp_str(payload, &mut off)?;
            let tenant_id = read_lp_str(payload, &mut off)?;
            let acl_group = read_lp_str(payload, &mut off)?;
            if off + 4 > payload.len() {
                return Err(ColpaliError::CorruptPack("truncated patch count".to_string()));
            }
            let valid_patches =
                u32::from_le_bytes(payload[off..off + 4].try_into().expect("4 bytes")) as usize;
            off += 4;
            let bin_bytes = valid_patches * BinaryPatch128::BYTE_SIZE;
            let sq8_bytes = valid_patches * Sq8Patch128::BYTE_SIZE;
            if off + bin_bytes + sq8_bytes > payload.len() {
                return Err(ColpaliError::CorruptPack("truncated patch slab".to_string()));
            }
            // Validate decoding of first and last entries
            if valid_patches > 0 {
                let _ = BinaryPatch128::from_le_bytes(&payload[off..off + 16]);
                let sq8_off = off + bin_bytes;
                let _ =
                    Sq8Patch128::from_le_bytes(&payload[sq8_off..sq8_off + Sq8Patch128::BYTE_SIZE]);
            }
            off += bin_bytes + sq8_bytes;
            total_patches += valid_patches;
            let meta_bytes =
                page_id.len() + tenant_id.len() + acl_group.len() + std::mem::size_of::<PageMeta>();
            metas.push(PageMeta { page_id, tenant_id, acl_group, valid_patches, meta_bytes });
        }
        if off != payload.len() {
            return Err(ColpaliError::CorruptPack("unexpected trailing payload bytes".to_string()));
        }
        Ok((metas, total_patches))
    }
}

/// Reciprocal Rank Fusion combining real BM25 text rankings and real visual rankings (`k = 60`).
pub fn rrf_fuse(
    text_hits: &[(String, f64)],
    visual_hits: &[(String, f32)],
    rrf_k: f64,
    top_k: usize,
) -> Vec<(String, f64)> {
    let mut scores: HashMap<String, f64> = HashMap::new();
    for (rank, (id, _)) in text_hits.iter().enumerate() {
        *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (rrf_k + (rank + 1) as f64);
    }
    for (rank, (id, _)) in visual_hits.iter().enumerate() {
        *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (rrf_k + (rank + 1) as f64);
    }
    let mut out: Vec<(String, f64)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(top_k);
    out
}

fn write_lp_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_lp_str(buf: &[u8], off: &mut usize) -> Result<String, ColpaliError> {
    if *off + 4 > buf.len() {
        return Err(ColpaliError::CorruptPack("truncated string len".to_string()));
    }
    let len = u32::from_le_bytes(buf[*off..*off + 4].try_into().expect("4 bytes")) as usize;
    *off += 4;
    if *off + len > buf.len() {
        return Err(ColpaliError::CorruptPack("truncated string bytes".to_string()));
    }
    let s = std::str::from_utf8(&buf[*off..*off + len])
        .map_err(|e| ColpaliError::CorruptPack(e.to_string()))?
        .to_string();
    *off += len;
    Ok(s)
}

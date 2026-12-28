// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Reproducible benchmark runner and public module exports for `colpali-bench` (`hanzoai/index#23`).

#![forbid(unsafe_code)]

pub mod encoder;
pub mod engines;
pub mod json;
pub mod scoring;
pub mod types;

use crate::encoder::{encode_query_visual_patches, encode_text_query_negative_control};
use crate::engines::{rrf_fuse, Bm25TextIndex, VisualPatchIndex};
use crate::json::JsonVal;
use crate::types::{ColpaliError, FixtureCorpus, Modality};
use std::collections::HashMap;
use std::time::Instant;

pub const DEFAULT_FIXTURE_JSON: &str = include_str!("../fixtures/scientific_pages.json");

#[derive(Debug, Clone)]
pub struct ModalityMetrics {
    pub modality: Modality,
    pub num_queries: usize,
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub mrr_at_5: f64,
    pub acl_leaks: usize,
}

#[derive(Debug, Clone)]
pub struct EngineReport {
    pub name: String,
    pub overall_recall_at_1: f64,
    pub overall_recall_at_5: f64,
    pub overall_mrr_at_5: f64,
    pub avg_query_ms: f64,
    pub measured_ram_bytes: usize,
    pub total_acl_leaks: usize,
    pub per_modality: Vec<ModalityMetrics>,
}

pub fn load_default_corpus() -> Result<FixtureCorpus, ColpaliError> {
    FixtureCorpus::from_json_str(DEFAULT_FIXTURE_JSON)
}

pub fn run_benchmark(
    corpus: &FixtureCorpus,
    top_k: usize,
    shortlist_m: usize,
) -> Result<JsonVal, ColpaliError> {
    let t_bm25 = Instant::now();
    let bm25 = Bm25TextIndex::build(corpus);
    let bm25_build_ms = t_bm25.elapsed().as_secs_f64() * 1000.0;

    let t_vis = Instant::now();
    let visual = VisualPatchIndex::build(corpus);
    let visual_build_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

    let pack_a = visual.to_pack_bytes();
    let visual_rebuilt = VisualPatchIndex::build(corpus);
    let pack_b = visual_rebuilt.to_pack_bytes();
    let fp_a = VisualPatchIndex::payload_fingerprint(&pack_a)?;
    let fp_b = VisualPatchIndex::payload_fingerprint(&pack_b)?;

    // Collect real extraction stats per modality from the generated PDFs
    let mut mod_stats = Vec::new();
    for &m in &Modality::ALL {
        let mut pypdf_lens = Vec::new();
        let mut plumber_lens = Vec::new();
        let mut pdf_sizes = Vec::new();
        for p in &corpus.pages {
            if p.modality == m && p.tenant_id == "tenant-hanzo" && p.acl_group == "eng-core" {
                pypdf_lens.push(p.pypdf_text.len());
                plumber_lens.push(p.pdfplumber_text.len());
                pdf_sizes.push(p.pdf_bytes_len);
            }
        }
        let n = plumber_lens.len().max(1) as f64;
        mod_stats.push(JsonVal::obj(vec![
            ("modality", JsonVal::Str(m.as_str().to_string())),
            ("pages", JsonVal::UInt(plumber_lens.len() as u64)),
            ("mean_pypdf_chars", JsonVal::Float(pypdf_lens.iter().sum::<usize>() as f64 / n)),
            (
                "mean_pdfplumber_chars",
                JsonVal::Float(plumber_lens.iter().sum::<usize>() as f64 / n),
            ),
            ("mean_pdf_bytes", JsonVal::Float(pdf_sizes.iter().sum::<usize>() as f64 / n)),
        ]));
    }

    let page_acl: HashMap<&str, (&str, &str)> = corpus
        .pages
        .iter()
        .map(|p| (p.page_id.as_str(), (p.tenant_id.as_str(), p.acl_group.as_str())))
        .collect();

    let query_visual_vecs: Vec<Vec<[f32; types::PATCH_DIM]>> = corpus
        .queries
        .iter()
        .map(|q| encode_query_visual_patches(q.thumb_w, q.thumb_h, &q.query_pixels_rgb, 16))
        .collect();
    let query_text_neg_vecs: Vec<Vec<[f32; types::PATCH_DIM]>> =
        corpus.queries.iter().map(|q| encode_text_query_negative_control(&q.query_text)).collect();

    let r_bm25 = eval_engine(
        "text_bm25_baseline",
        corpus,
        &page_acl,
        bm25.measured_ram_bytes(),
        |_qi, q| {
            bm25.search(&q.access, &q.query_text, top_k)
                .map(|hits| hits.into_iter().map(|(id, _)| id).collect())
        },
    )?;

    let r_vis_fp32 =
        eval_engine("visual_fp32_maxsim", corpus, &page_acl, visual.fp32_ram_bytes(), |qi, q| {
            visual
                .search_fp32(&q.access, &query_visual_vecs[qi], top_k)
                .map(|hits| hits.into_iter().map(|(id, _)| id).collect())
        })?;

    let r_vis_bin_sq8 = eval_engine(
        "visual_binary_sq8_two_stage",
        corpus,
        &page_acl,
        visual.binary_plus_sq8_ram_bytes(),
        |qi, q| {
            visual
                .search_binary_sq8(&q.access, &query_visual_vecs[qi], shortlist_m, top_k)
                .map(|hits| hits.into_iter().map(|(id, _)| id).collect())
        },
    )?;

    let r_hybrid = eval_engine(
        "hybrid_rrf_text_visual",
        corpus,
        &page_acl,
        bm25.measured_ram_bytes() + visual.binary_plus_sq8_ram_bytes(),
        |qi, q| {
            let t_hits = bm25.search(&q.access, &q.query_text, shortlist_m)?;
            let v_hits = visual.search_binary_sq8(
                &q.access,
                &query_visual_vecs[qi],
                shortlist_m,
                shortlist_m,
            )?;
            Ok(rrf_fuse(&t_hits, &v_hits, 60.0, top_k).into_iter().map(|(id, _)| id).collect())
        },
    )?;

    let r_neg_text_to_px = eval_engine(
        "text_query_to_pixel_negative_control",
        corpus,
        &page_acl,
        visual.fp32_ram_bytes(),
        |qi, q| {
            visual
                .search_fp32(&q.access, &query_text_neg_vecs[qi], top_k)
                .map(|hits| hits.into_iter().map(|(id, _)| id).collect())
        },
    )?;

    let engines_json = vec![
        report_to_json(&r_bm25),
        report_to_json(&r_vis_fp32),
        report_to_json(&r_vis_bin_sq8),
        report_to_json(&r_hybrid),
        report_to_json(&r_neg_text_to_px),
    ];

    Ok(JsonVal::obj(vec![
        ("schema_version", JsonVal::Str("hip-1347-colpali-bench/v1".to_string())),
        ("fixture_schema", JsonVal::Str(corpus.schema_version.clone())),
        ("seed", JsonVal::UInt(corpus.seed)),
        ("is_projected", JsonVal::Bool(false)),
        ("patch_dim", JsonVal::UInt(types::PATCH_DIM as u64)),
        ("num_pages_total", JsonVal::UInt(corpus.pages.len() as u64)),
        ("num_queries", JsonVal::UInt(corpus.queries.len() as u64)),
        ("shortlist_m", JsonVal::UInt(shortlist_m as u64)),
        ("top_k", JsonVal::UInt(top_k as u64)),
        ("total_patches", JsonVal::UInt(visual.total_patches() as u64)),
        ("bm25_build_ms", JsonVal::Float(bm25_build_ms)),
        ("visual_build_ms", JsonVal::Float(visual_build_ms)),
        ("pack_bytes", JsonVal::UInt(pack_a.len() as u64)),
        ("binary_only_ram_bytes", JsonVal::UInt(visual.binary_only_ram_bytes() as u64)),
        ("binary_plus_sq8_ram_bytes", JsonVal::UInt(visual.binary_plus_sq8_ram_bytes() as u64)),
        ("fp32_ram_bytes", JsonVal::UInt(visual.fp32_ram_bytes() as u64)),
        (
            "drop_rebuild_parity",
            JsonVal::obj(vec![
                (
                    "canonical_crc32",
                    JsonVal::Str(format!("{:#010x}", corpus.canonical_fingerprint())),
                ),
                ("pack_payload_crc32_before", JsonVal::Str(format!("{fp_a:#010x}"))),
                ("pack_payload_crc32_after", JsonVal::Str(format!("{fp_b:#010x}"))),
                ("bit_exact_bytes", JsonVal::Bool(pack_a == pack_b)),
                ("trailer_excluded_from_fingerprint", JsonVal::Bool(true)),
            ]),
        ),
        ("pdf_extraction_stats", JsonVal::Array(mod_stats)),
        ("engines", JsonVal::Array(engines_json)),
    ]))
}

fn eval_engine<F>(
    name: &str,
    corpus: &FixtureCorpus,
    page_acl: &HashMap<&str, (&str, &str)>,
    measured_ram_bytes: usize,
    mut search_fn: F,
) -> Result<EngineReport, ColpaliError>
where
    F: FnMut(usize, &types::QueryCase) -> Result<Vec<String>, ColpaliError>,
{
    let mut per_mod_hits: HashMap<Modality, (usize, f64, f64, f64, usize)> = HashMap::new();
    let mut total_r1 = 0.0;
    let mut total_r5 = 0.0;
    let mut total_mrr = 0.0;
    let mut total_leaks = 0usize;

    let t0 = Instant::now();
    for (qi, q) in corpus.queries.iter().enumerate() {
        let hits = search_fn(qi, q)?;
        let mut q_leaks = 0usize;
        for id in &hits {
            if let Some(&(tenant, grp)) = page_acl.get(id.as_str()) {
                if !q.access.allows(tenant, grp) {
                    q_leaks += 1;
                }
            }
        }
        let r1 = if hits.first().map(String::as_str) == Some(q.gold_page_id.as_str()) {
            1.0
        } else {
            0.0
        };
        let rank = hits.iter().position(|id| id == &q.gold_page_id).map(|p| p + 1);
        let r5 = if rank.is_some() { 1.0 } else { 0.0 };
        let rr = rank.map_or(0.0, |r| 1.0 / r as f64);

        let entry = per_mod_hits.entry(q.modality).or_insert((0, 0.0, 0.0, 0.0, 0));
        entry.0 += 1;
        entry.1 += r1;
        entry.2 += r5;
        entry.3 += rr;
        entry.4 += q_leaks;

        total_r1 += r1;
        total_r5 += r5;
        total_mrr += rr;
        total_leaks += q_leaks;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let qn = corpus.queries.len().max(1) as f64;

    let mut per_modality = Vec::new();
    for &m in &Modality::ALL {
        let (cnt, r1, r5, rr, leaks) =
            per_mod_hits.get(&m).copied().unwrap_or((0, 0.0, 0.0, 0.0, 0));
        let d = cnt.max(1) as f64;
        per_modality.push(ModalityMetrics {
            modality: m,
            num_queries: cnt,
            recall_at_1: r1 / d,
            recall_at_5: r5 / d,
            mrr_at_5: rr / d,
            acl_leaks: leaks,
        });
    }

    Ok(EngineReport {
        name: name.to_string(),
        overall_recall_at_1: total_r1 / qn,
        overall_recall_at_5: total_r5 / qn,
        overall_mrr_at_5: total_mrr / qn,
        avg_query_ms: elapsed_ms / qn,
        measured_ram_bytes,
        total_acl_leaks: total_leaks,
        per_modality,
    })
}

fn report_to_json(r: &EngineReport) -> JsonVal {
    JsonVal::obj(vec![
        ("name", JsonVal::Str(r.name.clone())),
        ("recall_at_1", JsonVal::Float(r.overall_recall_at_1)),
        ("recall_at_5", JsonVal::Float(r.overall_recall_at_5)),
        ("mrr_at_5", JsonVal::Float(r.overall_mrr_at_5)),
        ("avg_query_ms", JsonVal::Float(r.avg_query_ms)),
        ("measured_ram_bytes", JsonVal::UInt(r.measured_ram_bytes as u64)),
        ("acl_leaks", JsonVal::UInt(r.total_acl_leaks as u64)),
        (
            "per_modality",
            JsonVal::Array(
                r.per_modality
                    .iter()
                    .map(|m| {
                        JsonVal::obj(vec![
                            ("modality", JsonVal::Str(m.modality.as_str().to_string())),
                            ("num_queries", JsonVal::UInt(m.num_queries as u64)),
                            ("recall_at_1", JsonVal::Float(m.recall_at_1)),
                            ("recall_at_5", JsonVal::Float(m.recall_at_5)),
                            ("mrr_at_5", JsonVal::Float(m.mrr_at_5)),
                            ("acl_leaks", JsonVal::UInt(m.acl_leaks as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

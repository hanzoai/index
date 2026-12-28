// SPDX-License-Identifier: Apache-2.0 OR MIT

use colpali_bench::encoder::{encode_query_visual_patches, encode_text_query_negative_control};
use colpali_bench::engines::{rrf_fuse, Bm25TextIndex, VisualPatchIndex};
use colpali_bench::scoring::{
    maxsim_binary_masked, maxsim_d128_masked, maxsim_d128_unmasked_naive, maxsim_sq8_masked,
    BinaryPatch128, Sq8Patch128,
};
use colpali_bench::types::{crc32_ieee, AccessContext, ColpaliError, Modality, PATCH_DIM};
use colpali_bench::{load_default_corpus, run_benchmark};
use std::collections::BTreeSet;

#[test]
fn fixture_pages_are_unique_and_real_raster_pdfs_have_zero_extracted_text() {
    let corpus = load_default_corpus().expect("fixture loads");
    assert_eq!(corpus.pages.len(), 50);
    assert_eq!(corpus.queries.len(), 48);

    let mut seen_pixels = BTreeSet::new();
    let mut seen_shas = BTreeSet::new();
    for p in &corpus.pages[..48] {
        assert!(seen_pixels.insert(&p.pixels_rgb), "duplicate rendered pixels on {}", p.page_id);
        assert!(seen_shas.insert(&p.pdf_sha256), "duplicate PDF SHA-256 on {}", p.page_id);
        match p.modality {
            Modality::Prose => assert!(p.pdfplumber_text.len() >= 150),
            Modality::RasterFigure => assert!(
                p.pdfplumber_text.is_empty(),
                "expected 0 extracted chars on raster figure {}",
                p.page_id
            ),
            Modality::RasterTable | Modality::MixedLayout => {
                assert!(!p.pdfplumber_text.is_empty());
            }
        }
    }
}

#[test]
fn all_negative_patch_scores_ignore_zero_padding() {
    let mut q = [0.0f32; PATCH_DIM];
    q[0] = 1.0;

    let mut d_real = [0.0f32; PATCH_DIM];
    d_real[0] = -0.8;
    let d_pad = [0.0f32; PATCH_DIM];

    let padded = [d_real, d_pad];
    let masked = maxsim_d128_masked(&[q], &padded, 1).expect("valid patch present");
    let unpadded = maxsim_d128_masked(&[q], &[d_real], 1).expect("unpadded score");
    let naive_unmasked = maxsim_d128_unmasked_naive(&[q], &padded);

    assert!((masked - unpadded).abs() < 1e-6);
    assert!((masked - (-0.8)).abs() < 1e-6);
    // Naive unmasked MaxSim erroneously picks the 0.0 padding vector over -0.8!
    assert!((naive_unmasked - 0.0).abs() < 1e-6);
    assert!(maxsim_d128_masked(&[q], &padded, 0).is_none());
}

#[test]
fn quantized_ram_accounting_includes_full_sq8_slab() {
    let corpus = load_default_corpus().expect("fixture loads");
    let visual = VisualPatchIndex::build(&corpus);
    let n_patches = visual.total_patches();
    assert_eq!(n_patches, 50 * 64);

    let bin_only = visual.binary_only_ram_bytes();
    let bin_plus_sq8 = visual.binary_plus_sq8_ram_bytes();
    let fp32 = visual.fp32_ram_bytes();

    assert_eq!(bin_plus_sq8 - bin_only, n_patches * Sq8Patch128::BYTE_SIZE);
    assert!(bin_plus_sq8 < fp32, "binary+SQ8 should still be smaller than FP32");
    assert_eq!(BinaryPatch128::BYTE_SIZE * 32, PATCH_DIM * std::mem::size_of::<f32>());
}

#[test]
fn pack_crc32_excludes_trailer_and_rejects_tampering() {
    let corpus = load_default_corpus().expect("fixture loads");
    let visual = VisualPatchIndex::build(&corpus);
    let pack = visual.to_pack_bytes();

    let fp = VisualPatchIndex::payload_fingerprint(&pack).expect("valid pack");
    let expected_payload_crc = crc32_ieee(&pack[..pack.len() - 4]);
    assert_eq!(fp, expected_payload_crc);

    let (metas, total_patches) = VisualPatchIndex::from_pack_bytes(&pack).expect("decode ok");
    assert_eq!(metas.len(), 50);
    assert_eq!(total_patches, 50 * 64);

    let mut bad_payload = pack.clone();
    bad_payload[20] ^= 0x01;
    assert!(matches!(
        VisualPatchIndex::payload_fingerprint(&bad_payload),
        Err(ColpaliError::CorruptPack(_))
    ));

    let mut bad_trailer = pack.clone();
    let last = bad_trailer.len() - 1;
    bad_trailer[last] ^= 0x80;
    assert!(matches!(
        VisualPatchIndex::payload_fingerprint(&bad_trailer),
        Err(ColpaliError::CorruptPack(_))
    ));
}

#[test]
fn fail_closed_acl_and_zero_cross_tenant_leaks() {
    let corpus = load_default_corpus().expect("fixture loads");
    let bm25 = Bm25TextIndex::build(&corpus);
    let visual = VisualPatchIndex::build(&corpus);

    let empty_tenant =
        AccessContext { tenant_id: "   ".to_string(), acl_groups: vec!["eng-core".to_string()] };
    let empty_acl = AccessContext { tenant_id: "tenant-hanzo".to_string(), acl_groups: vec![] };
    let q_vecs = encode_query_visual_patches(
        corpus.queries[0].thumb_w,
        corpus.queries[0].thumb_h,
        &corpus.queries[0].query_pixels_rgb,
        16,
    );
    assert_eq!(bm25.search(&empty_tenant, "raft", 5), Err(ColpaliError::EmptyTenantId));
    assert_eq!(visual.search_fp32(&empty_acl, &q_vecs, 5), Err(ColpaliError::EmptyAclGroup));
    assert_eq!(
        visual.search_binary_sq8(&empty_tenant, &q_vecs, 12, 5),
        Err(ColpaliError::EmptyTenantId)
    );

    // Exact-clone traps must never leak into authorized queries
    for (qi, q) in corpus.queries.iter().enumerate() {
        let qv = encode_query_visual_patches(q.thumb_w, q.thumb_h, &q.query_pixels_rgb, 16);
        let t_hits = bm25.search(&q.access, &q.query_text, 10).expect("bm25 ok");
        let f_hits = visual.search_fp32(&q.access, &qv, 10).expect("fp32 ok");
        let b_hits = visual.search_binary_sq8(&q.access, &qv, 12, 10).expect("bin+sq8 ok");
        let h_hits = rrf_fuse(&t_hits, &b_hits, 60.0, 10);
        for id in t_hits
            .iter()
            .map(|x| x.0.as_str())
            .chain(f_hits.iter().map(|x| x.0.as_str()))
            .chain(b_hits.iter().map(|x| x.0.as_str()))
            .chain(h_hits.iter().map(|x| x.0.as_str()))
        {
            assert!(
                !id.starts_with("trap_"),
                "ACL leak of {id} on query {}",
                corpus.queries[qi].query_id
            );
        }
    }
}

#[test]
fn quantization_helpers_roundtrip_and_negative_control_is_honest() {
    let corpus = load_default_corpus().expect("fixture loads");
    let visual = VisualPatchIndex::build(&corpus);
    let bm25 = Bm25TextIndex::build(&corpus);

    let q_neg = encode_text_query_negative_control(&corpus.queries[0].query_text);
    let mut hits_neg = 0usize;
    let mut hits_bm25 = 0usize;
    for q in corpus.queries.iter().filter(|q| q.modality == Modality::Prose) {
        let neg_v = encode_text_query_negative_control(&q.query_text);
        if visual.search_fp32(&q.access, &neg_v, 1).expect("ok").first().map(|x| x.0.as_str())
            == Some(q.gold_page_id.as_str())
        {
            hits_neg += 1;
        }
        if bm25.search(&q.access, &q.query_text, 1).expect("ok").first().map(|x| x.0.as_str())
            == Some(q.gold_page_id.as_str())
        {
            hits_bm25 += 1;
        }
    }
    assert!(!q_neg.is_empty());
    assert!(
        hits_bm25 > hits_neg,
        "BM25 ({hits_bm25}) should beat non-VLM text-to-pixel negative control ({hits_neg}) on prose"
    );

    let b = BinaryPatch128::quantize(&q_neg[0]);
    assert_eq!(b.hamming_dist(b), 0);
    let s = Sq8Patch128::quantize(&q_neg[0]);
    let s2 = Sq8Patch128::from_le_bytes(&s.to_le_bytes());
    assert_eq!(s, s2);
    assert!(maxsim_binary_masked(&[b], &[b], 0).is_none());
    assert!(maxsim_sq8_masked(&[q_neg[0]], &[s], 0).is_none());

    let receipt = run_benchmark(&corpus, 5, 12).expect("bench ok");
    assert_eq!(receipt.get("is_projected").unwrap().to_pretty_string().trim(), "false");
}

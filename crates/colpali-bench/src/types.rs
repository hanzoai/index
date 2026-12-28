// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Shared canonical types, fixture loader, ACL checks, and IEEE CRC32 helper.

use crate::json::JsonVal;
use std::collections::BTreeSet;
use std::fmt;

/// Native ColPali / ColQwen2 multi-vector patch dimensionality.
pub const PATCH_DIM: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColpaliError {
    EmptyTenantId,
    EmptyAclGroup,
    InvalidFixture(String),
    CorruptPack(String),
}

impl fmt::Display for ColpaliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTenantId => write!(f, "tenant_id must be non-empty and control-free"),
            Self::EmptyAclGroup => write!(f, "acl_groups must be non-empty"),
            Self::InvalidFixture(msg) => write!(f, "invalid fixture: {msg}"),
            Self::CorruptPack(msg) => write!(f, "corrupt CPAL pack: {msg}"),
        }
    }
}

impl std::error::Error for ColpaliError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Modality {
    Prose,
    RasterFigure,
    RasterTable,
    MixedLayout,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prose => "prose",
            Self::RasterFigure => "raster_figure",
            Self::RasterTable => "raster_table",
            Self::MixedLayout => "mixed_layout",
        }
    }

    pub fn parse(s: &str) -> Result<Self, ColpaliError> {
        match s {
            "prose" => Ok(Self::Prose),
            "raster_figure" => Ok(Self::RasterFigure),
            "raster_table" => Ok(Self::RasterTable),
            "mixed_layout" => Ok(Self::MixedLayout),
            other => Err(ColpaliError::InvalidFixture(format!("unknown modality '{other}'"))),
        }
    }

    pub const ALL: [Modality; 4] =
        [Self::Prose, Self::RasterFigure, Self::RasterTable, Self::MixedLayout];
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessContext {
    pub tenant_id: String,
    pub acl_groups: Vec<String>,
}

impl AccessContext {
    pub fn validate(&self) -> Result<(), ColpaliError> {
        if self.tenant_id.trim().is_empty() || self.tenant_id.chars().any(char::is_control) {
            return Err(ColpaliError::EmptyTenantId);
        }
        if self.acl_groups.is_empty()
            || self
                .acl_groups
                .iter()
                .all(|g| g.trim().is_empty() || g.chars().any(char::is_control))
        {
            return Err(ColpaliError::EmptyAclGroup);
        }
        Ok(())
    }

    pub fn allows(&self, tenant_id: &str, acl_group: &str) -> bool {
        if self.tenant_id != tenant_id {
            return false;
        }
        self.acl_groups.iter().any(|g| g == acl_group)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageRecord {
    pub page_id: String,
    pub modality: Modality,
    pub tenant_id: String,
    pub acl_group: String,
    pub pdf_sha256: String,
    pub pdf_bytes_len: usize,
    pub pypdf_text: String,
    pub pdfplumber_text: String,
    pub thumb_w: usize,
    pub thumb_h: usize,
    pub pixels_rgb: Vec<u8>,
}

impl PageRecord {
    pub fn heap_meta_bytes(&self) -> usize {
        self.page_id.len()
            + self.tenant_id.len()
            + self.acl_group.len()
            + self.pdf_sha256.len()
            + std::mem::size_of::<Self>()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryCase {
    pub query_id: String,
    pub modality: Modality,
    pub access: AccessContext,
    pub query_text: String,
    pub gold_page_id: String,
    pub query_pixels_rgb: Vec<u8>,
    pub thumb_w: usize,
    pub thumb_h: usize,
}

#[derive(Debug, Clone)]
pub struct FixtureCorpus {
    pub schema_version: String,
    pub seed: u64,
    pub thumb_size: usize,
    pub pages: Vec<PageRecord>,
    pub queries: Vec<QueryCase>,
}

impl FixtureCorpus {
    pub fn from_json_str(raw: &str) -> Result<Self, ColpaliError> {
        let root = JsonVal::parse(raw).map_err(ColpaliError::InvalidFixture)?;
        let schema_version = req_str(&root, "schema_version")?.to_string();
        let seed = req_u64(&root, "seed")?;
        let thumb_size = req_u64(&root, "thumb_size")? as usize;

        let pages_arr = root
            .get("pages")
            .and_then(JsonVal::as_array)
            .ok_or_else(|| ColpaliError::InvalidFixture("missing pages array".to_string()))?;
        let mut pages = Vec::with_capacity(pages_arr.len());
        let mut seen_ids = BTreeSet::new();
        for item in pages_arr {
            let page_id = req_str(item, "page_id")?.to_string();
            if !seen_ids.insert(page_id.clone()) {
                return Err(ColpaliError::InvalidFixture(format!("duplicate page_id '{page_id}'")));
            }
            let w = req_u64(item, "thumb_w")? as usize;
            let h = req_u64(item, "thumb_h")? as usize;
            let pixels_rgb = decode_hex(req_str(item, "pixels_rgb_hex")?)?;
            if pixels_rgb.len() != w * h * 3 {
                return Err(ColpaliError::InvalidFixture(format!(
                    "page '{page_id}' expected {} RGB bytes, got {}",
                    w * h * 3,
                    pixels_rgb.len()
                )));
            }
            pages.push(PageRecord {
                page_id,
                modality: Modality::parse(req_str(item, "modality")?)?,
                tenant_id: req_str(item, "tenant_id")?.to_string(),
                acl_group: req_str(item, "acl_group")?.to_string(),
                pdf_sha256: req_str(item, "pdf_sha256")?.to_string(),
                pdf_bytes_len: req_u64(item, "pdf_bytes_len")? as usize,
                pypdf_text: req_str(item, "pypdf_text")?.to_string(),
                pdfplumber_text: req_str(item, "pdfplumber_text")?.to_string(),
                thumb_w: w,
                thumb_h: h,
                pixels_rgb,
            });
        }

        let queries_arr = root
            .get("queries")
            .and_then(JsonVal::as_array)
            .ok_or_else(|| ColpaliError::InvalidFixture("missing queries array".to_string()))?;
        let mut queries = Vec::with_capacity(queries_arr.len());
        for item in queries_arr {
            let query_id = req_str(item, "query_id")?.to_string();
            let pixels = decode_hex(req_str(item, "query_pixels_rgb_hex")?)?;
            if pixels.len() != thumb_size * thumb_size * 3 {
                return Err(ColpaliError::InvalidFixture(format!(
                    "query '{query_id}' pixel byte length mismatch"
                )));
            }
            queries.push(QueryCase {
                query_id,
                modality: Modality::parse(req_str(item, "modality")?)?,
                access: AccessContext {
                    tenant_id: req_str(item, "tenant_id")?.to_string(),
                    acl_groups: vec![req_str(item, "acl_group")?.to_string()],
                },
                query_text: req_str(item, "query_text")?.to_string(),
                gold_page_id: req_str(item, "gold_page_id")?.to_string(),
                query_pixels_rgb: pixels,
                thumb_w: thumb_size,
                thumb_h: thumb_size,
            });
        }

        Ok(Self { schema_version, seed, thumb_size, pages, queries })
    }

    pub fn canonical_fingerprint(&self) -> u32 {
        let mut h = Crc32::new();
        h.update(self.schema_version.as_bytes());
        h.update(&self.seed.to_le_bytes());
        for p in &self.pages {
            h.update(p.page_id.as_bytes());
            h.update(p.tenant_id.as_bytes());
            h.update(p.acl_group.as_bytes());
            h.update(p.pdf_sha256.as_bytes());
            h.update(p.pdfplumber_text.as_bytes());
            h.update(&p.pixels_rgb);
        }
        h.finalize()
    }
}

fn req_str<'a>(val: &'a JsonVal, key: &str) -> Result<&'a str, ColpaliError> {
    val.get(key)
        .and_then(JsonVal::as_str)
        .ok_or_else(|| ColpaliError::InvalidFixture(format!("missing string field '{key}'")))
}

fn req_u64(val: &JsonVal, key: &str) -> Result<u64, ColpaliError> {
    val.get(key)
        .and_then(JsonVal::as_u64)
        .ok_or_else(|| ColpaliError::InvalidFixture(format!("missing u64 field '{key}'")))
}

fn decode_hex(s: &str) -> Result<Vec<u8>, ColpaliError> {
    if !s.len().is_multiple_of(2) {
        return Err(ColpaliError::InvalidFixture("odd hex length".to_string()));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, ColpaliError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        other => Err(ColpaliError::InvalidFixture(format!("invalid hex char '{}'", other as char))),
    }
}

/// Standard IEEE 802.3 CRC32 (matches `zlib.crc32` / gzip).
#[derive(Debug, Clone)]
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    pub fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, data: &[u8]) {
        for &b in data {
            self.state ^= b as u32;
            for _ in 0..8 {
                let mask = (self.state & 1).wrapping_neg();
                self.state = (self.state >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }

    pub fn finalize(self) -> u32 {
        !self.state
    }
}

pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(data);
    c.finalize()
}

pub fn fnv1a64(bytes: &[u8], salt: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ salt;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

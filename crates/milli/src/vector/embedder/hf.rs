use candle_core::Tensor;
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig, DTYPE};
use candle_transformers::models::modernbert::{Config as ModernConfig, ModernBert};
use candle_transformers::models::xlm_roberta::{Config as XlmRobertaConfig, XLMRobertaModel};
use hf_hub::api::sync::{Api, ApiRepo};
use hf_hub::{Cache, Repo, RepoType};
use safetensors::SafeTensors;
use tokenizers::{PaddingParams, Tokenizer};

use super::EmbeddingCache;
use crate::vector::error::{EmbedError, NewEmbedderError};
use crate::vector::{DistributionShift, Embedding};

#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    Hash,
    PartialEq,
    Eq,
    serde::Deserialize,
    serde::Serialize,
    deserr::Deserr,
)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
#[deserr(rename_all = camelCase, deny_unknown_fields)]
enum WeightSource {
    #[default]
    Safetensors,
    Pytorch,
}

/// Inert embedder options for a hf embedder.
///
/// # Warning
///
/// This type is serialized in and deserialized from the DB, any modification should either go
/// through dumpless upgrade or be backward-compatible
#[derive(Debug, Clone, Hash, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct EmbedderOptions {
    pub model: String,
    pub revision: Option<String>,
    pub distribution: Option<DistributionShift>,
    #[serde(default)]
    pub pooling: OverridePooling,
}

#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    Hash,
    PartialEq,
    Eq,
    serde::Deserialize,
    serde::Serialize,
    utoipa::ToSchema,
    deserr::Deserr,
)]
#[deserr(rename_all = camelCase, deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub enum OverridePooling {
    UseModel,
    ForceCls,
    #[default]
    ForceMean,
}

impl EmbedderOptions {
    pub fn new() -> Self {
        Self {
            model: "BAAI/bge-base-en-v1.5".to_string(),
            revision: Some("617ca489d9e86b49b8167676d8220688b99db36e".into()),
            distribution: None,
            pooling: OverridePooling::UseModel,
        }
    }
}

impl Default for EmbedderOptions {
    fn default() -> Self {
        Self::new()
    }
}

enum ModelKind {
    Bert(BertModel),
    Modern(ModernBert),
    XlmRoberta(XLMRobertaModel),
}

/// Perform embedding of documents and queries
pub struct Embedder {
    model: ModelKind,
    tokenizer: Tokenizer,
    options: EmbedderOptions,
    dimensions: usize,
    pooling: Pooling,
    cache: EmbeddingCache,
    device: candle_core::Device,
    max_len: usize,
}

impl std::fmt::Debug for Embedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Embedder")
            .field("model", &self.options.model)
            .field("tokenizer", &self.tokenizer)
            .field("options", &self.options)
            .field("pooling", &self.pooling)
            .field("device", &self.device)
            .field("max_len", &self.max_len)
            .finish()
    }
}

// some models do not have the "model." prefix in their safetensors weights
fn change_tensor_names(
    weights_path: &std::path::Path,
) -> Result<std::path::PathBuf, NewEmbedderError> {
    let data = std::fs::read(weights_path)
        .map_err(|e| NewEmbedderError::safetensor_weight(candle_core::Error::Io(e)))?;

    let tensors = SafeTensors::deserialize(&data)
        .map_err(|e| NewEmbedderError::safetensor_weight(candle_core::Error::Msg(e.to_string())))?;

    let names = tensors.names();
    let has_model_prefix = names.iter().any(|n| n.starts_with("model."));

    if has_model_prefix {
        return Ok(weights_path.to_path_buf());
    }

    let fixed_path = weights_path.with_extension("fixed.safetensors");

    if fixed_path.exists() {
        return Ok(fixed_path);
    }

    let mut new_tensors = vec![];
    for name in names {
        let tensor_view = tensors.tensor(name).map_err(|e| {
            NewEmbedderError::safetensor_weight(candle_core::Error::Msg(e.to_string()))
        })?;

        let new_name = format!("model.{}", name);
        let data_offset = tensor_view.data();
        let shape = tensor_view.shape();
        let dtype = tensor_view.dtype();

        new_tensors.push((new_name, shape.to_vec(), dtype, data_offset));
    }

    use safetensors::tensor::TensorView;
    let views = new_tensors.iter().map(|(name, shape, dtype, data)| {
        (name.as_str(), TensorView::new(*dtype, shape.clone(), data).unwrap())
    });

    safetensors::serialize_to_file(views, None, &fixed_path)
        .map_err(|e| NewEmbedderError::safetensor_weight(candle_core::Error::Msg(e.to_string())))?;

    Ok(fixed_path)
}

#[derive(Clone, Copy, serde::Deserialize)]
struct PoolingConfig {
    #[serde(default)]
    pub pooling_mode_cls_token: bool,
    #[serde(default)]
    pub pooling_mode_mean_tokens: bool,
    #[serde(default)]
    pub pooling_mode_max_tokens: bool,
    #[serde(default)]
    pub pooling_mode_mean_sqrt_len_tokens: bool,
    #[serde(default)]
    pub pooling_mode_lasttoken: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub enum Pooling {
    #[default]
    Mean,
    Cls,
    Max,
    MeanSqrtLen,
    LastToken,
}
impl Pooling {
    fn override_with(&mut self, pooling: OverridePooling) {
        match pooling {
            OverridePooling::UseModel => {}
            OverridePooling::ForceCls => *self = Pooling::Cls,
            OverridePooling::ForceMean => *self = Pooling::Mean,
        }
    }
}

impl From<PoolingConfig> for Pooling {
    fn from(value: PoolingConfig) -> Self {
        if value.pooling_mode_cls_token {
            Self::Cls
        } else if value.pooling_mode_mean_tokens {
            Self::Mean
        } else if value.pooling_mode_lasttoken {
            Self::LastToken
        } else if value.pooling_mode_mean_sqrt_len_tokens {
            Self::MeanSqrtLen
        } else if value.pooling_mode_max_tokens {
            Self::Max
        } else {
            Self::default()
        }
    }
}

/// Where a model's files come from: the Hub (downloading into the cache on a miss), or the
/// local cache alone.
enum ModelFiles {
    Hub(ApiRepo),
    LocalCache(LocalModel),
}

/// A model in the local Hugging Face cache (`<cache>/models--org--name/snapshots/<commit>/…`).
///
/// The revision resolves through `refs/<revision>` when that file exists, as it does for a
/// branch or for anything this crate downloaded. A commit sha resolves to itself: the Python
/// `huggingface_hub` writes no ref for a revision that is already a commit.
struct LocalModel {
    repo_dir: std::path::PathBuf,
    revision: String,
    model: String,
}

impl LocalModel {
    fn new(cache: &Cache, repo: &Repo, model: &str) -> Self {
        Self {
            repo_dir: cache.path().join(repo.folder_name()),
            revision: repo.revision().to_string(),
            model: model.to_string(),
        }
    }

    fn get(&self, filename: &str) -> Option<std::path::PathBuf> {
        let commit = match std::fs::read_to_string(self.repo_dir.join("refs").join(&self.revision))
        {
            Ok(commit) => commit.trim().to_string(),
            Err(_) if is_commit(&self.revision) => self.revision.clone(),
            Err(_) => return None,
        };
        let path = self.repo_dir.join("snapshots").join(commit).join(filename);
        path.exists().then_some(path)
    }
}

fn is_commit(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

impl ModelFiles {
    fn get(&self, filename: &str) -> std::result::Result<std::path::PathBuf, NewEmbedderError> {
        match self {
            ModelFiles::Hub(api) => api.get(filename).map_err(NewEmbedderError::api_get),
            ModelFiles::LocalCache(local) => local
                .get(filename)
                .ok_or_else(|| NewEmbedderError::not_in_local_cache(local.model.clone(), filename)),
        }
    }

    /// A file a model may legitimately not have.
    fn get_optional(
        &self,
        filename: &str,
    ) -> std::result::Result<Option<std::path::PathBuf>, NewEmbedderError> {
        match self {
            ModelFiles::Hub(api) => match api.get(filename) {
                Ok(path) => Ok(Some(path)),
                Err(hf_hub::api::sync::ApiError::RequestError(error))
                    if matches!(*error, danger_ureq::Error::Status(404, _)) =>
                {
                    // the file simply doesn't exist
                    Ok(None)
                }
                Err(error) => Err(NewEmbedderError::api_get(error)),
            },
            ModelFiles::LocalCache(local) => {
                let path = local.get(filename);
                if path.is_none() {
                    tracing::warn!(
                        model = local.model,
                        filename,
                        "not in the local Hugging Face cache, using the default for it"
                    );
                }
                Ok(path)
            }
        }
    }
}

impl Embedder {
    /// Under a local-only [`IpPolicy`](http_client::policy::IpPolicy) (private mode) the model
    /// is read from the local Hugging Face cache (`HF_HOME`) and nothing is downloaded.
    pub fn new(
        options: EmbedderOptions,
        cache_cap: usize,
        ip_policy: &http_client::policy::IpPolicy,
    ) -> std::result::Result<Self, NewEmbedderError> {
        let device = match candle_core::Device::cuda_if_available(0) {
            Ok(device) => device,
            Err(error) => {
                tracing::warn!("could not initialize CUDA device for Hugging Face embedder, defaulting to CPU: {}", error);
                candle_core::Device::Cpu
            }
        };
        let repo = match options.revision.clone() {
            Some(revision) => Repo::with_revision(options.model.clone(), RepoType::Model, revision),
            None => Repo::model(options.model.clone()),
        };
        let (config_filename, tokenizer_filename, weights_filename, weight_source, pooling) = {
            let files = if ip_policy.is_local_only() {
                ModelFiles::LocalCache(LocalModel::new(&Cache::default(), &repo, &options.model))
            } else {
                let api = Api::new().map_err(NewEmbedderError::new_api_fail)?;
                ModelFiles::Hub(api.repo(repo))
            };
            let config = files.get("config.json")?;
            let tokenizer = files.get("tokenizer.json")?;
            let (weights, source) = match files.get("model.safetensors") {
                Ok(filename) => (filename, WeightSource::Safetensors),
                Err(_) => (files.get("pytorch_model.bin")?, WeightSource::Pytorch),
            };

            let pooling = files.get_optional("1_Pooling/config.json")?;
            let mut pooling: Pooling = match pooling {
                Some(pooling_filename) => {
                    let pooling = std::fs::read_to_string(&pooling_filename).map_err(|inner| {
                        NewEmbedderError::open_pooling_config(pooling_filename.clone(), inner)
                    })?;

                    let pooling: PoolingConfig =
                        serde_json::from_str(&pooling).map_err(|inner| {
                            NewEmbedderError::deserialize_pooling_config(
                                options.model.clone(),
                                pooling_filename,
                                inner,
                            )
                        })?;
                    pooling.into()
                }
                None => Pooling::default(),
            };

            pooling.override_with(options.pooling);

            (config, tokenizer, weights, source, pooling)
        };

        let config_str = std::fs::read_to_string(&config_filename)
            .map_err(|inner| NewEmbedderError::open_config(config_filename.clone(), inner))?;

        let cfg_val: serde_json::Value = match serde_json::from_str(&config_str) {
            Ok(v) => v,
            Err(inner) => {
                return Err(NewEmbedderError::deserialize_config(
                    options.model.clone(),
                    config_str.clone(),
                    config_filename.clone(),
                    inner,
                ));
            }
        };

        let model_type = cfg_val.get("model_type").and_then(|v| v.as_str()).unwrap_or_default();
        let arch_arr = cfg_val.get("architectures").and_then(|v| v.as_array());
        let has_arch = |needle: &str| {
            model_type.eq_ignore_ascii_case(needle)
                || arch_arr.is_some_and(|arr| {
                    arr.iter().filter_map(|v| v.as_str()).any(|s| s.to_lowercase().contains(needle))
                })
        };

        let is_modern = has_arch("modernbert");
        let is_xlm_roberta = has_arch("xlm-roberta") || has_arch("xlm_roberta");
        tracing::debug!(is_modern, is_xlm_roberta, model_type, "detected HF architecture");

        let mut tokenizer = Tokenizer::from_file(&tokenizer_filename)
            .map_err(|inner| NewEmbedderError::open_tokenizer(tokenizer_filename, inner))?;

        let weights_filename = if is_modern && weight_source == WeightSource::Safetensors {
            change_tensor_names(&weights_filename)?
        } else {
            weights_filename
        };

        let vb = match weight_source {
            WeightSource::Pytorch => VarBuilder::from_pth(&weights_filename, DTYPE, &device)
                .map_err(NewEmbedderError::pytorch_weight)?,
            WeightSource::Safetensors => unsafe {
                VarBuilder::from_mmaped_safetensors(&[weights_filename], DTYPE, &device)
                    .map_err(NewEmbedderError::safetensor_weight)?
            },
        };

        tracing::debug!(model = options.model, weight=?weight_source, pooling=?pooling, "model config");

        // max length from config, fallback to 512
        let max_len =
            cfg_val.get("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(512) as usize;

        let model = if is_modern {
            let config: ModernConfig = serde_json::from_str(&config_str).map_err(|inner| {
                NewEmbedderError::deserialize_config(
                    options.model.clone(),
                    config_str.clone(),
                    config_filename.clone(),
                    inner,
                )
            })?;
            ModelKind::Modern(ModernBert::load(vb, &config).map_err(NewEmbedderError::load_model)?)
        } else if is_xlm_roberta {
            let config: XlmRobertaConfig = serde_json::from_str(&config_str).map_err(|inner| {
                NewEmbedderError::deserialize_config(
                    options.model.clone(),
                    config_str.clone(),
                    config_filename.clone(),
                    inner,
                )
            })?;
            ModelKind::XlmRoberta(
                XLMRobertaModel::new(&config, vb).map_err(NewEmbedderError::load_model)?,
            )
        } else {
            let config: BertConfig = serde_json::from_str(&config_str).map_err(|inner| {
                NewEmbedderError::deserialize_config(
                    options.model.clone(),
                    config_str.clone(),
                    config_filename.clone(),
                    inner,
                )
            })?;
            ModelKind::Bert(BertModel::load(vb, &config).map_err(NewEmbedderError::load_model)?)
        };

        if let Some(pp) = tokenizer.get_padding_mut() {
            pp.strategy = tokenizers::PaddingStrategy::BatchLongest
        } else {
            let pp = PaddingParams {
                strategy: tokenizers::PaddingStrategy::BatchLongest,
                ..Default::default()
            };
            tokenizer.with_padding(Some(pp));
        }

        let mut this = Self {
            model,
            tokenizer,
            options,
            dimensions: 0,
            pooling,
            cache: EmbeddingCache::new(cache_cap),
            device,
            max_len,
        };

        let embeddings = this
            .embed(vec!["test".into()])
            .map_err(NewEmbedderError::could_not_determine_dimension)?;
        this.dimensions = embeddings.first().unwrap().len();

        Ok(this)
    }

    pub fn embed(&self, texts: Vec<String>) -> std::result::Result<Vec<Embedding>, EmbedError> {
        texts.into_iter().map(|text| self.embed_one(&text)).collect()
    }

    fn pooling(embeddings: Tensor, pooling: Pooling) -> Result<Tensor, EmbedError> {
        match pooling {
            Pooling::Mean => Self::mean_pooling(embeddings),
            Pooling::Cls => Self::cls_pooling(embeddings),
            Pooling::Max => Self::max_pooling(embeddings),
            Pooling::MeanSqrtLen => Self::mean_sqrt_pooling(embeddings),
            Pooling::LastToken => Self::last_token_pooling(embeddings),
        }
    }

    fn cls_pooling(embeddings: Tensor) -> Result<Tensor, EmbedError> {
        embeddings.get_on_dim(1, 0).map_err(EmbedError::tensor_value)
    }

    fn mean_sqrt_pooling(embeddings: Tensor) -> Result<Tensor, EmbedError> {
        let (_n_sentence, n_tokens, _hidden_size) =
            embeddings.dims3().map_err(EmbedError::tensor_shape)?;

        (embeddings.sum(1).map_err(EmbedError::tensor_value)? / (n_tokens as f64).sqrt())
            .map_err(EmbedError::tensor_shape)
    }

    fn mean_pooling(embeddings: Tensor) -> Result<Tensor, EmbedError> {
        let (_n_sentence, n_tokens, _hidden_size) =
            embeddings.dims3().map_err(EmbedError::tensor_shape)?;

        (embeddings.sum(1).map_err(EmbedError::tensor_value)? / (n_tokens as f64))
            .map_err(EmbedError::tensor_shape)
    }

    fn max_pooling(embeddings: Tensor) -> Result<Tensor, EmbedError> {
        embeddings.max(1).map_err(EmbedError::tensor_shape)
    }

    fn last_token_pooling(embeddings: Tensor) -> Result<Tensor, EmbedError> {
        let (_n_sentence, n_tokens, _hidden_size) =
            embeddings.dims3().map_err(EmbedError::tensor_shape)?;

        embeddings.get_on_dim(1, n_tokens - 1).map_err(EmbedError::tensor_value)
    }

    pub fn embed_one(&self, text: &str) -> std::result::Result<Embedding, EmbedError> {
        let tokens = self.tokenizer.encode(text, true).map_err(EmbedError::tokenize)?;
        let token_ids = tokens.get_ids();
        let token_ids =
            if token_ids.len() > self.max_len { &token_ids[..self.max_len] } else { token_ids };
        let token_ids = Tensor::new(token_ids, &self.device).map_err(EmbedError::tensor_shape)?;
        let token_ids = Tensor::stack(&[token_ids], 0).map_err(EmbedError::tensor_shape)?;

        let embeddings = match &self.model {
            ModelKind::Bert(model) => {
                let token_type_ids = token_ids.zeros_like().map_err(EmbedError::tensor_shape)?;
                model
                    .forward(&token_ids, &token_type_ids, None)
                    .map_err(EmbedError::model_forward)?
            }
            ModelKind::Modern(model) => {
                let mut mask_vec = tokens.get_attention_mask().to_vec();
                if mask_vec.len() > self.max_len {
                    mask_vec.truncate(self.max_len);
                }
                let mask = Tensor::new(mask_vec.as_slice(), &self.device)
                    .map_err(EmbedError::tensor_shape)?;
                let mask = Tensor::stack(&[mask], 0).map_err(EmbedError::tensor_shape)?;
                model.forward(&token_ids, &mask).map_err(EmbedError::model_forward)?
            }
            ModelKind::XlmRoberta(model) => {
                let mut mask_vec = tokens.get_attention_mask().to_vec();
                if mask_vec.len() > self.max_len {
                    mask_vec.truncate(self.max_len);
                }
                let mask = Tensor::new(mask_vec.as_slice(), &self.device)
                    .map_err(EmbedError::tensor_shape)?;
                let mask = Tensor::stack(&[mask], 0).map_err(EmbedError::tensor_shape)?;
                let token_type_ids = token_ids.zeros_like().map_err(EmbedError::tensor_shape)?;
                model
                    .forward(&token_ids, &mask, &token_type_ids, None, None, None)
                    .map_err(EmbedError::model_forward)?
            }
        };

        let embedding = Self::pooling(embeddings, self.pooling)?;

        let embedding = embedding.squeeze(0).map_err(EmbedError::tensor_shape)?;
        let embedding: Embedding = embedding.to_vec1().map_err(EmbedError::tensor_shape)?;
        Ok(embedding)
    }

    pub fn embed_index(
        &self,
        text_chunks: Vec<Vec<String>>,
    ) -> std::result::Result<Vec<Vec<Embedding>>, EmbedError> {
        text_chunks.into_iter().map(|prompts| self.embed(prompts)).collect()
    }

    pub fn chunk_count_hint(&self) -> usize {
        1
    }

    pub fn prompt_count_in_chunk_hint(&self) -> usize {
        std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8)
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    pub fn distribution(&self) -> Option<DistributionShift> {
        self.options.distribution.or_else(|| {
            if self.options.model == "BAAI/bge-base-en-v1.5" {
                Some(DistributionShift {
                    current_mean: ordered_float::OrderedFloat(0.85),
                    current_sigma: ordered_float::OrderedFloat(0.1),
                })
            } else {
                None
            }
        })
    }

    pub(crate) fn embed_index_ref(&self, texts: &[&str]) -> Result<Vec<Embedding>, EmbedError> {
        texts.iter().map(|text| self.embed_one(text)).collect()
    }

    pub(super) fn cache(&self) -> &EmbeddingCache {
        &self.cache
    }
}

#[cfg(test)]
mod test {
    use hf_hub::{Cache, Repo};

    use super::{LocalModel, ModelFiles};
    use crate::vector::error::NewEmbedderErrorKind;

    fn local(cache_dir: &std::path::Path, model: &str) -> ModelFiles {
        let cache = Cache::new(cache_dir.to_path_buf());
        ModelFiles::LocalCache(LocalModel::new(&cache, &Repo::model(model.to_string()), model))
    }

    #[test]
    fn local_cache_miss_is_an_error_naming_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let err = local(dir.path(), "BAAI/bge-small-en-v1.5").get("config.json").unwrap_err();
        assert!(matches!(
            &err.kind,
            NewEmbedderErrorKind::NotInLocalCache { model, filename }
                if model == "BAAI/bge-small-en-v1.5" && filename == "config.json"
        ));
        assert!(err.to_string().contains("never downloads"), "{err}");
    }

    #[test]
    fn local_cache_hit_returns_the_cached_file() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--BAAI--bge-small-en-v1.5");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "abc123").unwrap();
        let snapshot = repo.join("snapshots/abc123");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), "{}").unwrap();

        let files = local(dir.path(), "BAAI/bge-small-en-v1.5");
        assert_eq!(files.get("config.json").unwrap(), snapshot.join("config.json"));
        // an optional file that is absent is not an error
        assert_eq!(files.get_optional("1_Pooling/config.json").unwrap(), None);
    }

    #[test]
    fn local_cache_resolves_a_commit_revision_without_a_ref() {
        // the layout `huggingface_hub` leaves for `revision=<commit sha>`: a snapshot, no ref
        let commit = "617ca489d9e86b49b8167676d8220688b99db36e";
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("models--BAAI--bge-base-en-v1.5/snapshots").join(commit);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), "{}").unwrap();

        let cache = Cache::new(dir.path().to_path_buf());
        let repo = Repo::with_revision(
            "BAAI/bge-base-en-v1.5".to_string(),
            hf_hub::RepoType::Model,
            commit.to_string(),
        );
        let files = ModelFiles::LocalCache(LocalModel::new(&cache, &repo, "BAAI/bge-base-en-v1.5"));
        assert_eq!(files.get("config.json").unwrap(), snapshot.join("config.json"));
    }
}

//! `/memory`: private and organizational memory, scoped to the caller.
//!
//! A memory is a passage of text with the source it came from. It is either **private** —
//! visible to the API key that wrote it and to no one else — or **org** — the organization's
//! shared facts, readable by every key holding `memory.read` and writable only with
//! `memory.org.write`.
//!
//! Every record lives in the [`MEMORY_INDEX_UID`] index, an ordinary index that API keys
//! cannot reach through `/indexes` (see `search_auth::AuthFilter`). These routes are the only
//! way a key reads or writes it, and they decide the owner and the visibility themselves:
//!
//! - the owner is the calling key, never a field of the request;
//! - a record's id is derived from its scope, its owner (private only) and the caller's key
//!   for it, so a key cannot address — let alone overwrite or delete — another key's record;
//! - every read carries a filter the caller cannot remove: org records, and private records
//!   owned by the caller.
//!
//! Which embedder memory uses is the operator's choice alone (`/memory/settings`, master key):
//! an embedder receives the text of every memory, so choosing one is choosing where every
//! private memory is sent.
//!
//! Nothing here logs a record's text, its source, or a query.

use std::collections::{BTreeMap, BTreeSet};

use actix_web::web::{self, Data};
use actix_web::{HttpRequest, HttpResponse};
use deserr::actix_web::{AwebJson, AwebQueryParameter};
use deserr::Deserr;
use index_scheduler::filter::filter_into_index_filter;
use index_scheduler::IndexScheduler;
use search_auth::{AuthController, Principal};
use search_types::deserr::query_params::Param;
use search_types::deserr::{DeserrJsonError, DeserrQueryParamError};
use search_types::error::deserr_codes::*;
use search_types::error::{Code, ResponseError};
use search_types::keys::{actions, Action};
use search_types::memory::MEMORY_INDEX_UID;
use search_types::milli::progress::Progress;
use search_types::milli::update::{IndexDocumentsMethod, MissingDocumentPolicy, Setting};
use search_types::milli::FilterableAttributesRule;
use search_types::settings::{SecretPolicy, SettingEmbeddingSettings, Settings, Unchecked};
use search_types::tasks::KindWithContent;
use search_types::Document;
use serde::Serialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::extractors::authentication::policies::ActionPolicy;
use crate::extractors::authentication::{AuthenticationError, GuardedData};
use crate::routes::indexes::documents::retrieve_documents;
use crate::routes::indexes::search::search_kind;
use crate::routes::indexes::settings::validate_settings;
use crate::routes::{PaginationView, SummarizedTaskView};
use crate::search::{
    parse_filter, perform_search, HybridQuery, RetrieveVectors, SearchParams, SearchQuery,
    DEFAULT_CROP_LENGTH, DEFAULT_CROP_MARKER, DEFAULT_HIGHLIGHT_POST_TAG,
    DEFAULT_HIGHLIGHT_PRE_TAG, DEFAULT_SEARCH_LIMIT, DEFAULT_SEARCH_OFFSET,
};
use crate::search_queue::SearchQueue;

#[routes::routes(
    routes(
        "/documents" => [post(write_memories), get(list_memories)],
        "/documents/delete" => post(delete_memories),
        "/search" => post(search_memories),
        "/settings" => [get(get_memory_settings), patch(update_memory_settings)],
    ),
    tag = "Memory",
    tags((
        name = "Memory",
        description = "Private and organizational memory: each API key reads its own private memories and the organization's shared ones, and nothing else.",
    ))
)]
pub struct MemoryApi;

/// The longest key a caller may give a memory.
const MAX_KEY_LENGTH: usize = 512;

/// Who may see a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserr, Serialize, ToSchema)]
#[deserr(rename_all = camelCase)]
#[serde(rename_all = "camelCase")]
pub enum Scope {
    /// Only the API key that wrote it.
    Private,
    /// Every API key with `memory.read`; written only with `memory.org.write`.
    Org,
}

impl Scope {
    fn as_str(self) -> &'static str {
        match self {
            Scope::Private => "private",
            Scope::Org => "org",
        }
    }
}

/// Where a memory's text came from.
#[derive(Debug, Clone, Deserr, Serialize, ToSchema)]
#[deserr(error = DeserrJsonError<InvalidMemorySource>, rename_all = camelCase, deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
#[schema(rename_all = "camelCase")]
pub struct MemorySource {
    /// The reference the text was read from: a path, a URL, a message id.
    pub uri: String,
    /// Media type of the source, e.g. `text/markdown`.
    #[deserr(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    /// When the source was last modified, RFC 3339.
    #[deserr(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modified_at: Option<String>,
    /// Hash of the whole source, as the caller computed it (e.g. `sha256:…`).
    #[deserr(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    /// Byte offset of this text within the source.
    #[deserr(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// Length in bytes of this text within the source.
    #[deserr(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub length: Option<u64>,
}

/// One memory to write. Writing a key that already exists in the same scope replaces it.
#[derive(Debug, Deserr, ToSchema)]
#[deserr(error = DeserrJsonError, rename_all = camelCase, deny_unknown_fields)]
#[schema(rename_all = "camelCase")]
pub struct MemoryInput {
    /// The caller's own stable identifier for this memory (e.g. `notes/standup.md#2`).
    /// Writing the same key again replaces the memory: that is how an edit or a re-indexed
    /// source lands.
    #[deserr(error = DeserrJsonError<InvalidMemoryKey>)]
    pub key: String,
    /// `private` or `org`.
    #[deserr(error = DeserrJsonError<InvalidMemoryScope>)]
    pub scope: Scope,
    /// The text to remember and search.
    #[deserr(error = DeserrJsonError<InvalidMemoryText>)]
    pub text: String,
    /// Where the text came from. Returned with every hit, as its citation.
    #[deserr(error = DeserrJsonError<InvalidMemorySource>)]
    pub source: MemorySource,
    /// Any JSON object the caller wants back with the memory.
    #[deserr(default, error = DeserrJsonError<InvalidMemoryMeta>)]
    #[schema(value_type = Option<Object>)]
    pub meta: Option<Value>,
}

/// Memories to delete, by the keys they were written with.
#[derive(Debug, Deserr, ToSchema)]
#[deserr(error = DeserrJsonError, rename_all = camelCase, deny_unknown_fields)]
#[schema(rename_all = "camelCase")]
pub struct MemoryDeletion {
    #[deserr(error = DeserrJsonError<InvalidMemoryScope>)]
    pub scope: Scope,
    #[deserr(error = DeserrJsonError<InvalidMemoryKey>)]
    pub keys: Vec<String>,
}

/// A search over the memories the caller may see.
#[derive(Debug, Deserr, ToSchema)]
#[deserr(error = DeserrJsonError, rename_all = camelCase, deny_unknown_fields)]
#[schema(rename_all = "camelCase")]
pub struct MemorySearch {
    #[deserr(default, error = DeserrJsonError<InvalidSearchQ>)]
    pub q: Option<String>,
    /// Only this scope. Both visible scopes when absent.
    #[deserr(default, error = DeserrJsonError<InvalidMemoryScope>)]
    pub scope: Option<Scope>,
    #[deserr(default = DEFAULT_SEARCH_OFFSET(), error = DeserrJsonError<InvalidSearchOffset>)]
    pub offset: usize,
    #[deserr(default = DEFAULT_SEARCH_LIMIT(), error = DeserrJsonError<InvalidSearchLimit>)]
    pub limit: usize,
    /// Semantic search with an embedder configured on the memory index.
    #[deserr(default, error = DeserrJsonError<InvalidSearchHybridQuery>)]
    pub hybrid: Option<HybridQuery>,
}

/// A page of the memories the caller may see.
#[derive(Debug, Deserr)]
#[deserr(error = DeserrQueryParamError, rename_all = camelCase, deny_unknown_fields)]
pub struct ListMemories {
    #[deserr(default, error = DeserrQueryParamError<InvalidMemoryScope>)]
    pub scope: Option<Scope>,
    #[deserr(default, error = DeserrQueryParamError<InvalidDocumentOffset>)]
    pub offset: Param<usize>,
    #[deserr(default = Param(crate::routes::PAGINATION_DEFAULT_LIMIT), error = DeserrQueryParamError<InvalidDocumentLimit>)]
    pub limit: Param<usize>,
}

/// Search results: each hit is a memory with its source, which is its citation.
#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct MemorySearchResult {
    #[schema(value_type = Vec<Object>)]
    pub hits: Vec<Document>,
    pub query: String,
    pub offset: usize,
    pub limit: usize,
    pub estimated_total_hits: usize,
    /// Number of hits found semantically. `0` with `hybrid` set means the embedder failed and
    /// the results are keyword results only; nothing is sent elsewhere instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic_hit_count: Option<u32>,
    pub processing_time_ms: u128,
}

/// The principal as stored in `owner`.
fn owner(principal: Principal) -> String {
    match principal {
        Principal::Master => "master".to_string(),
        Principal::Key(uid) => uid.to_string(),
    }
}

/// The id a memory is stored under. Private ids include the owner, so two keys writing the
/// same key name write two memories, and neither can name the other's.
fn memory_id(scope: Scope, owner: &str, key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(scope.as_str().as_bytes());
    hasher.update([0]);
    if scope == Scope::Private {
        hasher.update(owner.as_bytes());
    }
    hasher.update([0]);
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    digest[..16].iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The filter every read carries: what this principal may see, optionally narrowed to a scope.
fn visibility_filter(principal: Principal, scope: Option<Scope>) -> String {
    // A principal is "master" or a UUID; neither can contain a quote.
    let owner = owner(principal);
    let private = format!("(scope = \"private\" AND owner = \"{owner}\")");
    match scope {
        Some(Scope::Private) => private,
        Some(Scope::Org) => "scope = \"org\"".to_string(),
        None => format!("scope = \"org\" OR {private}"),
    }
}

/// Memory needs to know who is asking. Without a master key every request is anonymous and
/// there is no one to keep a private memory from.
fn require_master_key(auth: &AuthController) -> Result<(), ResponseError> {
    if auth.get_master_key().is_none() {
        return Err(AuthenticationError::MissingMasterKey.into());
    }
    Ok(())
}

/// Org writes need `memory.org.write` on top of `memory.write`.
fn require_scope_write(
    auth: &AuthController,
    principal: Principal,
    scope: Scope,
) -> Result<(), ResponseError> {
    let allowed = match (principal, scope) {
        (Principal::Master, _) | (_, Scope::Private) => true,
        (Principal::Key(uid), Scope::Org) => {
            auth.is_key_authorized(uid, Action::MemoryOrgWrite, None).unwrap_or(false)
        }
    };
    if allowed {
        Ok(())
    } else {
        let mut error = ResponseError::from(AuthenticationError::InvalidToken);
        error.message.push_str(" Writing `org` memory requires the `memory.org.write` action.");
        Err(error)
    }
}

fn invalid(code: Code, message: impl Into<String>) -> ResponseError {
    ResponseError::from_msg(message.into(), code)
}

fn validate_key(key: &str) -> Result<(), ResponseError> {
    if key.is_empty() || key.chars().count() > MAX_KEY_LENGTH {
        return Err(invalid(
            Code::InvalidMemoryKey,
            format!("A memory `key` must be between 1 and {MAX_KEY_LENGTH} characters."),
        ));
    }
    Ok(())
}

/// The document a memory is stored as.
fn to_document(input: MemoryInput, owner: &str, now: &str) -> Result<Value, ResponseError> {
    let MemoryInput { key, scope, text, source, meta } = input;
    validate_key(&key)?;
    if text.trim().is_empty() {
        return Err(invalid(Code::InvalidMemoryText, "A memory `text` must not be empty."));
    }
    if source.uri.trim().is_empty() {
        return Err(invalid(Code::InvalidMemorySource, "A memory `source.uri` must not be empty."));
    }
    if let Some(modified_at) = &source.modified_at {
        OffsetDateTime::parse(modified_at, &Rfc3339).map_err(|_| {
            invalid(Code::InvalidMemorySource, "`source.modifiedAt` must be an RFC 3339 date.")
        })?;
    }
    if !matches!(meta, None | Some(Value::Object(_))) {
        return Err(invalid(Code::InvalidMemoryMeta, "A memory `meta` must be a JSON object."));
    }
    let text_hash = Sha256::digest(text.as_bytes());
    let text_hash: String = text_hash.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(json!({
        "id": memory_id(scope, owner, &key),
        "key": key,
        "scope": scope,
        "owner": owner,
        "text": text,
        "source": source,
        "textHash": format!("sha256:{text_hash}"),
        "meta": meta.unwrap_or_else(|| Value::Object(Map::new())),
        "updatedAt": now,
    }))
}

/// A search hit: the memory with its provenance (`owner`, `textHash`, `updatedAt`), without
/// its internal id.
fn to_hit(mut document: Document) -> Document {
    document.remove("id");
    document
}

/// A listed memory, in exactly the shape `POST /memory/documents` takes, so that writing a
/// listing back restores it.
fn to_input(document: Document) -> Document {
    document
        .into_iter()
        .filter(|(field, _)| matches!(field.as_str(), "key" | "scope" | "text" | "source" | "meta"))
        .collect()
}

/// Creates the memory index on first write, with the attributes the visibility filter needs.
/// Later settings changes (an embedder, say) are the operator's, through the master key.
fn ensure_memory_index(index_scheduler: &IndexScheduler) -> Result<(), ResponseError> {
    if index_scheduler.index_exists(MEMORY_INDEX_UID)? {
        return Ok(());
    }
    let settings = Settings::<Unchecked> {
        searchable_attributes: Setting::Set(vec!["text".to_string()]).into(),
        filterable_attributes: Setting::Set(vec![
            FilterableAttributesRule::Field("scope".to_string()),
            FilterableAttributesRule::Field("owner".to_string()),
        ]),
        ..Default::default()
    };
    index_scheduler.register(
        KindWithContent::SettingsUpdate {
            index_uid: MEMORY_INDEX_UID.to_string(),
            new_settings: Box::new(settings),
            is_deletion: false,
            allow_index_creation: true,
        },
        None,
        false,
    )?;
    Ok(())
}

/// Write memories
///
/// Write or replace memories. Each one is stored with the calling key as its owner.
/// `org` memories need the `memory.org.write` action as well.
#[routes::path(
    security(("Bearer" = ["memory.write", "memory.*", "*"])),
    request_body = [MemoryInput],
    responses(
        (status = 202, description = "The memories are being written.", body = SummarizedTaskView, content_type = "application/json"),
        (status = 401, description = "The authorization header is missing.", body = ResponseError, content_type = "application/json"),
    )
)]
pub async fn write_memories(
    index_scheduler: GuardedData<ActionPolicy<{ actions::MEMORY_WRITE }>, Data<IndexScheduler>>,
    auth: Data<AuthController>,
    body: AwebJson<Vec<MemoryInput>, DeserrJsonError>,
) -> Result<HttpResponse, ResponseError> {
    require_master_key(&auth)?;
    let principal = index_scheduler.filters().principal();
    let inputs = body.into_inner();
    if inputs.is_empty() {
        return Err(invalid(Code::BadRequest, "Send at least one memory."));
    }
    for input in &inputs {
        require_scope_write(&auth, principal, input.scope)?;
    }

    let owner = owner(principal);
    let now = OffsetDateTime::now_utc().format(&Rfc3339).expect("a valid date");
    let documents = inputs
        .into_iter()
        .map(|input| to_document(input, &owner, &now))
        .collect::<Result<Vec<_>, _>>()?;

    let task = tokio::task::spawn_blocking(move || -> Result<_, ResponseError> {
        ensure_memory_index(&index_scheduler)?;

        let (uuid, mut update_file) = index_scheduler.queue.create_update_file(false)?;
        let written = (|| -> Result<(), ResponseError> {
            for document in &documents {
                serde_json::to_writer(&mut update_file, document)
                    .map_err(|e| ResponseError::from_msg(e.to_string(), Code::Internal))?;
            }
            update_file.persist()?;
            Ok(())
        })();
        if let Err(error) = written {
            let _ = index_scheduler.queue.delete_update_file(uuid);
            return Err(error);
        }

        let task = KindWithContent::DocumentAdditionOrUpdate {
            method: IndexDocumentsMethod::ReplaceDocuments,
            content_file: uuid,
            documents_count: documents.len() as u64,
            primary_key: Some("id".to_string()),
            allow_index_creation: true,
            index_uid: MEMORY_INDEX_UID.to_string(),
            on_missing_document: MissingDocumentPolicy::Create,
        };
        match index_scheduler.register(task, None, false) {
            Ok(task) => Ok(SummarizedTaskView::from(task)),
            Err(error) => {
                let _ = index_scheduler.queue.delete_update_file(uuid);
                Err(error.into())
            }
        }
    })
    .await??;

    Ok(HttpResponse::Accepted().json(task))
}

/// Delete memories
///
/// Delete memories by the keys they were written with. A key can only delete its own private
/// memories; deleting `org` memories needs the `memory.org.write` action.
#[routes::path(
    security(("Bearer" = ["memory.write", "memory.*", "*"])),
    request_body = MemoryDeletion,
    responses(
        (status = 202, description = "The memories are being deleted.", body = SummarizedTaskView, content_type = "application/json"),
        (status = 401, description = "The authorization header is missing.", body = ResponseError, content_type = "application/json"),
    )
)]
pub async fn delete_memories(
    index_scheduler: GuardedData<ActionPolicy<{ actions::MEMORY_WRITE }>, Data<IndexScheduler>>,
    auth: Data<AuthController>,
    body: AwebJson<MemoryDeletion, DeserrJsonError>,
) -> Result<HttpResponse, ResponseError> {
    require_master_key(&auth)?;
    let principal = index_scheduler.filters().principal();
    let MemoryDeletion { scope, keys } = body.into_inner();
    require_scope_write(&auth, principal, scope)?;
    if keys.is_empty() {
        return Err(invalid(Code::InvalidMemoryKey, "Send at least one key to delete."));
    }
    let owner = owner(principal);
    let documents_ids = keys
        .iter()
        .map(|key| validate_key(key).map(|()| memory_id(scope, &owner, key)))
        .collect::<Result<Vec<_>, _>>()?;

    let task = tokio::task::spawn_blocking(move || {
        index_scheduler.register(
            KindWithContent::DocumentDeletion {
                index_uid: MEMORY_INDEX_UID.to_string(),
                documents_ids,
            },
            None,
            false,
        )
    })
    .await??;

    Ok(HttpResponse::Accepted().json(SummarizedTaskView::from(task)))
}

/// List memories
///
/// Page through every memory the caller may see — its own private memories and the
/// organization's — in the shape they were written in. Writing the pages back restores them.
#[routes::path(
    security(("Bearer" = ["memory.read", "memory.*", "*"])),
    responses(
        (status = 200, description = "A page of memories.", body = PaginationView<serde_json::Value>, content_type = "application/json"),
        (status = 401, description = "The authorization header is missing.", body = ResponseError, content_type = "application/json"),
    )
)]
pub async fn list_memories(
    index_scheduler: GuardedData<ActionPolicy<{ actions::MEMORY_READ }>, Data<IndexScheduler>>,
    auth: Data<AuthController>,
    params: AwebQueryParameter<ListMemories, DeserrQueryParamError>,
) -> Result<HttpResponse, ResponseError> {
    require_master_key(&auth)?;
    let principal = index_scheduler.filters().principal();
    let ListMemories { scope, offset, limit } = params.into_inner();
    let (offset, limit) = (offset.0, limit.0);

    let page = tokio::task::spawn_blocking(move || -> Result<_, ResponseError> {
        if !index_scheduler.index_exists(MEMORY_INDEX_UID)? {
            return Ok(PaginationView::new(offset, limit, 0, Vec::new()));
        }
        let index = index_scheduler.index(MEMORY_INDEX_UID)?;
        let rtxn = index.read_txn()?;
        let filter = Value::String(visibility_filter(principal, scope));
        let filter = parse_filter(&filter, Code::Internal, index_scheduler.features())?
            .map(|filter| {
                filter_into_index_filter(
                    filter,
                    &index,
                    &rtxn,
                    &index_scheduler,
                    &Progress::default(),
                    MEMORY_INDEX_UID,
                )
            })
            .transpose()?;
        let (total, documents) = retrieve_documents(
            &index,
            &rtxn,
            offset,
            limit,
            None,
            filter,
            None::<Vec<String>>,
            RetrieveVectors::Hide,
            None,
        )?;
        let documents = documents.into_iter().map(to_input).collect();
        Ok(PaginationView::new(offset, limit, total as usize, documents))
    })
    .await??;

    Ok(HttpResponse::Ok().json(page))
}

/// Search memories
///
/// Search the caller's own private memories and the organization's. Every hit carries its
/// `source`, which is its citation.
#[routes::path(
    security(("Bearer" = ["memory.read", "memory.*", "*"])),
    request_body = MemorySearch,
    responses(
        (status = 200, description = "The matching memories.", body = MemorySearchResult, content_type = "application/json"),
        (status = 401, description = "The authorization header is missing.", body = ResponseError, content_type = "application/json"),
    )
)]
pub async fn search_memories(
    index_scheduler: GuardedData<ActionPolicy<{ actions::MEMORY_READ }>, Data<IndexScheduler>>,
    auth: Data<AuthController>,
    search_queue: web::Data<SearchQueue>,
    body: AwebJson<MemorySearch, DeserrJsonError>,
    _req: HttpRequest,
) -> Result<HttpResponse, ResponseError> {
    require_master_key(&auth)?;
    let principal = index_scheduler.filters().principal();
    let MemorySearch { q, scope, offset, limit, hybrid } = body.into_inner();

    if !index_scheduler.index_exists(MEMORY_INDEX_UID)? {
        return Ok(HttpResponse::Ok().json(MemorySearchResult {
            hits: Vec::new(),
            query: q.unwrap_or_default(),
            offset,
            limit,
            estimated_total_hits: 0,
            semantic_hit_count: None,
            processing_time_ms: 0,
        }));
    }

    let query = SearchQuery {
        q,
        offset,
        limit,
        hybrid,
        filter: Some(Value::String(visibility_filter(principal, scope))),
        attributes_to_retrieve: Some(BTreeSet::from(["*".to_string()])),
        show_ranking_score: true,
        crop_length: DEFAULT_CROP_LENGTH(),
        crop_marker: DEFAULT_CROP_MARKER(),
        highlight_pre_tag: DEFAULT_HIGHLIGHT_PRE_TAG(),
        highlight_post_tag: DEFAULT_HIGHLIGHT_POST_TAG(),
        ..Default::default()
    };

    let permit = search_queue.try_get_search_permit().await?;
    let index = index_scheduler.index(MEMORY_INDEX_UID)?;
    let search_kind = search_kind(&query, &index_scheduler, MEMORY_INDEX_UID.to_string(), &index)?;
    let features = index_scheduler.features();
    let result = tokio::task::spawn_blocking(move || {
        perform_search(
            SearchParams {
                index_uid: MEMORY_INDEX_UID.to_string(),
                query,
                search_kind,
                retrieve_vectors: RetrieveVectors::Hide,
                features,
                request_uid: Uuid::now_v7(),
                include_metadata: false,
            },
            &index_scheduler,
            &index,
            &Progress::default(),
        )
    })
    .await;
    permit.drop().await;
    let (result, _deadline) = result??;

    let estimated_total_hits = match result.hits_info {
        crate::search::HitsInfo::OffsetLimit { estimated_total_hits, .. } => estimated_total_hits,
        crate::search::HitsInfo::Pagination { total_hits, .. } => total_hits,
    };
    let hits = result
        .hits
        .into_iter()
        .map(|hit| {
            let mut document = to_hit(hit.document);
            if let Some(score) = hit.ranking_score {
                document.insert("rankingScore".to_string(), json!(score));
            }
            document
        })
        .collect();

    Ok(HttpResponse::Ok().json(MemorySearchResult {
        hits,
        query: result.query,
        offset,
        limit,
        estimated_total_hits,
        semantic_hit_count: result.semantic_hit_count,
        processing_time_ms: result.processing_time_ms,
    }))
}

/// Erases every private memory a key wrote. Called when the key is deleted: its memories have
/// no reader left, and a key re-created with the same uid must not inherit them.
pub(crate) fn forget_owner(
    index_scheduler: &IndexScheduler,
    uid: Uuid,
) -> Result<(), ResponseError> {
    if !index_scheduler.index_exists(MEMORY_INDEX_UID)? {
        return Ok(());
    }
    index_scheduler.register(
        KindWithContent::DocumentDeletionByFilter {
            index_uid: MEMORY_INDEX_UID.to_string(),
            filter_expr: Value::String(visibility_filter(
                Principal::Key(uid),
                Some(Scope::Private),
            )),
        },
        None,
        false,
    )?;
    Ok(())
}

/// Memory settings: which embedders turn memories into vectors.
#[derive(Debug, Deserr, ToSchema)]
#[deserr(error = DeserrJsonError, rename_all = camelCase, deny_unknown_fields)]
#[schema(rename_all = "camelCase")]
pub struct MemorySettings {
    #[deserr(default, error = DeserrJsonError<InvalidSettingsEmbedders>)]
    #[schema(value_type = Option<BTreeMap<String, search_types::milli::vector::settings::EmbeddingSettings>>)]
    pub embedders: Setting<BTreeMap<String, SettingEmbeddingSettings>>,
}

fn require_master(principal: Principal) -> Result<(), ResponseError> {
    if principal == Principal::Master {
        Ok(())
    } else {
        let mut error = ResponseError::from(AuthenticationError::InvalidToken);
        error.message.push_str(" Memory settings require the master key.");
        Err(error)
    }
}

/// Get memory settings
///
/// The embedders configured for memory. Master key only.
#[routes::path(
    security(("Bearer" = [])),
    responses(
        (status = 200, description = "The memory settings.", body = serde_json::Value, content_type = "application/json"),
        (status = 401, description = "The authorization header is missing.", body = ResponseError, content_type = "application/json"),
    )
)]
pub async fn get_memory_settings(
    index_scheduler: GuardedData<ActionPolicy<{ actions::MEMORY_ORG_WRITE }>, Data<IndexScheduler>>,
    auth: Data<AuthController>,
) -> Result<HttpResponse, ResponseError> {
    require_master_key(&auth)?;
    require_master(index_scheduler.filters().principal())?;
    if !index_scheduler.index_exists(MEMORY_INDEX_UID)? {
        return Ok(HttpResponse::Ok().json(json!({ "embedders": {} })));
    }
    let index = index_scheduler.index(MEMORY_INDEX_UID)?;
    let rtxn = index.read_txn()?;
    let settings = search_types::settings::settings(&index, &rtxn, SecretPolicy::HideSecrets)?;
    Ok(HttpResponse::Ok().json(json!({ "embedders": settings.embedders })))
}

/// Update memory settings
///
/// Set the embedders memory uses. An embedder receives the text of every memory: in private
/// mode it can only be a local one. Master key only.
#[routes::path(
    security(("Bearer" = [])),
    request_body = MemorySettings,
    responses(
        (status = 202, description = "The settings are being updated.", body = SummarizedTaskView, content_type = "application/json"),
        (status = 401, description = "The authorization header is missing.", body = ResponseError, content_type = "application/json"),
    )
)]
pub async fn update_memory_settings(
    index_scheduler: GuardedData<ActionPolicy<{ actions::MEMORY_ORG_WRITE }>, Data<IndexScheduler>>,
    auth: Data<AuthController>,
    body: AwebJson<MemorySettings, DeserrJsonError>,
) -> Result<HttpResponse, ResponseError> {
    require_master_key(&auth)?;
    require_master(index_scheduler.filters().principal())?;
    let MemorySettings { embedders } = body.into_inner();
    let settings = validate_settings(
        Settings::<Unchecked> { embedders, ..Default::default() },
        &index_scheduler,
    )?;
    let task = tokio::task::spawn_blocking(move || -> Result<_, ResponseError> {
        ensure_memory_index(&index_scheduler)?;
        Ok(index_scheduler.register(
            KindWithContent::SettingsUpdate {
                index_uid: MEMORY_INDEX_UID.to_string(),
                new_settings: Box::new(settings),
                is_deletion: false,
                allow_index_creation: true,
            },
            None,
            false,
        )?)
    })
    .await??;
    Ok(HttpResponse::Accepted().json(SummarizedTaskView::from(task)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_ids_are_namespaced_by_owner_and_org_ids_are_shared() {
        let a = Uuid::new_v4().to_string();
        let b = Uuid::new_v4().to_string();
        assert_ne!(memory_id(Scope::Private, &a, "k"), memory_id(Scope::Private, &b, "k"));
        assert_eq!(memory_id(Scope::Org, &a, "k"), memory_id(Scope::Org, &b, "k"));
        assert_ne!(memory_id(Scope::Org, &a, "k"), memory_id(Scope::Private, &a, "k"));
        // stable across calls and processes: a pure function of its inputs
        assert_eq!(memory_id(Scope::Private, &a, "k"), memory_id(Scope::Private, &a, "k"));
        assert_eq!(memory_id(Scope::Org, "", "k").len(), 32);
    }

    #[test]
    fn visibility_filter_never_admits_another_owner() {
        let me = Principal::Key(Uuid::nil());
        assert_eq!(
            visibility_filter(me, None),
            "scope = \"org\" OR (scope = \"private\" AND owner = \"00000000-0000-0000-0000-000000000000\")"
        );
        assert_eq!(
            visibility_filter(me, Some(Scope::Private)),
            "(scope = \"private\" AND owner = \"00000000-0000-0000-0000-000000000000\")"
        );
        assert_eq!(visibility_filter(me, Some(Scope::Org)), "scope = \"org\"");
    }
}

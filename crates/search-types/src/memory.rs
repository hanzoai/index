//! Organizational memory: the one index that holds it, and who may see what in it.
//!
//! Memory is an ordinary index read and written only through `/memory`, which stamps the
//! caller as owner and filters every read to what that caller may see. Index routes cannot
//! name it at all, and listings (`/indexes`, `/stats`, `/tasks`, `/batches`) hide it from every
//! API key; dumps and snapshots carry it like any other index.

/// The index that holds memory.
///
/// The `.` makes it an invalid [`IndexUid`](crate::index_uid::IndexUid), which every route that
/// takes an index uid parses: no request — create, rename, swap, documents, settings, search —
/// can name it, and no earlier version could have created an index by this name. So the index
/// under this name is always the one `/memory` created, with the settings `/memory` gave it
/// (and the embedders the master key set through `/memory/settings`).
pub const MEMORY_INDEX_UID: &str = ".memory";

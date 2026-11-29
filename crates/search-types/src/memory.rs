//! Organizational memory: the one index that holds it, and who may see what in it.
//!
//! Memory is an ordinary index read and written only through `/memory`, which stamps the
//! caller as owner and filters every read to what that caller may see. Generic index routes
//! never reach it with an API key, however broad the key's index patterns: only the master
//! key (the operator, for backup and settings) does.

/// The index that holds memory. The leading underscore keeps it out of the way of names
/// people pick; API keys cannot reach it through `/indexes`, whatever patterns they hold.
pub const MEMORY_INDEX_UID: &str = "_memory";

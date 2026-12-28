// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Shared core schemas, content-addressed blob storage, SHA-256 helpers,
//! and C ABI definitions for Quma Launcher (`quma.exe`) and Service Shell (`quma-server.exe`).

pub mod blob;
pub mod capi;
pub mod schema;

pub use blob::{
    is_valid_sha256_hex, safe_join, sha256_bytes, sha256_file, validate_safe_filename,
    validate_safe_rel_path, BlobStore,
};
pub use capi::*;
pub use schema::*;

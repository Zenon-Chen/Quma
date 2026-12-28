// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! SHA-256 hashing helpers and content-addressed blob storage resolver.

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex_encode(&hasher.finalize())
}

/// Compute lowercase hex SHA-256 digest of a file using streaming 1 MiB reads.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let p = path.as_ref();
    let file = File::open(p).with_context(|| format!("failed to open file for SHA-256: {}", p.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Returns true if `s` looks like a concrete 64-char hex SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Validate a relative path from an untrusted catalog/manifest/ZIP entry.
/// Rejects empty strings, NUL bytes, Windows drive/UNC prefixes, root dirs, and `..` traversal.
pub fn validate_safe_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.contains('\0') {
        bail!("unsafe relative path: empty or contains NUL");
    }
    if rel.starts_with('/') || rel.starts_with('\\') {
        bail!("unsafe relative path (rooted): '{rel}'");
    }
    // Reject Windows drive letter prefix like "C:foo" or "C:\foo"
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        bail!("unsafe relative path (drive prefix): '{rel}'");
    }
    let normalized = rel.replace('\\', "/");
    let mut clean = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(part) => {
                if part.is_empty() {
                    continue;
                }
                clean.push(part);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("unsafe path traversal component in '{rel}'");
            }
        }
    }
    if clean.as_os_str().is_empty() {
        bail!("unsafe relative path resolves to empty: '{rel}'");
    }
    Ok(clean)
}

/// Validate a single filename segment (no directory separators, no `..`, no drive prefix).
pub fn validate_safe_filename(name: &str) -> Result<&str> {
    if name.is_empty()
        || name.contains('\0')
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name == "."
        || name == ".."
    {
        bail!("unsafe filename: '{name}'");
    }
    Ok(name)
}

/// Safely join `rel` onto `base`, rejecting `..`, drive letters, UNC paths, and root paths.
pub fn safe_join(base: &Path, rel: &str) -> Result<PathBuf> {
    let clean = validate_safe_rel_path(rel)?;
    Ok(base.join(clean))
}

/// Content-addressed blob store (`<root>/blobs/sha256/<first2>/<sha256>`).
#[derive(Debug, Clone)]
pub struct BlobStore {
    root: PathBuf,
}

impl BlobStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn blob_path(&self, sha256: &str) -> Result<PathBuf> {
        let lower = sha256.to_ascii_lowercase();
        if !is_valid_sha256_hex(&lower) {
            bail!("invalid SHA-256 digest: {sha256}");
        }
        let prefix = &lower[..2];
        Ok(self.root.join("blobs").join("sha256").join(prefix).join(&lower))
    }

    pub fn tmp_part_path(&self, sha256: &str) -> PathBuf {
        self.root
            .join("blobs")
            .join("tmp")
            .join(format!("{}.part", sha256.to_ascii_lowercase()))
    }

    pub fn tmp_state_path(&self, sha256: &str) -> PathBuf {
        self.root
            .join("blobs")
            .join("tmp")
            .join(format!("{}.part.state", sha256.to_ascii_lowercase()))
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(self.root.join("blobs").join("sha256"))?;
        fs::create_dir_all(self.root.join("blobs").join("tmp"))?;
        Ok(())
    }

    /// Materialized engine DLL path (`<root>/engines/<bundle_id>/<version>/<filename>`),
    /// ensuring a real `.dll` extension so Windows `LoadLibraryExW` never fails with error 126.
    pub fn engine_dll_path(&self, bundle_id: &str, version: &str, filename: &str) -> Result<PathBuf> {
        let b = validate_safe_filename(bundle_id)?;
        let v = validate_safe_filename(version)?;
        let f = validate_safe_filename(filename)?;
        Ok(self.root.join("engines").join(b).join(v).join(f))
    }

    /// Extracted isolated runtime DLL directory (`<root>/runtimes/<runtime_id>`).
    pub fn runtime_dir(&self, runtime_id: &str) -> Result<PathBuf> {
        let r = validate_safe_filename(runtime_id)?;
        Ok(self.root.join("runtimes").join(r))
    }

    /// Check whether a blob exists with the exact expected byte size (fast O(1) stat).
    pub fn has_blob_with_size(&self, sha256: &str, expected_size: u64) -> bool {
        let Ok(p) = self.blob_path(sha256) else {
            return false;
        };
        match fs::metadata(&p) {
            Ok(meta) => meta.is_file() && meta.len() == expected_size,
            Err(_) => false,
        }
    }

    /// Resolve a bundle asset path safely across BOTH layouts (rejecting path traversal):
    /// 1. Content-addressed store: `<root>/blobs/sha256/<ab>/<sha256>`
    /// 2. Direct weights-root repo layout: `<weights_root>/<repo_relpath>` or `<weights_root>/<filename>`
    /// 3. Direct relative filename under `<root>/<repo_relpath>` or `<root>/<filename>`
    pub fn resolve_asset(
        &self,
        sha256: &str,
        repo_relpath: Option<&str>,
        filename: &str,
        weights_root: Option<&Path>,
    ) -> Option<PathBuf> {
        if let Ok(p) = self.blob_path(sha256) {
            if p.is_file() {
                return Some(p);
            }
        }
        let safe_rel = repo_relpath.and_then(|r| validate_safe_rel_path(r).ok());
        let safe_file = validate_safe_filename(filename).ok();

        if let Some(wr) = weights_root {
            if let Some(rel) = &safe_rel {
                let p = wr.join(rel);
                if p.is_file() {
                    return Some(p);
                }
            }
            if let Some(fname) = safe_file {
                let p = wr.join(fname);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        if let Some(rel) = &safe_rel {
            let p = self.root.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Some(fname) = safe_file {
            let p = self.root.join(fname);
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_blob_fanout() {
        let digest = sha256_bytes(b"quma");
        assert_eq!(digest.len(), 64);
        assert!(is_valid_sha256_hex(&digest));

        let store = BlobStore::new("D:/QumaData");
        let path = store.blob_path(&digest).unwrap();
        let expected_suffix = PathBuf::from("blobs")
            .join("sha256")
            .join(&digest[..2])
            .join(&digest);
        assert!(path.ends_with(&expected_suffix));

        let dll_p = store
            .engine_dll_path("qwen4-35b-a3b-gfx11-q8df2", "0.1.0", "quma_engine.dll")
            .unwrap();
        assert!(dll_p.ends_with(PathBuf::from("engines/qwen4-35b-a3b-gfx11-q8df2/0.1.0/quma_engine.dll")));
    }

    #[test]
    fn path_sanitization_blocks_traversal_and_roots() {
        assert!(validate_safe_rel_path("Qwen4/model.quma").is_ok());
        assert!(validate_safe_rel_path("../etc/passwd").is_err());
        assert!(validate_safe_rel_path(r"foo\..\..\bar").is_err());
        assert!(validate_safe_rel_path(r"C:\Windows\System32\cmd.exe").is_err());
        assert!(validate_safe_rel_path(r"\\server\share\x.dll").is_err());
        assert!(validate_safe_rel_path("/abs/path").is_err());
        assert!(validate_safe_filename("quma_engine.dll").is_ok());
        assert!(validate_safe_filename("../evil.dll").is_err());
        assert!(validate_safe_filename("a/b.dll").is_err());
        assert!(validate_safe_filename("C:evil.dll").is_err());
    }
}

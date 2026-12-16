//! Helpers for turning untrusted names (annotation files, TFRecord / parquet entries,
//! archive members) into safe filesystem names, and for deciding whether a path may be
//! touched by destructive operations.

use std::path::{Component, Path, PathBuf};

/// Image extensions the app reads and displays (lower case, without the dot).
pub const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "bmp", "gif", "tif", "tiff", "webp"];

/// Maximum length (in chars) of a sanitized file name. Keeps the full path well below
/// the classic Windows MAX_PATH limit for typical output directories.
const MAX_FILE_NAME_CHARS: usize = 150;

const WINDOWS_RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "COM0", "COM1", "COM2", "COM3", "COM4",
    "COM5", "COM6", "COM7", "COM8", "COM9", "COM\u{b9}", "COM\u{b2}", "COM\u{b3}", "LPT0", "LPT1",
    "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9", "LPT\u{b9}", "LPT\u{b2}",
    "LPT\u{b3}",
];

/// Reduces an untrusted name to a single, portable file-name component.
///
/// * Only the last path segment is kept (both `/` and `\` count as separators), so
///   `../../evil.bat`, `C:\Windows\evil.dll` or `/etc/passwd` can never escape the
///   directory the result is joined to.
/// * Characters invalid on Windows (`<>:"/\|?*`, control chars) become `_`.
/// * Trailing dots/spaces are trimmed, Windows device names (`CON`, `NUL`, `COM1`...)
///   are prefixed, `.`/`..`/empty names fall back to `fallback`.
/// * The result is truncated to a bounded length while keeping the extension.
pub fn sanitize_file_name(raw: &str, fallback: &str) -> String {
    let last = raw
        .rsplit(|c| c == '/' || c == '\\')
        .next()
        .unwrap_or("");
    let mut name: String = last
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    name = name.trim().trim_end_matches(['.', ' ']).to_string();

    if name.is_empty() || name.chars().all(|c| c == '.') {
        return fallback.to_string();
    }

    let stem_upper = name
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end()
        .to_ascii_uppercase();
    if WINDOWS_RESERVED.contains(&stem_upper.as_str()) {
        name = format!("_{}", name);
    }

    if name.chars().count() > MAX_FILE_NAME_CHARS {
        let path = Path::new(&name);
        let ext: String = path
            .extension()
            .map(|e| e.to_string_lossy().chars().take(16).collect())
            .unwrap_or_default();
        let keep = MAX_FILE_NAME_CHARS.saturating_sub(ext.len() + 1).max(1);
        let stem: String = name.chars().take(keep).collect();
        let stem = stem.trim_end_matches(['.', ' ']).to_string();
        if stem.is_empty() {
            return fallback.to_string();
        }
        name = if ext.is_empty() {
            stem
        } else {
            format!("{}.{}", stem, ext)
        };
    }

    name
}

/// True when the path has one of the known image extensions (case-insensitive).
pub fn has_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            let lower = e.to_ascii_lowercase();
            IMAGE_EXTS.contains(&lower.as_str())
        })
        .unwrap_or(false)
}

/// Lexically normalizes `path` (resolves `.` and `..` without touching the disk).
fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Best-effort absolute, normalized form of `path`: canonical when it exists (resolving
/// symlinks), otherwise the canonical parent joined with the file name, otherwise a
/// lexical normalization.
fn resolve_for_compare(path: &Path) -> PathBuf {
    if let Ok(c) = path.canonicalize() {
        return c;
    }
    // Canonicalize the nearest existing ancestor and re-append the missing tail, so a
    // not-yet-existing file compares in the same (e.g. `\\?\C:\...`) form as the root.
    let normalized = lexical_normalize(path);
    let mut existing = normalized.clone();
    let mut tail = Vec::new();
    loop {
        if let Ok(mut resolved) = existing.canonicalize() {
            for part in tail.iter().rev() {
                resolved.push(part);
            }
            return resolved;
        }
        match (existing.file_name().map(|n| n.to_os_string()), existing.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                existing = parent.to_path_buf();
            }
            _ => return normalized,
        }
    }
}

/// True when `candidate` resolves to a location strictly inside `root` (symlinks and
/// `..` are resolved first). Used to keep destructive operations inside the dataset.
pub fn is_within(root: &Path, candidate: &Path) -> bool {
    if root.as_os_str().is_empty() {
        return false;
    }
    let root = resolve_for_compare(root);
    let cand = resolve_for_compare(candidate);
    cand != root && cand.starts_with(&root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn sanitize_strips_traversal_and_absolute_paths() {
        assert_eq!(sanitize_file_name("../../evil.bat", "x"), "evil.bat");
        assert_eq!(sanitize_file_name("..\\..\\Windows\\evil.dll", "x"), "evil.dll");
        assert_eq!(sanitize_file_name("C:\\Users\\a\\b.jpg", "x"), "b.jpg");
        assert_eq!(sanitize_file_name("/etc/passwd", "x"), "passwd");
        assert_eq!(sanitize_file_name("C:evil.jpg", "x"), "C_evil.jpg");
        assert_eq!(sanitize_file_name("..", "fb.jpg"), "fb.jpg");
        assert_eq!(sanitize_file_name("", "fb.jpg"), "fb.jpg");
        assert_eq!(sanitize_file_name("dir/", "fb.jpg"), "fb.jpg");
        assert_eq!(sanitize_file_name("a?b*c|d.png", "x"), "a_b_c_d.png");
        assert_eq!(sanitize_file_name("trail.jpg. . ", "x"), "trail.jpg");
        assert_eq!(sanitize_file_name("CON.jpg", "x"), "_CON.jpg");
        assert_eq!(sanitize_file_name("nul", "x"), "_nul");
        assert_eq!(sanitize_file_name("img\u{0}.jpg", "x"), "img_.jpg");
    }

    #[test]
    fn sanitize_prefixes_windows_device_names() {
        for raw in [
            "CON", "con", "Prn.txt", "aux.jpg", "NUL", "nul.tar.gz", "COM1", "com9.png", "LPT1",
            "lpt9.txt", "COM0", "LPT0", "CONIN$", "conout$.log", "COM\u{b9}", "LPT\u{b3}.txt",
            "CON .jpg", "con.", "NUL  ",
        ] {
            let out = sanitize_file_name(raw, "fallback");
            assert!(out.starts_with('_'), "{raw:?} -> {out:?} must be prefixed");
            assert!(!out.ends_with('.') && !out.ends_with(' '), "{raw:?} -> {out:?}");
        }
        for raw in ["CONSOLE.jpg", "COM10", "LPT", "nullable.txt", "icon.png"] {
            assert_eq!(sanitize_file_name(raw, "fallback"), raw);
        }
        assert_eq!(sanitize_file_name("name. . .", "fallback"), "name");
        assert_eq!(sanitize_file_name(" .. ", "fallback"), "fallback");
    }

    #[test]
    fn sanitize_truncation_never_leaves_trailing_dot_or_space() {
        let raw = format!("{}{}", "a".repeat(MAX_FILE_NAME_CHARS - 1), " bbbbbbbbbb");
        let out = sanitize_file_name(&raw, "fallback");
        assert!(out.chars().count() <= MAX_FILE_NAME_CHARS);
        assert!(!out.ends_with('.') && !out.ends_with(' '), "{out:?}");
    }

    #[test]
    fn sanitize_bounds_length_and_keeps_extension() {
        let long = format!("{}.jpeg", "a".repeat(5000));
        let s = sanitize_file_name(&long, "x");
        assert!(s.chars().count() <= MAX_FILE_NAME_CHARS);
        assert!(s.ends_with(".jpeg"));
    }

    #[test]
    fn sanitized_name_never_escapes_base_dir() {
        let base = Path::new("/base/dir");
        for raw in ["../../x", "..\\..\\x", "/abs/x", "C:\\abs\\x", "a/../../x", ".."] {
            let joined = base.join(sanitize_file_name(raw, "fallback"));
            assert_eq!(joined.parent(), Some(base), "{raw}");
        }
    }

    #[test]
    fn image_extension_check_is_case_insensitive() {
        assert!(has_image_extension(Path::new("a/b.JPG")));
        assert!(has_image_extension(Path::new("b.webp")));
        assert!(!has_image_extension(Path::new("b.txt")));
        assert!(!has_image_extension(Path::new("id_rsa")));
    }

    #[test]
    fn is_within_rejects_escapes() {
        let root = std::env::temp_dir().join(format!("dm_safe_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("images")).unwrap();
        fs::write(root.join("images").join("a.jpg"), b"x").unwrap();
        assert!(is_within(&root, &root.join("images").join("a.jpg")));
        assert!(is_within(&root, &root.join("labels").join("missing.txt")));
        assert!(!is_within(&root, &root.join("..").join("outside.jpg")));
        assert!(!is_within(&root, &root.join("images").join("..").join("..").join("x.jpg")));
        assert!(!is_within(&root, &root));
        assert!(!is_within(Path::new(""), &root.join("images").join("a.jpg")));
        let _ = fs::remove_dir_all(&root);
    }
}

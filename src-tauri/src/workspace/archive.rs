use anyhow::{anyhow, Context, Result};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use walkdir::WalkDir;
use zip::write::FileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub fn is_archive_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("zip"))
            .unwrap_or(false)
}

pub fn is_yaml_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"))
            .unwrap_or(false)
}

pub fn is_hf_data_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("parquet") || ext.eq_ignore_ascii_case("arrow"))
            .unwrap_or(false)
}

/// Safely extracts a ZIP archive (Roboflow / Ultralytics / COCO / HF export) into
/// `<zip_parent>/.dm_extracted/<stem>_<len>_<mtime>`, blocking path traversal (Zip-Slip)
/// and unwrapping a single nested root folder if present.
pub fn extract_zip_archive(zip_path: &Path) -> Result<PathBuf> {
    if !zip_path.is_file() {
        return Err(anyhow!("Archive file not found: {}", zip_path.display()));
    }

    let parent = zip_path.parent().unwrap_or_else(|| Path::new("."));
    let metadata = fs::metadata(zip_path)?;
    let file_len = metadata.len();
    let mtime_secs = metadata
        .modified()
        .ok()
        .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let stem = zip_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("archive");
    let safe_stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();

    let extract_root = parent
        .join(".dm_extracted")
        .join(format!("{}_{}_{}", safe_stem, file_len, mtime_secs));
    let marker = extract_root.join(".dm_ready");

    if marker.exists() && extract_root.is_dir() {
        return Ok(unwrap_single_subdir(&extract_root));
    }

    if extract_root.exists() {
        let _ = fs::remove_dir_all(&extract_root);
    }
    fs::create_dir_all(&extract_root)?;

    if let Err(e) = extract_zip_into(zip_path, &extract_root, MAX_EXTRACT_TOTAL_BYTES, MAX_EXTRACT_ENTRIES) {
        // Do not leave a half-extracted (or bomb-filled) directory behind.
        let _ = fs::remove_dir_all(&extract_root);
        return Err(e);
    }

    fs::write(&marker, b"ok")?;
    Ok(unwrap_single_subdir(&extract_root))
}

/// Upper bound on the total uncompressed bytes written while extracting one archive
/// (zip-bomb / disk-fill protection; large enough for real datasets).
pub const MAX_EXTRACT_TOTAL_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Upper bound on the number of entries extracted from one archive.
pub const MAX_EXTRACT_ENTRIES: usize = 2_000_000;

fn extract_zip_into(
    zip_path: &Path,
    extract_root: &Path,
    max_total_bytes: u64,
    max_entries: usize,
) -> Result<()> {
    let file = File::open(zip_path).with_context(|| format!("Failed to open {}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file).with_context(|| "Invalid ZIP archive")?;
    if archive.len() > max_entries {
        return Err(anyhow!(
            "ZIP archive has too many entries ({} > {})",
            archive.len(),
            max_entries
        ));
    }

    let mut total_written: u64 = 0;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let raw_name = entry.name().to_string();

        if raw_name.starts_with("__MACOSX/") || raw_name.contains("/__MACOSX/") {
            continue;
        }

        let enclosed = entry.enclosed_name().ok_or_else(|| {
            anyhow!("Unsafe path in ZIP archive (Zip-Slip blocked): {}", raw_name)
        })?;
        let out_path = extract_root.join(&enclosed);

        if entry.is_dir() || raw_name.ends_with('/') || raw_name.ends_with('\\') {
            fs::create_dir_all(&out_path)?;
        } else {
            if let Some(p) = out_path.parent() {
                fs::create_dir_all(p)?;
            }
            let mut out_file = File::create(&out_path)?;
            // Never trust the declared size in the header: cap what is actually inflated.
            let remaining = max_total_bytes.saturating_sub(total_written);
            let written = io::copy(&mut (&mut entry).take(remaining.saturating_add(1)), &mut out_file)?;
            total_written = total_written.saturating_add(written);
            if total_written > max_total_bytes {
                return Err(anyhow!(
                    "ZIP archive expands beyond the {} byte limit (possible zip bomb)",
                    max_total_bytes
                ));
            }
        }
    }
    Ok(())
}

fn unwrap_single_subdir(dir: &Path) -> PathBuf {
    let Ok(entries) = fs::read_dir(dir) else {
        return dir.to_path_buf();
    };
    let mut subdirs = Vec::new();
    let mut has_files = false;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "__MACOSX" || name_str.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            subdirs.push(path);
        } else if path.is_file() {
            has_files = true;
        }
    }

    if !has_files && subdirs.len() == 1 {
        subdirs.into_iter().next().unwrap()
    } else {
        dir.to_path_buf()
    }
}

/// Packages an entire directory into a deflated `.zip` archive with POSIX `/` separators.
pub fn zip_directory(src_dir: &Path, zip_path: &Path) -> Result<()> {
    if !src_dir.is_dir() {
        return Err(anyhow!("Source directory does not exist: {}", src_dir.display()));
    }
    if let Some(parent) = zip_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let canonical_zip = zip_path.canonicalize().ok();
    let file = File::create(zip_path)?;
    let mut writer = ZipWriter::new(file);
    let options = FileOptions::default().compression_method(CompressionMethod::Deflated);

    let mut buffer = Vec::new();
    for entry in WalkDir::new(src_dir).into_iter().filter_map(|e| e.ok()) {
        let path = entry.path();
        if path == src_dir || path == zip_path {
            continue;
        }
        if let (Some(cz), Ok(cp)) = (&canonical_zip, path.canonicalize()) {
            if cz == &cp {
                continue;
            }
        }
        let Ok(rel) = path.strip_prefix(src_dir) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if rel_str.is_empty() {
            continue;
        }
        if path.is_dir() {
            let dir_name = if rel_str.ends_with('/') {
                rel_str
            } else {
                format!("{}/", rel_str)
            };
            writer.add_directory(dir_name, options)?;
        } else if path.is_file() {
            writer.start_file(rel_str, options)?;
            buffer.clear();
            let mut f = File::open(path)?;
            f.read_to_end(&mut buffer)?;
            writer.write_all(&buffer)?;
        }
    }

    writer.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("dm_arch_{}_{}", tag, uuid::Uuid::new_v4()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn zip_extraction_enforces_size_and_entry_limits() {
        let tmp = test_temp_dir("limits");
        let src = tmp.join("dataset");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("a.bin"), vec![0u8; 10_000]).unwrap();
        fs::write(src.join("b.bin"), vec![0u8; 10_000]).unwrap();
        let zip_path = tmp.join("bomb.zip");
        zip_directory(&src, &zip_path).unwrap();

        let out = tmp.join("out_size");
        fs::create_dir_all(&out).unwrap();
        assert!(extract_zip_into(&zip_path, &out, 15_000, 100).is_err());

        let out = tmp.join("out_entries");
        fs::create_dir_all(&out).unwrap();
        assert!(extract_zip_into(&zip_path, &out, u64::MAX, 1).is_err());

        let out = tmp.join("out_ok");
        fs::create_dir_all(&out).unwrap();
        extract_zip_into(&zip_path, &out, 20_000, 100).unwrap();
        assert_eq!(fs::metadata(out.join("a.bin")).unwrap().len(), 10_000);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn zip_slip_entries_are_rejected() {
        let tmp = test_temp_dir("slip");
        let zip_path = tmp.join("slip.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut w = ZipWriter::new(f);
            let opts = FileOptions::default().compression_method(CompressionMethod::Stored);
            w.start_file("../evil.txt", opts).unwrap();
            w.write_all(b"pwned").unwrap();
            w.finish().unwrap();
        }
        assert!(extract_zip_archive(&zip_path).is_err());
        assert!(!tmp.join("evil.txt").exists());
        assert!(!tmp.join(".dm_extracted").join("evil.txt").exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn zip_directory_and_extract_roundtrip() {
        let tmp = test_temp_dir("roundtrip");
        let src = tmp.join("dataset");
        fs::create_dir_all(src.join("images")).unwrap();
        fs::write(src.join("data.yaml"), "names: [cat]\n").unwrap();
        fs::write(src.join("images").join("a.jpg"), b"fakejpg").unwrap();

        let zip_path = tmp.join("export.zip");
        zip_directory(&src, &zip_path).unwrap();
        assert!(zip_path.exists());

        let extracted = extract_zip_archive(&zip_path).unwrap();
        assert!(extracted.join("data.yaml").exists());
        assert!(extracted.join("images").join("a.jpg").exists());

        let extracted_2 = extract_zip_archive(&zip_path).unwrap();
        assert_eq!(extracted, extracted_2);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn extract_unwraps_single_nested_root_folder() {
        let tmp = test_temp_dir("unwrap");
        let src = tmp.join("outer");
        let inner = src.join("roboflow_v1");
        fs::create_dir_all(&inner).unwrap();
        fs::write(inner.join("data.yaml"), "names: [dog]\n").unwrap();

        let zip_path = tmp.join("rf.zip");
        zip_directory(&src, &zip_path).unwrap();

        let extracted = extract_zip_archive(&zip_path).unwrap();
        assert!(extracted.ends_with("roboflow_v1"));
        assert!(extracted.join("data.yaml").exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn extract_rejects_zip_slip_traversal() {
        let tmp = test_temp_dir("zipslip");
        let zip_path = tmp.join("bad.zip");
        {
            let file = File::create(&zip_path).unwrap();
            let mut writer = ZipWriter::new(file);
            writer
                .start_file("../../evil.txt", FileOptions::default())
                .unwrap();
            writer.write_all(b"boom").unwrap();
            writer.finish().unwrap();
        }
        let err = extract_zip_archive(&zip_path).unwrap_err();
        assert!(err.to_string().contains("Zip-Slip"));
        let _ = fs::remove_dir_all(&tmp);
    }
}

use crate::types::DetectedFormat;
use crate::workspace::archive;
use anyhow::Result;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "bmp", "gif", "tif", "tiff", "webp"];

fn name_eq(path: &Path, name: &str) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case(name))
        .unwrap_or(false)
}

pub(crate) fn is_generated_dir(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower == "exports"
        || lower == ".dm_extracted"
        || lower == ".hf_images"
        || lower == ".tfrecord_images"
        || lower == "__macosx"
        || lower.starts_with("organized_")
        || lower.starts_with("splits_")
        || lower.starts_with("mixed_")
        || lower.starts_with("augmented_")
}

pub(crate) fn is_hidden_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.starts_with('.'))
        .unwrap_or(false)
}

pub(crate) fn is_skipped_dir(path: &Path) -> bool {
    is_generated_dir(path) || is_hidden_dir(path)
}

fn count_raw_images(root: &Path) -> usize {
    if !root.is_dir() {
        return 0;
    }
    WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_type().is_dir() || !is_skipped_dir(e.path()))
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(is_image_ext)
                .unwrap_or(false)
        })
        .count()
}

fn dir_has_extension(dir: &Path, exts: &[&str]) -> bool {
    if !dir.is_dir() {
        return false;
    }
    WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .any(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(|ext| exts.iter().any(|x| x.eq_ignore_ascii_case(ext)))
                .unwrap_or(false)
        })
}

fn has_yolo_format(root: &Path) -> bool {
    !find_label_dirs(root).is_empty()
}

pub(crate) fn find_label_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let direct = root.join("labels");
    if direct.is_dir() && dir_has_extension(&direct, &["txt"]) {
        dirs.push(direct);
    }

    for entry in WalkDir::new(root)
        .max_depth(4)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_type().is_dir() || !is_generated_dir(e.path()))
        .filter_map(|e| e.ok())
    {
        if !entry.file_type().is_dir() {
            continue;
        }
        let path = entry.path();
        if path == root {
            continue;
        }
        let is_labels = name_eq(path, "labels");
        if is_labels && dir_has_extension(path, &["txt"]) && !dirs.contains(&path.to_path_buf()) {
            dirs.push(path.to_path_buf());
        }
    }
    dirs
}

pub(crate) fn sibling_images_dir(labels_dir: &Path) -> PathBuf {
    if let Some(parent) = labels_dir.parent() {
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.filter_map(|e| e.ok()) {
                if entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
                    && name_eq(&entry.path(), "images")
                {
                    return entry.path();
                }
            }
        }
    }
    // Also support images/train <-> labels/train layout
    let norm = labels_dir.to_string_lossy().replace('\\', "/");
    if let Some(idx) = norm.rfind("/labels/") {
        let swapped = PathBuf::from(format!(
            "{}/images/{}",
            &norm[..idx],
            &norm[idx + "/labels/".len()..]
        ));
        if swapped.is_dir() {
            return swapped;
        }
    }
    labels_dir.to_path_buf()
}

fn find_classes_file(root: &Path) -> Option<String> {
    // Prefer Ultralytics data.yaml / dataset.yaml first if present at root so task & kpt_shape are captured
    for name in &["data.yaml", "data.yml", "dataset.yaml", "dataset.yml"] {
        let path = root.join(name);
        if path.is_file() {
            return Some(path.to_string_lossy().to_string());
        }
    }
    for name in &["classes.txt", "obj.names", "classes.names"] {
        let path = root.join(name);
        if path.is_file() {
            return Some(path.to_string_lossy().to_string());
        }
    }

    for entry in WalkDir::new(root)
        .max_depth(3)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_type().is_dir() || !is_generated_dir(e.path()))
        .filter_map(|e| e.ok())
    {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
            if ["classes.txt", "obj.names", "classes.names"]
                .iter()
                .any(|n| n.eq_ignore_ascii_case(fname))
            {
                return Some(path.to_string_lossy().to_string());
            }
        }
    }

    for entry in WalkDir::new(root)
        .max_depth(2)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_type().is_dir() || !is_generated_dir(e.path()))
        .filter_map(|e| e.ok())
    {
        let path = entry.path();
        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if (ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"))
                    && std::fs::read_to_string(path)
                        .map(|c| c.contains("names:"))
                        .unwrap_or(false)
                {
                    return Some(path.to_string_lossy().to_string());
                }
            }
        }
    }

    None
}

fn is_coco_json_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    if path.extension().and_then(|s| s.to_str()).map(|e| e.eq_ignore_ascii_case("json")) != Some(true) {
        return false;
    }
    if let Ok(content) = std::fs::read_to_string(path) {
        return content.contains("\"images\"") && content.contains("\"annotations\"");
    }
    false
}

fn find_coco_files(root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let known_names = [
        "_annotations.coco.json",
        "annotations.json",
        "instances.json",
        "coco.json",
        "train.json",
        "val.json",
        "test.json",
    ];

    for name in &known_names {
        let path = root.join(name);
        if path.is_file() {
            found.push(path.to_string_lossy().to_string());
        }
    }

    // Check Roboflow COCO split folders: train/_annotations.coco.json, valid/..., test/...
    for split in &["train", "valid", "val", "test"] {
        let split_dir = root.join(split);
        if split_dir.is_dir() {
            for name in &["_annotations.coco.json", "annotations.json", "instances.json"] {
                let p = split_dir.join(name);
                if p.is_file() {
                    let s = p.to_string_lossy().to_string();
                    if !found.contains(&s) {
                        found.push(s);
                    }
                }
            }
        }
    }

    // Check annotations/ subdir
    let annotations_dir = root.join("annotations");
    if annotations_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&annotations_dir) {
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                if is_coco_json_file(&path) {
                    let s = path.to_string_lossy().to_string();
                    if !found.contains(&s) {
                        found.push(s);
                    }
                }
            }
        }
    }

    found.sort();
    found
}

fn has_voc_format(root: &Path) -> bool {
    let annotations_dir = root.join("Annotations");
    let images_dir = root.join("JPEGImages").exists() || root.join("images").exists();
    annotations_dir.exists() && images_dir && dir_has_extension(&annotations_dir, &["xml"])
}

fn find_label_studio_file(root: &Path) -> Option<String> {
    for name in &["proje_girdisi.json", "label_studio.json", "ls_export.json", "export.json"] {
        let path = root.join(name);
        if path.is_file() {
            return Some(path.to_string_lossy().to_string());
        }
    }
    WalkDir::new(root)
        .max_depth(1)
        .into_iter()
        .filter_map(|e| e.ok())
        .find(|e| {
            e.path().extension().map(|ext| ext == "json").unwrap_or(false)
                && std::fs::read_to_string(e.path())
                    .map(|c| {
                        c.contains("rectanglelabels")
                            || c.contains("polygonlabels")
                            || c.contains("keypointlabels")
                            || c.contains("brushlabels")
                    })
                    .unwrap_or(false)
        })
        .map(|e| e.path().to_string_lossy().to_string())
}

fn has_tfrecord_format(root: &Path) -> bool {
    WalkDir::new(root).max_depth(1).into_iter().any(|e| {
        e.ok()
            .map(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("tfrecord") || ext.eq_ignore_ascii_case("record"))
                    .unwrap_or(false)
            })
            .unwrap_or(false)
    })
}

fn find_tfrecord_files(root: &Path) -> Vec<String> {
    WalkDir::new(root)
        .max_depth(1)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("tfrecord") || ext.eq_ignore_ascii_case("record"))
                .unwrap_or(false)
        })
        .map(|e| e.path().to_string_lossy().to_string())
        .collect()
}

fn find_hf_files(root: &Path) -> Vec<String> {
    let mut files: Vec<String> = WalkDir::new(root)
        .max_depth(3)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_type().is_dir() || !is_generated_dir(e.path()))
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("parquet") || ext.eq_ignore_ascii_case("arrow"))
                .unwrap_or(false)
        })
        .map(|e| e.path().to_string_lossy().to_string())
        .collect();
    files.sort();
    files
}

/// Resolves a user-supplied folder OR file (`.zip`, `data.yaml`, `.parquet`, `.arrow`, `.json`)
/// into a canonical workspace path, detected format, archive flag, and display name.
pub fn prepare_workspace_path(input: &Path) -> Result<(PathBuf, DetectedFormat, bool, String)> {
    if !input.exists() {
        return Ok((
            input.to_path_buf(),
            DetectedFormat::Unknown,
            false,
            input
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| input.to_string_lossy().to_string()),
        ));
    }

    if archive::is_archive_file(input) {
        let extracted = archive::extract_zip_archive(input)?;
        let fmt = detect_format(&extracted)?;
        let display = input
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Archive Dataset".to_string());
        return Ok((extracted, fmt, true, display));
    }

    if archive::is_yaml_file(input) {
        let parent = input.parent().unwrap_or(input).to_path_buf();
        let fmt = DetectedFormat::YOLO {
            classes_file: Some(input.to_string_lossy().to_string()),
        };
        let display = parent
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "YOLO Dataset".to_string());
        return Ok((parent, fmt, false, display));
    }

    if archive::is_hf_data_file(input) {
        let fmt = DetectedFormat::HuggingFace {
            files: vec![input.to_string_lossy().to_string()],
        };
        let display = input
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "HuggingFace Dataset".to_string());
        return Ok((input.to_path_buf(), fmt, false, display));
    }

    if input.is_file() && is_coco_json_file(input) {
        let parent = input.parent().unwrap_or(input).to_path_buf();
        let fmt = DetectedFormat::COCO {
            annotation_file: input.to_string_lossy().to_string(),
        };
        let display = parent
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "COCO Dataset".to_string());
        return Ok((parent, fmt, false, display));
    }

    let fmt = detect_format(input)?;
    let display = input
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| input.to_string_lossy().to_string());
    Ok((input.to_path_buf(), fmt, false, display))
}

pub fn detect_format(root: &Path) -> Result<DetectedFormat> {
    if !root.exists() {
        return Ok(DetectedFormat::Unknown);
    }

    if archive::is_yaml_file(root) {
        return Ok(DetectedFormat::YOLO {
            classes_file: Some(root.to_string_lossy().to_string()),
        });
    }
    if archive::is_hf_data_file(root) {
        return Ok(DetectedFormat::HuggingFace {
            files: vec![root.to_string_lossy().to_string()],
        });
    }
    if archive::is_archive_file(root) {
        let extracted = archive::extract_zip_archive(root)?;
        return detect_format(&extracted);
    }
    if root.is_file() && is_coco_json_file(root) {
        return Ok(DetectedFormat::COCO {
            annotation_file: root.to_string_lossy().to_string(),
        });
    }

    let mut found_formats = Vec::new();

    // YOLO (flat, split, and data.yaml)
    let classes_file = find_classes_file(root);
    let has_yaml_yolo = classes_file
        .as_deref()
        .map(|p| p.ends_with(".yaml") || p.ends_with(".yml"))
        .unwrap_or(false);
    if has_yolo_format(root) || has_yaml_yolo {
        found_formats.push(DetectedFormat::YOLO { classes_file });
    }

    // COCO (single or Roboflow multi-split)
    let coco_files = find_coco_files(root);
    for coco_file in coco_files {
        found_formats.push(DetectedFormat::COCO {
            annotation_file: coco_file,
        });
    }

    // VOC
    if has_voc_format(root) {
        found_formats.push(DetectedFormat::VOC {
            annotations_dir: root.join("Annotations").to_string_lossy().to_string(),
        });
    }

    // Label Studio
    if let Some(ls_file) = find_label_studio_file(root) {
        found_formats.push(DetectedFormat::LabelStudio { json_file: ls_file });
    }

    // TFRecord
    if has_tfrecord_format(root) {
        let record_files = find_tfrecord_files(root);
        found_formats.push(DetectedFormat::TFRecord { record_files });
    }

    // Hugging Face Parquet / Arrow
    let hf_files = find_hf_files(root);
    if !hf_files.is_empty() {
        found_formats.push(DetectedFormat::HuggingFace { files: hf_files });
    }

    match found_formats.len() {
        0 => {
            let image_count = count_raw_images(root);
            if image_count > 0 {
                Ok(DetectedFormat::RawImages { image_count })
            } else {
                Ok(DetectedFormat::Unknown)
            }
        }
        1 => Ok(found_formats.into_iter().next().unwrap()),
        _ => {
            if let Some(yolo) = found_formats
                .iter()
                .find(|f| matches!(f, DetectedFormat::YOLO { .. }))
            {
                return Ok(yolo.clone());
            }
            Ok(DetectedFormat::Mixed {
                formats: found_formats,
            })
        }
    }
}

pub(crate) fn is_image_ext(ext: &str) -> bool {
    IMAGE_EXTS.iter().any(|x| x.eq_ignore_ascii_case(ext))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detects_flat_yolo() {
        let dir = std::env::temp_dir().join(format!("dm_flat_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("images")).unwrap();
        fs::create_dir_all(dir.join("labels")).unwrap();
        fs::write(dir.join("labels").join("a.txt"), "0 0.5 0.5 0.1 0.1\n").unwrap();
        let fmt = detect_format(&dir).unwrap();
        assert!(matches!(fmt, DetectedFormat::YOLO { .. }));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_split_yolo_and_roboflow_coco_and_hf() {
        let dir = std::env::temp_dir().join(format!("dm_det_multi_{}", uuid::Uuid::new_v4()));
        let rf_coco = dir.join("rf_coco");
        fs::create_dir_all(rf_coco.join("train")).unwrap();
        fs::create_dir_all(rf_coco.join("valid")).unwrap();
        fs::write(
            rf_coco.join("train").join("_annotations.coco.json"),
            r#"{"images":[],"annotations":[],"categories":[]}"#,
        )
        .unwrap();
        fs::write(
            rf_coco.join("valid").join("_annotations.coco.json"),
            r#"{"images":[],"annotations":[],"categories":[]}"#,
        )
        .unwrap();
        let fmt = detect_format(&rf_coco).unwrap();
        assert!(matches!(fmt, DetectedFormat::Mixed { formats } if formats.len() == 2));

        let hf_dir = dir.join("hf_ds");
        fs::create_dir_all(hf_dir.join("data")).unwrap();
        fs::write(hf_dir.join("data").join("train-00000.parquet"), b"dummy").unwrap();
        let fmt_hf = detect_format(&hf_dir).unwrap();
        assert!(matches!(fmt_hf, DetectedFormat::HuggingFace { files } if files.len() == 1));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_raw_images_folder() {
        let dir = std::env::temp_dir().join(format!("dm_raw_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        // Empty directory should be Unknown
        let fmt_empty = detect_format(&dir).unwrap();
        assert!(matches!(fmt_empty, DetectedFormat::Unknown));

        // Add images in root and subfolder, plus hidden & generated dirs that must be skipped
        fs::write(dir.join("img1.jpg"), b"dummy").unwrap();
        fs::create_dir_all(dir.join("nested")).unwrap();
        fs::write(dir.join("nested").join("img2.PNG"), b"dummy").unwrap();
        fs::create_dir_all(dir.join(".hidden")).unwrap();
        fs::write(dir.join(".hidden").join("skip1.jpg"), b"dummy").unwrap();
        fs::create_dir_all(dir.join("exports")).unwrap();
        fs::write(dir.join("exports").join("skip2.png"), b"dummy").unwrap();
        fs::create_dir_all(dir.join("augmented_run1")).unwrap();
        fs::write(dir.join("augmented_run1").join("skip3.jpg"), b"dummy").unwrap();

        let fmt_raw = detect_format(&dir).unwrap();
        assert!(matches!(fmt_raw, DetectedFormat::RawImages { image_count: 2 }));

        let _ = fs::remove_dir_all(&dir);
    }
}

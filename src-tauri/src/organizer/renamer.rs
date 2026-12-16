use crate::formats::unified::UnifiedDataset;
use crate::types::OrganizeConfig;
use anyhow::{anyhow, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug)]
pub struct OrganizeResult {
    pub output_path: String,
    pub affected_files: usize,
    pub skipped_files: usize,
    pub mappings: Vec<FileMapping>,
}

#[derive(Debug, serde::Serialize)]
pub struct FileMapping {
    pub old_path: String,
    pub new_path: String,
    pub old_label_path: Option<String>,
    pub new_label_path: Option<String>,
}

struct TemplateValues<'a> {
    class: &'a str,
    index: usize,
    hash: &'a str,
    date: &'a str,
    original: &'a str,
    ext: &'a str,
}

fn parse_width(fmt: &str) -> usize {
    let digits: String = fmt.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or(0)
}

fn resolve_token(token: &str, values: &TemplateValues) -> Option<String> {
    match token {
        "class" => Some(values.class.to_string()),
        "hash" => Some(values.hash.to_string()),
        "date" => Some(values.date.to_string()),
        "original" => Some(values.original.to_string()),
        "ext" => Some(values.ext.to_string()),
        _ if token == "index" || token.starts_with("index:") => {
            let width = token.split_once(':').map(|(_, f)| parse_width(f)).unwrap_or(0);
            Some(if width > 0 {
                format!("{:0width$}", values.index, width = width)
            } else {
                values.index.to_string()
            })
        }
        _ => None,
    }
}

fn render_template(template: &str, values: &TemplateValues) -> String {
    let mut out = String::new();
    let mut chars = template.chars().peekable();

    while let Some(c) = chars.next() {
        if c != '{' {
            out.push(c);
            continue;
        }

        let mut token = String::new();
        let mut closed = false;
        while let Some(&next) = chars.peek() {
            if next == '}' {
                chars.next();
                closed = true;
                break;
            }
            token.push(next);
            chars.next();
        }

        if closed {
            if let Some(value) = resolve_token(&token, values) {
                out.push_str(&value);
            } else {
                out.push('{');
                out.push_str(&token);
                out.push('}');
            }
        } else {
            out.push('{');
            out.push_str(&token);
        }
    }

    out
}

/// Longest stem the organizer produces, so `stem + ext` stays under the shared file-name cap and
/// the image and its label keep the same (untruncated) stem.
const MAX_STEM_CHARS: usize = 120;

/// Turns a class name / rendered template into one safe file-name component: path separators
/// and other Windows-invalid characters become `_` (so `cat/dog` stays one folder), then the
/// shared sanitizer handles trailing dots/spaces, device names (CON, NUL, COM1...) and length.
fn sanitize(name: &str) -> String {
    let mapped: String = name
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    crate::workspace::safe_path::sanitize_file_name(&mapped, "unnamed")
}

fn sanitize_stem(stem: &str) -> String {
    let s = sanitize(stem);
    if s.chars().count() <= MAX_STEM_CHARS {
        return s;
    }
    let cut: String = s.chars().take(MAX_STEM_CHARS).collect();
    sanitize(&cut)
}

fn unique_dir(base: &Path) -> PathBuf {
    if !base.exists() {
        return base.to_path_buf();
    }
    let mut counter = 1;
    loop {
        let candidate = PathBuf::from(format!("{}_{}", base.to_string_lossy(), counter));
        if !candidate.exists() {
            return candidate;
        }
        counter += 1;
    }
}

fn clean_source_path(path: &str) -> PathBuf {
    PathBuf::from(path.strip_prefix("file://").unwrap_or(path))
}

enum Conflict {
    Use(PathBuf),
    Skip,
}

fn resolve_conflict(path: &Path, strategy: &str, used: &mut HashSet<PathBuf>) -> Conflict {
    let exists = path.exists() || used.contains(path);
    match strategy {
        "Skip" => {
            if exists {
                Conflict::Skip
            } else {
                used.insert(path.to_path_buf());
                Conflict::Use(path.to_path_buf())
            }
        }
        "Overwrite" => {
            used.insert(path.to_path_buf());
            Conflict::Use(path.to_path_buf())
        }
        "AutoRename" => {
            if !exists {
                used.insert(path.to_path_buf());
                return Conflict::Use(path.to_path_buf());
            }
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let ext = path
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            let mut counter = 1;
            loop {
                let candidate = parent.join(format!("{}_{}{}", stem, counter, ext));
                if !candidate.exists() && !used.contains(&candidate) {
                    used.insert(candidate.clone());
                    return Conflict::Use(candidate);
                }
                counter += 1;
            }
        }
        _ => {
            used.insert(path.to_path_buf());
            Conflict::Use(path.to_path_buf())
        }
    }
}

pub fn organize_dataset(dataset: UnifiedDataset, config: OrganizeConfig) -> Result<OrganizeResult> {
    if dataset.images.is_empty() {
        return Err(anyhow!("Dataset contains no images to organize"));
    }

    let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
    let base_output = Path::new(&dataset.info.path).join(format!("organized_{}", timestamp));
    let output_dir = unique_dir(&base_output);
    organize_dataset_to_dir(dataset, config, &output_dir)
}

pub fn organize_dataset_to_dir(
    dataset: UnifiedDataset,
    config: OrganizeConfig,
    output_dir: &Path,
) -> Result<OrganizeResult> {
    if dataset.images.is_empty() {
        return Err(anyhow!("Dataset contains no images to organize"));
    }

    let output_dir = output_dir.to_path_buf();
    let images_dir = output_dir.join("images");
    let labels_dir = output_dir.join("labels");

    if !config.dry_run {
        if config.create_class_folders {
            for category in &dataset.categories {
                let class_dir = sanitize(&category.name);
                fs::create_dir_all(images_dir.join(&class_dir))?;
                fs::create_dir_all(labels_dir.join(&class_dir))?;
            }
        } else {
            fs::create_dir_all(&images_dir)?;
            fs::create_dir_all(&labels_dir)?;
        }
    }

    let mut mappings = Vec::new();
    let mut class_counters: HashMap<u64, usize> = HashMap::new();
    let mut used_image_paths: HashSet<PathBuf> = HashSet::new();
    let mut used_label_paths: HashSet<PathBuf> = HashSet::new();
    let mut skipped_files = 0usize;

    for image in &dataset.images {
        let primary_class = find_primary_class(image);
        let class_name = dataset
            .categories
            .iter()
            .find(|c| c.id == primary_class)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| format!("class_{}", primary_class));
        let class_dir = sanitize(&class_name);

        let counter = class_counters.entry(primary_class).or_insert(0);
        *counter += 1;

        let source_path = clean_source_path(&image.source_path);
        let ext = Path::new(&image.file_name)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let original_stem = Path::new(&image.file_name)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| image.file_name.clone());

        let values = TemplateValues {
            class: &class_name,
            index: *counter,
            hash: &Uuid::new_v4().to_string()[..8],
            date: &chrono::Utc::now().format("%Y%m%d").to_string(),
            original: &original_stem,
            ext: &(if ext.is_empty() { String::new() } else { format!(".{}", ext) }),
        };
        let rendered = render_template(&config.naming_template, &values);

        let ext_with_dot = if ext.is_empty() { String::new() } else { format!(".{}", ext) };
        let cut = rendered.len().saturating_sub(ext_with_dot.len());
        let stem = if !ext_with_dot.is_empty()
            && rendered.len() >= ext_with_dot.len()
            && rendered.is_char_boundary(cut)
            && rendered[cut..].to_lowercase() == ext_with_dot.to_lowercase()
        {
            rendered[..cut].to_string()
        } else {
            rendered.clone()
        };
        let stem = sanitize_stem(&stem);
        let image_name = sanitize(&format!("{}{}", stem, ext_with_dot));
        let label_name = sanitize(&format!("{}.txt", stem));

        let (image_parent, label_parent) = if config.create_class_folders {
            (images_dir.join(&class_dir), labels_dir.join(&class_dir))
        } else {
            (images_dir.clone(), labels_dir.clone())
        };
        let new_image_path = image_parent.join(&image_name);
        let new_label_path = label_parent.join(&label_name);

        let final_image_path = match resolve_conflict(&new_image_path, &config.conflict_strategy, &mut used_image_paths) {
            Conflict::Use(path) => path,
            Conflict::Skip => {
                skipped_files += 1;
                continue;
            }
        };
        let final_label_path = match resolve_conflict(&new_label_path, &config.conflict_strategy, &mut used_label_paths) {
            Conflict::Use(path) => path,
            Conflict::Skip => final_label_path_fallback(&new_label_path, &mut used_label_paths),
        };

        if !config.dry_run {
            if let Some(parent) = final_image_path.parent() {
                fs::create_dir_all(parent)?;
            }
            if let Some(parent) = final_label_path.parent() {
                fs::create_dir_all(parent)?;
            }

            fs::copy(&source_path, &final_image_path).with_context(|| {
                format!("failed to copy {} -> {}", source_path.display(), final_image_path.display())
            })?;

            let source_len = fs::metadata(&source_path).map(|m| m.len()).unwrap_or(0);
            let dest_len = fs::metadata(&final_image_path).map(|m| m.len()).unwrap_or(0);
            if source_len > 0 && dest_len == 0 {
                return Err(anyhow!(
                    "copied image is empty (source may be a cloud placeholder): {}",
                    final_image_path.display()
                ));
            }

            let label_content = if image.annotations.is_empty() {
                find_label_file(&image.source_path).and_then(|p| fs::read_to_string(p).ok())
            } else {
                Some(generate_yolo_labels(image, &dataset))
            };
            if let Some(content) = label_content {
                fs::write(&final_label_path, content)?;
            }
        }

        mappings.push(FileMapping {
            old_path: image.source_path.clone(),
            new_path: final_image_path.to_string_lossy().to_string(),
            old_label_path: find_label_file(&image.source_path),
            new_label_path: Some(final_label_path.to_string_lossy().to_string()),
        });
    }

    if !config.dry_run {
        if !dataset.categories.is_empty() {
            let class_names: Vec<String> = dataset.categories.iter().map(|c| c.name.clone()).collect();
            fs::write(output_dir.join("classes.txt"), class_names.join("\n"))?;
        } else {
            let classes_src = Path::new(&dataset.info.path).join("classes.txt");
            if classes_src.exists() {
                fs::copy(classes_src, output_dir.join("classes.txt"))?;
            }
        }
    }

    Ok(OrganizeResult {
        output_path: output_dir.to_string_lossy().to_string(),
        affected_files: mappings.len(),
        skipped_files,
        mappings,
    })
}

fn final_label_path_fallback(path: &Path, used: &mut HashSet<PathBuf>) -> PathBuf {
    used.insert(path.to_path_buf());
    path.to_path_buf()
}

fn find_primary_class(image: &crate::formats::unified::UnifiedImage) -> u64 {
    let mut class_counts: HashMap<u64, usize> = HashMap::new();
    for ann in &image.annotations {
        *class_counts.entry(ann.category_id).or_insert(0) += 1;
    }
    class_counts
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(id, _)| id)
        .unwrap_or(0)
}

fn find_label_file(image_path: &str) -> Option<String> {
    let clean = image_path.strip_prefix("file://").unwrap_or(image_path);
    let path = Path::new(clean);
    let stem = path.file_stem()?.to_string_lossy();
    let parent = path.parent()?;
    let candidates = [
        parent.join(format!("{}.txt", stem)),
        parent.parent()?.join("labels").join(format!("{}.txt", stem)),
    ];
    candidates
        .into_iter()
        .find(|p| p.exists())
        .map(|p| p.to_string_lossy().to_string())
}

fn generate_yolo_labels(image: &crate::formats::unified::UnifiedImage, dataset: &UnifiedDataset) -> String {
    let mut content = String::new();
    for ann in &image.annotations {
        let class_idx = if dataset.categories.is_empty() {
            Some(ann.category_id as usize)
        } else {
            dataset.categories.iter().position(|c| c.id == ann.category_id)
        };
        if let Some(idx) = class_idx {
            let (x_center, y_center, w, h) = ann.bbox.to_yolo(image.width, image.height);
            content.push_str(&format!(
                "{} {:.6} {:.6} {:.6} {:.6}\n",
                idx, x_center, y_center, w, h
            ));
        }
    }
    content
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::{BBox, Category, DatasetInfo, UnifiedAnnotation, UnifiedImage};
    use crate::types::DetectedFormat;

    fn temp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("dm_org_{}_{}", tag, std::process::id()))
    }

    fn build_dataset(root: &Path) -> UnifiedDataset {
        let images_dir = root.join("images");
        let labels_dir = root.join("labels");
        fs::create_dir_all(&images_dir).unwrap();
        fs::create_dir_all(&labels_dir).unwrap();

        let img = image::RgbImage::from_pixel(40, 30, image::Rgb([10, 20, 30]));
        img.save(images_dir.join("a.jpg")).unwrap();
        fs::write(labels_dir.join("a.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();

        UnifiedDataset {
            info: DatasetInfo {
                name: "test".to_string(),
                path: root.to_string_lossy().to_string(),
                total_images: 1,
                total_annotations: 1,
                class_distribution: HashMap::new(),                task_type: Default::default(),
                kpt_shape: None,
            },
            images: vec![UnifiedImage {
                id: 0,
                file_name: "a.jpg".to_string(),
                width: 40,
                height: 30,
                annotations: vec![UnifiedAnnotation {
                    id: 0,
                    image_id: 0,
                    category_id: 0,
                    bbox: BBox::new(8.0, 6.0, 8.0, 6.0),
                    segmentation: None,
                    obb: None,
                    keypoints: None,
                    area: 48.0,
                    iscrowd: false,
                    is_draft: false,
                    confidence: None,
                }],
                source_format: DetectedFormat::YOLO { classes_file: None },
                source_path: images_dir.join("a.jpg").to_string_lossy().to_string(),
            }],
            categories: vec![Category {
                id: 0,
                name: "class_0".to_string(),
                supercategory: None,
                color: "#3B82F6".to_string(),
                keypoint_names: None,
                skeleton: None,
            }],
        }
    }

    fn config(dry_run: bool) -> OrganizeConfig {
        OrganizeConfig {
            naming_template: "{class}_{index:06d}{ext}".to_string(),
            create_class_folders: true,
            conflict_strategy: "AutoRename".to_string(),
            dry_run,
        }
    }

    #[test]
    fn sanitize_handles_windows_reserved_and_trailing_chars() {
        for raw in ["CON", "prn", "Aux", "NUL", "COM1", "com9", "LPT1", "lpt9", "CON.", "nul ", "COM1. ."] {
            let out = sanitize(raw);
            assert!(out.starts_with('_'), "{raw:?} -> {out:?}");
            assert!(!out.ends_with('.') && !out.ends_with(' '), "{raw:?} -> {out:?}");
        }
        assert_eq!(sanitize("cat/dog"), "cat_dog");
        assert_eq!(sanitize("a\\b:c"), "a_b_c");
        assert_eq!(sanitize("name. . "), "name");
        assert_eq!(sanitize(".."), "unnamed");
        assert_eq!(sanitize("   "), "unnamed");
        assert_eq!(sanitize("CONSOLE"), "CONSOLE");
        let long = sanitize_stem(&"x".repeat(500));
        assert_eq!(long.chars().count(), MAX_STEM_CHARS);
    }

    #[test]
    fn organize_renames_reserved_class_and_template_names() {
        let dir = temp_dir("reserved");
        let _ = fs::remove_dir_all(&dir);
        let mut dataset = build_dataset(&dir);
        for cat in dataset.categories.iter_mut() {
            cat.name = "CON".to_string();
        }
        let mut cfg = config(false);
        cfg.naming_template = "nul".to_string();
        let out = dir.join("organized");
        let result = organize_dataset_to_dir(dataset, cfg, &out).unwrap();
        assert!(!result.mappings.is_empty());
        for m in &result.mappings {
            let p = Path::new(&m.new_path);
            for comp in p.strip_prefix(&out).unwrap().components() {
                let name = comp.as_os_str().to_string_lossy().to_ascii_uppercase();
                let stem = name.split('.').next().unwrap_or("");
                assert!(stem != "CON" && stem != "NUL", "reserved component in {}", m.new_path);
            }
            assert!(p.exists(), "organized file missing: {}", m.new_path);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn renders_template_with_index_width() {
        let values = TemplateValues {
            class: "cat",
            index: 7,
            hash: "abcd1234",
            date: "20260101",
            original: "src",
            ext: ".jpg",
        };
        assert_eq!(render_template("{class}_{index:06d}{ext}", &values), "cat_000007.jpg");
        assert_eq!(render_template("{index}", &values), "7");
        assert_eq!(render_template("{original}{ext}", &values), "src.jpg");
        assert_eq!(render_template("{unknown}", &values), "{unknown}");
    }

    #[test]
    fn dry_run_writes_nothing() {
        let dir = temp_dir("dry");
        let _ = fs::remove_dir_all(&dir);
        let dataset = build_dataset(&dir);

        let result = organize_dataset(dataset, config(true)).unwrap();
        assert_eq!(result.affected_files, 1);
        assert!(!Path::new(&result.output_path).exists(), "dry run must not create output");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_run_copies_and_names_files() {
        let dir = temp_dir("real");
        let _ = fs::remove_dir_all(&dir);
        let dataset = build_dataset(&dir);

        let result = organize_dataset(dataset, config(false)).unwrap();
        let out = Path::new(&result.output_path);

        let image_path = out.join("images").join("class_0").join("class_0_000001.jpg");
        let label_path = out.join("labels").join("class_0").join("class_0_000001.txt");

        assert!(image_path.exists(), "image missing: {}", image_path.display());
        assert!(label_path.exists(), "label missing: {}", label_path.display());
        assert!(fs::metadata(&image_path).unwrap().len() > 0, "image must not be empty");
        assert!(!fs::read_to_string(&label_path).unwrap().is_empty(), "label must not be empty");

        let _ = fs::remove_dir_all(&dir);
    }
}

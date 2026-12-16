use crate::formats::unified::{
    format_ultralytics_yaml, format_yolo_annotation_line, infer_kpt_shape, infer_task_type,
    polygon_area, BBox, Category, DatasetInfo, Keypoint, TaskType, UnifiedAnnotation,
    UnifiedDataset, UnifiedImage,
};
use crate::types::DetectedFormat;
use crate::workspace::detector;
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "bmp", "gif", "tif", "tiff", "webp"];

/// Class ids / names indices below this bound are materialised as a dense 0..n range.
const MAX_DENSE_CLASSES: usize = 10_000;

#[derive(Debug, Default, Clone)]
pub(crate) struct YoloYamlMeta {
    pub names: Vec<String>,
    pub kpt_shape: Option<[usize; 2]>,
    pub task_hint: Option<TaskType>,
    pub base_path: Option<PathBuf>,
    pub split_paths: Vec<String>,
}

/// Parses a YOLO dataset (Detection, Segmentation, OBB, Pose).
/// Supports flat (`images/` + `labels/`), Roboflow/Ultralytics splits (`train/`, `valid/`, `test/`),
/// and explicit `data.yaml` paths (`path:`, `train:`, `val:`, `test:`, `task:`, `kpt_shape:`, `names:`).
pub fn parse_yolo_dataset(
    root: &Path,
    classes_file: Option<&str>,
    emit_progress: bool,
) -> Result<UnifiedDataset> {
    let yaml_meta = load_yaml_meta(root, classes_file);
    let class_names = if !yaml_meta.names.is_empty() {
        yaml_meta.names.clone()
    } else {
        load_class_names(root, classes_file)
    };

    let task_hint = yaml_meta.task_hint.or_else(|| {
        let lower = root.to_string_lossy().to_ascii_lowercase();
        if lower.contains("-obb") || lower.contains("_obb") || lower.ends_with("obb") {
            Some(TaskType::Obb)
        } else if lower.contains("-pose") || lower.contains("_pose") || lower.ends_with("pose") {
            Some(TaskType::Pose)
        } else if lower.contains("-seg") || lower.contains("_seg") || lower.ends_with("seg") {
            Some(TaskType::Segmentation)
        } else {
            None
        }
    });

    let kpt_shape = yaml_meta.kpt_shape;

    // Discover label directories (from detector + data.yaml split paths)
    // The detector, `sibling_images_dir` and data.yaml resolution build the
    // same directory with different separators (`C:\x\labels` vs
    // `C:/x/labels`), so every de-duplication below compares `path_key`s;
    // comparing raw strings listed each image twice.
    let mut label_dirs = detector::find_label_dirs(root);
    for extra in resolve_yaml_label_dirs(root, &yaml_meta) {
        let key = path_key(&extra);
        if !label_dirs.iter().any(|d| path_key(d) == key) {
            label_dirs.push(extra);
        }
    }
    if label_dirs.is_empty() {
        label_dirs.push(root.to_path_buf());
    }

    let mut images: Vec<UnifiedImage> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut max_class_id: u64 = 0;

    for labels_dir in &label_dirs {
        let images_dir = detector::sibling_images_dir(labels_dir);
        let (image_index, all_images) = build_image_index(&images_dir);

        let entries: Vec<PathBuf> = WalkDir::new(labels_dir)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("txt"))
                    .unwrap_or(false)
            })
            .filter(|e| !is_meta_label_file(e.path()))
            .map(|e| e.path().to_path_buf())
            .collect();

        let _ = emit_progress;

        let mut parsed: Vec<UnifiedImage> = entries
            .par_iter()
            .filter_map(|label_path| {
                let stem = label_path.file_stem().and_then(|s| s.to_str())?;
                // `labels/val/img1.txt` belongs to `images/val/img1.*`. Looking
                // up by stem alone matched `images/train/img1.*` when two
                // splits share a file name, dropping one image and attaching
                // its boxes to the other.
                let mirrored = label_path
                    .parent()
                    .and_then(|dir| dir.strip_prefix(labels_dir).ok())
                    .map(|rel| images_dir.join(rel))
                    .and_then(|dir| find_image_in_dir(&dir, stem));
                let image_path = mirrored
                    .or_else(|| image_index.get(stem).cloned())
                    .or_else(|| find_image_file(&images_dir, stem))
                    .or_else(|| find_image_file(labels_dir, stem))?;

                if !image_path.exists() {
                    return None;
                }

                let (width, height) = get_image_dimensions(&image_path).ok()?;
                let mut annotation_id = 0u64;
                let annotations = parse_yolo_labels_with_meta(
                    label_path,
                    width,
                    height,
                    &mut annotation_id,
                    task_hint,
                    kpt_shape,
                )
                .ok()?;

                let file_name = image_path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| stem.to_string());

                Some(UnifiedImage {
                    id: 0,
                    file_name,
                    width,
                    height,
                    annotations,
                    source_format: DetectedFormat::YOLO {
                        classes_file: classes_file.map(|s| s.to_string()),
                    },
                    source_path: normalize_path(&image_path),
                })
            })
            .collect();

        max_class_id = max_class_id.max(
            parsed
                .iter()
                .flat_map(|img| img.annotations.iter())
                .map(|a| a.category_id)
                .max()
                .unwrap_or(0),
        );

        for img in parsed.drain(..) {
            if seen_paths.insert(path_key(Path::new(&img.source_path))) {
                images.push(img);
            }
        }

        // Images without a label file. Use every image, not the stem index,
        // which keeps only one of several same-named files.
        let mut extra_paths = all_images;
        extra_paths.sort();
        for img_path in extra_paths {
            let norm = normalize_path(&img_path);
            if !seen_paths.insert(path_key(&img_path)) {
                continue;
            }
            let Ok((width, height)) = get_image_dimensions(&img_path) else {
                continue;
            };
            let file_name = img_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            images.push(UnifiedImage {
                id: 0,
                file_name,
                width,
                height,
                annotations: Vec::new(),
                source_format: DetectedFormat::YOLO {
                    classes_file: classes_file.map(|s| s.to_string()),
                },
                source_path: norm,
            });
        }
    }

    for (i, img) in images.iter_mut().enumerate() {
        img.id = i as u64;
        for ann in &mut img.annotations {
            ann.image_id = i as u64;
        }
    }

    // Class ids come from untrusted label files: a line such as
    // `18446744073709551615 0.5 0.5 0.1 0.1` must neither overflow nor make us allocate
    // billions of categories. Ids up to MAX_DENSE_CLASSES stay contiguous (YOLO index
    // semantics); larger ids get one category each.
    let dense_max = if max_class_id < MAX_DENSE_CLASSES as u64 {
        max_class_id
    } else {
        images
            .iter()
            .flat_map(|img| img.annotations.iter().map(|a| a.category_id))
            .filter(|id| *id < MAX_DENSE_CLASSES as u64)
            .max()
            .unwrap_or(0)
    };
    let dense_count = (dense_max as usize + 1)
        .max(class_names.len().min(MAX_DENSE_CLASSES))
        .max(1);
    let sparse_ids: std::collections::BTreeSet<u64> = images
        .iter()
        .flat_map(|img| img.annotations.iter().map(|a| a.category_id))
        .filter(|id| *id >= dense_count as u64)
        .collect();
    let category_ids: Vec<u64> = (0..dense_count as u64).chain(sparse_ids).collect();
    let categories: Vec<Category> = category_ids
        .into_iter()
        .map(|id| (id, id as usize))
        .map(|(id, i)| Category {
            id,
            name: class_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("class_{}", i)),
            supercategory: None,
            color: generate_color(i),
            keypoint_names: None,
            skeleton: None,
        })
        .collect();

    let inferred_task = infer_task_type(&images);
    let final_kpt_shape = kpt_shape.or_else(|| infer_kpt_shape(&images));

    Ok(UnifiedDataset {
        info: DatasetInfo {
            task_type: inferred_task,
            kpt_shape: final_kpt_shape,
            ..DatasetInfo::default()
        },
        images,
        categories,
    })
}

pub fn write_yolo_dataset(
    dataset: &UnifiedDataset,
    output_dir: &Path,
    options: crate::types::ConvertOptions,
) -> Result<()> {
    let images_dir = output_dir.join("images");
    let labels_dir = output_dir.join("labels");
    fs::create_dir_all(&images_dir)?;
    fs::create_dir_all(&labels_dir)?;

    let classes_file = output_dir.join("classes.txt");
    let class_names: Vec<String> = dataset
        .categories
        .iter()
        .map(|c| {
            options
                .class_mapping
                .as_ref()
                .and_then(|m| m.get(&c.name))
                .cloned()
                .unwrap_or_else(|| c.name.clone())
        })
        .collect();
    fs::write(&classes_file, class_names.join("\n"))?;

    for image in &dataset.images {
        let dst_path = unique_path(&images_dir, &image.file_name);
        let clean_src = image.source_path.strip_prefix("file://").unwrap_or(&image.source_path);
        let src_path = Path::new(clean_src);
        if src_path.exists() {
            fs::copy(src_path, &dst_path)?;
        } else {
            fs::write(&dst_path, b"")?;
        }

        let label_name = dst_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| image.id.to_string())
            + ".txt";
        let label_path = labels_dir.join(label_name);

        let mut label_content = String::new();
        for ann in &image.annotations {
            if let Some(class_idx) = dataset.categories.iter().position(|c| c.id == ann.category_id) {
                label_content.push_str(&format_yolo_annotation_line(
                    ann,
                    class_idx,
                    image.width,
                    image.height,
                ));
                label_content.push('\n');
            }
        }
        fs::write(&label_path, label_content)?;
    }

    let task_type = infer_task_type(&dataset.images);
    let kpt_shape = dataset.info.kpt_shape.or_else(|| infer_kpt_shape(&dataset.images));
    let yaml_content = format_ultralytics_yaml(
        output_dir,
        "images",
        "images",
        None,
        &class_names,
        kpt_shape,
        task_type,
    );
    fs::write(output_dir.join("data.yaml"), yaml_content)?;

    Ok(())
}

fn build_image_index(images_dir: &Path) -> (HashMap<String, PathBuf>, Vec<PathBuf>) {
    let mut index = HashMap::new();
    let mut all = Vec::new();
    if !images_dir.is_dir() {
        return (index, all);
    }
    for entry in WalkDir::new(images_dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
    {
        let path = entry.path();
        let is_image = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|ext| IMAGE_EXTS.iter().any(|x| x.eq_ignore_ascii_case(ext)))
            .unwrap_or(false);
        if !is_image {
            continue;
        }
        all.push(path.to_path_buf());
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            index.entry(stem.to_string()).or_insert_with(|| path.to_path_buf());
        }
    }
    (index, all)
}

/// Image `<stem>.<ext>` directly inside `dir` (no recursion).
fn find_image_in_dir(dir: &Path, stem: &str) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for ext in IMAGE_EXTS {
        for e in [ext.to_string(), ext.to_ascii_uppercase()] {
            let candidate = dir.join(format!("{}.{}", stem, e));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Comparison key for paths that may differ only in separators, a `\\?\`
/// prefix or (on Windows) letter case.
fn path_key(path: &Path) -> String {
    let s = normalize_path(path).replace('\\', "/");
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

fn find_yaml_candidates(root: &Path, classes_file: Option<&str>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(custom) = classes_file {
        let p = PathBuf::from(custom);
        if p.extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"))
            == Some(true)
        {
            candidates.push(p);
        }
    }
    for name in &["data.yaml", "data.yml", "dataset.yaml", "dataset.yml"] {
        let p = root.join(name);
        if p.is_file() && !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    for entry in WalkDir::new(root)
        .max_depth(2)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        let p = entry.path();
        if p.is_file() {
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if (ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"))
                    && !candidates.contains(&p.to_path_buf())
                {
                    candidates.push(p.to_path_buf());
                }
            }
        }
    }
    candidates
}

fn load_yaml_meta(root: &Path, classes_file: Option<&str>) -> YoloYamlMeta {
    for path in find_yaml_candidates(root, classes_file) {
        if let Ok(content) = fs::read_to_string(&path) {
            let meta = parse_yaml_meta(&content, path.parent().unwrap_or(root));
            if !meta.names.is_empty()
                || meta.kpt_shape.is_some()
                || meta.task_hint.is_some()
                || !meta.split_paths.is_empty()
            {
                return meta;
            }
        }
    }
    YoloYamlMeta::default()
}

pub(crate) fn parse_yaml_meta(content: &str, yaml_dir: &Path) -> YoloYamlMeta {
    let mut meta = YoloYamlMeta::default();
    meta.names = parse_names_from_yaml(content);

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if raw_line.starts_with(' ') || raw_line.starts_with('\t') {
            continue;
        }
        let Some((key, val_raw)) = trimmed.split_once(':') else {
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let val = val_raw
            .split('#')
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches(|c| c == '\'' || c == '"')
            .trim();

        match key.as_str() {
            "path" if !val.is_empty() => {
                let p = PathBuf::from(val);
                meta.base_path = Some(if p.is_absolute() { p } else { yaml_dir.join(p) });
            }
            "train" | "val" | "valid" | "test" if !val.is_empty() => {
                meta.split_paths.push(val.to_string());
            }
            "task" => match val.to_ascii_lowercase().as_str() {
                "segment" | "segmentation" | "seg" => meta.task_hint = Some(TaskType::Segmentation),
                "obb" => meta.task_hint = Some(TaskType::Obb),
                "pose" | "keypoints" => meta.task_hint = Some(TaskType::Pose),
                "detect" | "detection" => meta.task_hint = Some(TaskType::Detection),
                _ => {}
            },
            "kpt_shape" => {
                let inner = val.trim_start_matches('[').trim_end_matches(']');
                let nums: Vec<usize> = inner
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
                if nums.len() == 2 && nums[0] > 0 && (nums[1] == 2 || nums[1] == 3) {
                    meta.kpt_shape = Some([nums[0], nums[1]]);
                    if meta.task_hint.is_none() {
                        meta.task_hint = Some(TaskType::Pose);
                    }
                }
            }
            _ => {}
        }
    }

    meta
}

fn resolve_yaml_label_dirs(root: &Path, meta: &YoloYamlMeta) -> Vec<PathBuf> {
    let base = meta
        .base_path
        .as_deref()
        .filter(|p| p.is_dir())
        .unwrap_or(root);

    let mut out = Vec::new();
    for sp in &meta.split_paths {
        let p = PathBuf::from(sp);
        let candidate = if p.is_absolute() {
            p
        } else {
            let joined = base.join(&p);
            if joined.exists() {
                joined
            } else {
                root.join(sp.trim_start_matches("../").trim_start_matches("./"))
            }
        };

        if !candidate.is_dir() {
            continue;
        }
        // Standard Ultralytics: train: train/images -> labels is sibling train/labels
        if candidate
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("images"))
            == Some(true)
        {
            if let Some(parent) = candidate.parent() {
                let lbl = parent.join("labels");
                if lbl.is_dir() && !out.contains(&lbl) {
                    out.push(lbl);
                    continue;
                }
            }
        }
        // Or train: images/train -> labels/train
        let norm = candidate.to_string_lossy().replace('\\', "/");
        if let Some(replaced) = norm.rfind("/images/").map(|idx| {
            format!("{}/labels/{}", &norm[..idx], &norm[idx + "/images/".len()..])
        }) {
            let lbl = PathBuf::from(replaced);
            if lbl.is_dir() && !out.contains(&lbl) {
                out.push(lbl);
                continue;
            }
        }
        let nested_lbl = candidate.join("labels");
        if nested_lbl.is_dir() && !out.contains(&nested_lbl) {
            out.push(nested_lbl);
        }
    }
    out
}

fn load_class_names(root: &Path, classes_file: Option<&str>) -> Vec<String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(custom) = classes_file {
        candidates.push(PathBuf::from(custom));
    }
    for name in &["classes.txt", "obj.names", "classes.names", "data.yaml", "data.yml"] {
        candidates.push(root.join(name));
    }
    for entry in WalkDir::new(root)
        .max_depth(3)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
            let lower = fname.to_ascii_lowercase();
            if lower == "classes.txt"
                || lower == "obj.names"
                || lower == "classes.names"
                || lower == "data.yaml"
                || lower == "data.yml"
            {
                candidates.push(path.to_path_buf());
            }
        }
    }

    for path in candidates {
        if !path.exists() {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let names = if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"))
            == Some(true)
        {
            parse_names_from_yaml(&content)
        } else {
            content
                .lines()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        if !names.is_empty() {
            return names;
        }
    }
    Vec::new()
}

pub(crate) fn parse_names_from_yaml(content: &str) -> Vec<String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut names: Vec<(Option<usize>, String)> = Vec::new();
    let mut in_names = false;
    let mut order: Vec<String> = Vec::new();

    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("names:") {
            in_names = true;
            let rest = rest.trim();
            if rest.starts_with('[') {
                let inner = rest.trim_start_matches('[').trim_end_matches(']');
                for item in inner.split(',') {
                    let name = item.trim().trim_matches(|c| c == '\'' || c == '"').trim();
                    if !name.is_empty() {
                        order.push(name.to_string());
                    }
                }
                if !order.is_empty() {
                    return order;
                }
            }
            continue;
        }
        if in_names {
            if !line.starts_with(' ') && !line.starts_with('\t') {
                break;
            }
            let entry = trimmed;
            if let Some((key, value)) = entry.split_once(':') {
                let name = value.trim().trim_matches(|c| c == '\'' || c == '"').trim();
                if name.is_empty() {
                    continue;
                }
                if let Ok(idx) = key.trim().parse::<usize>() {
                    names.push((Some(idx), name.to_string()));
                } else {
                    order.push(name.to_string());
                }
            } else {
                let name = entry
                    .trim_start_matches('-')
                    .trim()
                    .trim_matches(|c| c == '\'' || c == '"');
                if !name.is_empty() {
                    order.push(name.to_string());
                }
            }
        }
    }

    if !names.is_empty() {
        // Indices come from an untrusted data.yaml; `{99999999999: x}` must not allocate a
        // giant vector (OOM abort) or overflow `max_idx + 1`.
        let max_idx = names
            .iter()
            .filter_map(|(i, _)| *i)
            .filter(|i| *i < MAX_DENSE_CLASSES)
            .max()
            .unwrap_or(0);
        let mut result = vec![String::new(); max_idx + 1];
        for (idx, name) in names {
            if let Some(i) = idx {
                if i < result.len() {
                    result[i] = name;
                }
            }
        }
        if result.iter().any(|s| !s.is_empty()) {
            return result;
        }
    }
    order
}

fn is_meta_label_file(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|stem| {
            let lower = stem.to_ascii_lowercase();
            lower == "classes"
                || lower == "obj"
                || lower == "readme"
                || lower == "train"
                || lower == "val"
                || lower == "test"
                || lower == "notes"
        })
        .unwrap_or(false)
}

fn find_image_file(images_dir: &Path, stem: &str) -> Option<PathBuf> {
    if !images_dir.is_dir() {
        return None;
    }
    for ext in IMAGE_EXTS {
        let candidate = images_dir.join(format!("{}.{}", stem, ext));
        if candidate.exists() {
            return Some(candidate);
        }
        let upper = images_dir.join(format!("{}.{}", stem, ext.to_ascii_uppercase()));
        if upper.exists() {
            return Some(upper);
        }
    }
    WalkDir::new(images_dir)
        .max_depth(3)
        .into_iter()
        .filter_map(|e| e.ok())
        .find(|e| {
            e.file_type().is_file()
                && e.path().file_stem().and_then(|s| s.to_str()) == Some(stem)
                && e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| IMAGE_EXTS.iter().any(|x| x.eq_ignore_ascii_case(ext)))
                    .unwrap_or(false)
        })
        .map(|e| e.path().to_path_buf())
}

fn is_rectangle_quad(pts: &[(f32, f32); 4]) -> bool {
    let dist2 = |a: (f32, f32), b: (f32, f32)| -> f32 {
        let dx = a.0 - b.0;
        let dy = a.1 - b.1;
        dx * dx + dy * dy
    };
    let e0 = dist2(pts[0], pts[1]).sqrt();
    let e1 = dist2(pts[1], pts[2]).sqrt();
    let e2 = dist2(pts[2], pts[3]).sqrt();
    let e3 = dist2(pts[3], pts[0]).sqrt();
    if e0 < 1e-3 || e1 < 1e-3 || e2 < 1e-3 || e3 < 1e-3 {
        return false;
    }
    let opp1 = (e0 - e2).abs() / e0.max(e2);
    let opp2 = (e1 - e3).abs() / e1.max(e3);
    if opp1 > 0.15 || opp2 > 0.15 {
        return false;
    }
    // Check angle at corner 1 roughly 90 degrees
    let v1 = (pts[0].0 - pts[1].0, pts[0].1 - pts[1].1);
    let v2 = (pts[2].0 - pts[1].0, pts[2].1 - pts[1].1);
    let cos_angle = ((v1.0 * v2.0 + v1.1 * v2.1) / (e0 * e1)).abs();
    cos_angle < 0.2
}

fn looks_like_pose_tokens(nums: &[f32]) -> bool {
    if nums.len() < 7 || (nums.len() - 4) % 3 != 0 {
        return false;
    }
    let kpt_slice = &nums[4..];
    kpt_slice.chunks_exact(3).all(|c| {
        let v = c[2];
        (v - v.round()).abs() < 1e-4 && (0.0..=2.0).contains(&v.round())
    })
}

fn parse_yolo_labels_with_meta(
    path: &Path,
    img_w: u32,
    img_h: u32,
    annotation_id: &mut u64,
    task_hint: Option<TaskType>,
    kpt_shape: Option<[usize; 2]>,
) -> Result<Vec<UnifiedAnnotation>> {
    let content = fs::read_to_string(path)?;
    let iw = img_w.max(1) as f32;
    let ih = img_h.max(1) as f32;

    let raw_lines: Vec<(u64, Vec<f32>)> = content
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() {
                return None;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 5 {
                return None;
            }
            let class_id = parts[0].parse::<u64>().ok()?;
            let nums: Vec<f32> = parts[1..]
                .iter()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if nums.len() < 4 {
                return None;
            }
            Some((class_id, nums))
        })
        .collect();

    // If any line has >8 coordinates (i.e. >4 polygon points) and no Pose hint, treat 8-coord lines as seg too.
    let file_has_multi_poly = raw_lines
        .iter()
        .any(|(_, nums)| nums.len() > 8 && nums.len() % 2 == 0 && !looks_like_pose_tokens(nums));

    let mut annotations = Vec::with_capacity(raw_lines.len());

    for (class_id, nums) in raw_lines {
        let n = nums.len();

        // 1. Standard Detection: 4 floats (cx, cy, w, h)
        if n == 4 {
            let bbox = BBox::from_yolo(class_id, nums[0], nums[1], nums[2], nums[3], img_w, img_h);
            annotations.push(UnifiedAnnotation {
                id: *annotation_id,
                image_id: 0,
                category_id: class_id,
                bbox,
                segmentation: None,
                obb: None,
                keypoints: None,
                area: (bbox.width * bbox.height).max(0.0),
                iscrowd: false,
                is_draft: false,
                confidence: None,
            });
            *annotation_id += 1;
            continue;
        }

        // 2. Pose: matches kpt_shape or Pose task hint or 4 + 3*k visibility pattern
        let is_pose_by_shape = kpt_shape
            .map(|[k, d]| n == 4 + k * d)
            .unwrap_or(false);
        let is_pose_by_hint = task_hint == Some(TaskType::Pose)
            && ((n > 4 && (n - 4) % 3 == 0) || (n > 4 && (n - 4) % 2 == 0));
        let is_pose_heuristic =
            task_hint.is_none() && kpt_shape.is_none() && looks_like_pose_tokens(&nums);

        if is_pose_by_shape || is_pose_by_hint || is_pose_heuristic {
            let bbox = BBox::from_yolo(class_id, nums[0], nums[1], nums[2], nums[3], img_w, img_h);
            let stride = kpt_shape
                .map(|[_, d]| d)
                .unwrap_or_else(|| if (n - 4) % 3 == 0 { 3 } else { 2 });
            let mut kpts = Vec::new();
            for chunk in nums[4..].chunks_exact(stride) {
                let kx = chunk[0] * iw;
                let ky = chunk[1] * ih;
                let vis = if stride == 3 {
                    chunk[2].round().clamp(0.0, 2.0) as u8
                } else if chunk[0] == 0.0 && chunk[1] == 0.0 {
                    0
                } else {
                    2
                };
                kpts.push(Keypoint { x: kx, y: ky, visibility: vis });
            }
            annotations.push(UnifiedAnnotation {
                id: *annotation_id,
                image_id: 0,
                category_id: class_id,
                bbox,
                segmentation: None,
                obb: None,
                keypoints: Some(kpts),
                area: (bbox.width * bbox.height).max(0.0),
                iscrowd: false,
                is_draft: false,
                confidence: None,
            });
            *annotation_id += 1;
            continue;
        }

        // 3. OBB: 8 floats (4 corners x1 y1 x2 y2 x3 y3 x4 y4)
        if n == 8 {
            let pts = [
                (nums[0] * iw, nums[1] * ih),
                (nums[2] * iw, nums[3] * ih),
                (nums[4] * iw, nums[5] * ih),
                (nums[6] * iw, nums[7] * ih),
            ];
            let treat_as_obb = match task_hint {
                Some(TaskType::Obb) => true,
                Some(TaskType::Segmentation) => false,
                _ => !file_has_multi_poly && is_rectangle_quad(&pts),
            };
            let bbox = BBox::from_points(&pts);
            let coords = [
                pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1, pts[3].0, pts[3].1,
            ];
            let area = polygon_area(&coords);
            if treat_as_obb {
                annotations.push(UnifiedAnnotation {
                    id: *annotation_id,
                    image_id: 0,
                    category_id: class_id,
                    bbox,
                    segmentation: None,
                    obb: Some(coords),
                    keypoints: None,
                    area,
                    iscrowd: false,
                    is_draft: false,
                    confidence: None,
                });
            } else {
                annotations.push(UnifiedAnnotation {
                    id: *annotation_id,
                    image_id: 0,
                    category_id: class_id,
                    bbox,
                    segmentation: Some(vec![coords.to_vec()]),
                    obb: None,
                    keypoints: None,
                    area,
                    iscrowd: false,
                    is_draft: false,
                    confidence: None,
                });
            }
            *annotation_id += 1;
            continue;
        }

        // 4. Segmentation: even count >= 6 (x1 y1 x2 y2 x3 y3 ...)
        if n >= 6 && n % 2 == 0 {
            let mut poly = Vec::with_capacity(n);
            let mut pts = Vec::with_capacity(n / 2);
            for pair in nums.chunks_exact(2) {
                let px = pair[0] * iw;
                let py = pair[1] * ih;
                poly.push(px);
                poly.push(py);
                pts.push((px, py));
            }
            let bbox = BBox::from_points(&pts);
            let area = polygon_area(&poly);
            annotations.push(UnifiedAnnotation {
                id: *annotation_id,
                image_id: 0,
                category_id: class_id,
                bbox,
                segmentation: Some(vec![poly]),
                obb: None,
                keypoints: None,
                area,
                iscrowd: false,
                is_draft: false,
                confidence: None,
            });
            *annotation_id += 1;
        }
    }

    Ok(annotations)
}

fn get_image_dimensions(path: &Path) -> Result<(u32, u32)> {
    let reader = image::io::Reader::open(path)?.with_guessed_format()?;
    let dimensions = reader.into_dimensions()?;
    Ok((dimensions.0, dimensions.1))
}

fn normalize_path(path: &Path) -> String {
    let s = path.to_string_lossy().to_string();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn unique_path(dir: &Path, file_name: &str) -> PathBuf {
    let base_name = Path::new(file_name)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "image.jpg".to_string());
    let direct = dir.join(&base_name);
    if !direct.exists() {
        return direct;
    }
    let stem = Path::new(&base_name)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "image".to_string());
    let ext = Path::new(&base_name)
        .extension()
        .map(|s| format!(".{}", s.to_string_lossy()))
        .unwrap_or_default();
    let mut counter = 1usize;
    loop {
        let candidate = dir.join(format!("{}_{}{}", stem, counter, ext));
        if !candidate.exists() {
            return candidate;
        }
        counter += 1;
    }
}

pub(crate) fn generate_color(index: usize) -> String {
    let colors = [
        "#3B82F6", "#EF4444", "#10B981", "#F59E0B", "#8B5CF6",
        "#EC4899", "#06B6D4", "#84CC16", "#F97316", "#6366F1",
    ];
    colors[index % colors.len()].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_image(path: &Path) {
        let img = image::RgbImage::from_pixel(100, 80, image::Rgb([128, 128, 128]));
        img.save(path).unwrap();
    }

    #[test]
    fn huge_class_ids_do_not_overflow_or_exhaust_memory() {
        let dir = std::env::temp_dir().join(format!("dm_yolo_huge_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("images")).unwrap();
        fs::create_dir_all(dir.join("labels")).unwrap();
        write_test_image(&dir.join("images").join("a.jpg"));
        fs::write(
            dir.join("labels").join("a.txt"),
            "18446744073709551615 0.5 0.5 0.1 0.1\n4000000000 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.1 0.1\n",
        )
        .unwrap();
        fs::write(
            dir.join("data.yaml"),
            "names:\n  0: cat\n  1: dog\n  99999999999: huge\n  18446744073709551615: max\n",
        )
        .unwrap();

        let ds = parse_yolo_dataset(&dir, None, false).unwrap();
        assert!(ds.categories.len() < 100, "categories: {}", ds.categories.len());
        assert_eq!(ds.categories[0].name, "cat");
        assert_eq!(ds.categories[1].name, "dog");
        let ids: HashSet<u64> = ds.categories.iter().map(|c| c.id).collect();
        let anns = &ds.images[0].annotations;
        assert_eq!(anns.len(), 3);
        for ann in anns {
            assert!(ids.contains(&ann.category_id), "missing category {}", ann.category_id);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_split_layout() {
        let dir = std::env::temp_dir().join(format!("dm_yolo_split_{}", uuid::Uuid::new_v4()));
        let train_img = dir.join("train").join("images");
        let train_lbl = dir.join("train").join("labels");
        fs::create_dir_all(&train_img).unwrap();
        fs::create_dir_all(&train_lbl).unwrap();
        write_test_image(&train_img.join("img1.jpg"));
        fs::write(train_lbl.join("img1.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();
        fs::write(dir.join("data.yaml"), "names: [cat, dog]\n").unwrap();

        let ds = parse_yolo_dataset(&dir, None, false).unwrap();
        assert_eq!(ds.images.len(), 1);
        assert_eq!(ds.categories.len(), 2);
        assert_eq!(ds.categories[0].name, "cat");
        assert_eq!(ds.info.task_type, TaskType::Detection);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_and_writes_yolo_seg_obb_pose() {
        let dir = std::env::temp_dir().join(format!("dm_yolo_tasks_{}", uuid::Uuid::new_v4()));
        // 1. Segmentation
        let seg_dir = dir.join("seg");
        fs::create_dir_all(seg_dir.join("images")).unwrap();
        fs::create_dir_all(seg_dir.join("labels")).unwrap();
        write_test_image(&seg_dir.join("images").join("s.jpg"));
        fs::write(
            seg_dir.join("labels").join("s.txt"),
            "0 0.1 0.1 0.5 0.1 0.5 0.5 0.3 0.6 0.1 0.5\n",
        )
        .unwrap();
        fs::write(seg_dir.join("data.yaml"), "task: segment\nnames: [mask]\n").unwrap();

        let ds_seg = parse_yolo_dataset(&seg_dir, None, false).unwrap();
        assert_eq!(ds_seg.info.task_type, TaskType::Segmentation);
        assert!(ds_seg.images[0].annotations[0].segmentation.is_some());

        // 2. OBB
        let obb_dir = dir.join("obb");
        fs::create_dir_all(obb_dir.join("images")).unwrap();
        fs::create_dir_all(obb_dir.join("labels")).unwrap();
        write_test_image(&obb_dir.join("images").join("o.jpg"));
        fs::write(
            obb_dir.join("labels").join("o.txt"),
            "0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n",
        )
        .unwrap();
        fs::write(obb_dir.join("data.yaml"), "task: obb\nnames: [ship]\n").unwrap();

        let ds_obb = parse_yolo_dataset(&obb_dir, None, false).unwrap();
        assert_eq!(ds_obb.info.task_type, TaskType::Obb);
        assert!(ds_obb.images[0].annotations[0].obb.is_some());

        // 3. Pose with kpt_shape
        let pose_dir = dir.join("pose");
        fs::create_dir_all(pose_dir.join("images")).unwrap();
        fs::create_dir_all(pose_dir.join("labels")).unwrap();
        write_test_image(&pose_dir.join("images").join("p.jpg"));
        fs::write(
            pose_dir.join("labels").join("p.txt"),
            "0 0.5 0.5 0.4 0.4 0.4 0.4 2 0.6 0.6 1\n",
        )
        .unwrap();
        fs::write(
            pose_dir.join("data.yaml"),
            "kpt_shape: [2, 3]\nnames:\n  0: person\n",
        )
        .unwrap();

        let ds_pose = parse_yolo_dataset(&pose_dir, None, false).unwrap();
        assert_eq!(ds_pose.info.task_type, TaskType::Pose);
        assert_eq!(ds_pose.info.kpt_shape, Some([2, 3]));
        assert_eq!(ds_pose.images[0].annotations[0].keypoints.as_ref().unwrap().len(), 2);

        // Roundtrip write Pose
        let pose_out = dir.join("pose_out");
        write_yolo_dataset(
            &ds_pose,
            &pose_out,
            crate::types::ConvertOptions {
                class_mapping: None,
                normalize_coordinates: None,
                output_dir: None,
                export_zip: None,
            },
        )
        .unwrap();
        let yaml = fs::read_to_string(pose_out.join("data.yaml")).unwrap();
        assert!(yaml.contains("kpt_shape: [2, 3]"));
        assert!(yaml.contains("task: pose"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_unannotated_background_images() {
        let dir = std::env::temp_dir().join(format!("dm_yolo_bg_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("images")).unwrap();
        fs::create_dir_all(dir.join("labels")).unwrap();
        write_test_image(&dir.join("images").join("bg.jpg"));
        fs::write(dir.join("classes.txt"), "car\n").unwrap();

        let ds = parse_yolo_dataset(&dir, None, false).unwrap();
        assert_eq!(ds.images.len(), 1);
        assert!(ds.images[0].annotations.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}

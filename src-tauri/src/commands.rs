use crate::{
    converter, formats, mixer, organizer, splitter, workspace,
};
use crate::formats::unified::UnifiedDataset;
use crate::types::*;
use base64::{engine::general_purpose, Engine as _};
use image::{DynamicImage, ImageOutputFormat};
use parking_lot::Mutex;
use rayon::prelude::*;
use std::collections::{hash_map::DefaultHasher, HashMap};
use std::hash::{Hash, Hasher};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;
use tauri::{command, Emitter};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct QualityCacheKey {
    cleaned_path: String,
    file_size: u64,
    mtime_secs: u64,
    bbox_signature: u64,
}

#[derive(Debug, Clone)]
struct CachedImageQuality {
    signature: crate::quality::VisualSignature,
    sharpness: f64,
}

const MAX_QUALITY_CACHE_ENTRIES: usize = 100_000;

lazy_static::lazy_static! {
    static ref OPERATION_HISTORY: Arc<Mutex<Vec<OperationLog>>> = Arc::new(Mutex::new(Vec::new()));
    static ref LAST_DATASET: Arc<Mutex<Option<UnifiedDataset>>> = Arc::new(Mutex::new(None));
    static ref QUALITY_CACHE: Mutex<HashMap<QualityCacheKey, CachedImageQuality>> =
        Mutex::new(HashMap::new());
    static ref QUALITY_POOL: Option<rayon::ThreadPool> = {
        let workers = (std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            / 2)
        .clamp(2, 4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|idx| format!("quality-worker-{idx}"))
            .build()
            .ok()
    };
}

fn add_to_history(log: OperationLog) {
    OPERATION_HISTORY.lock().push(log);
}

fn resolve_dataset(provided: Option<UnifiedDataset>) -> Result<UnifiedDataset, String> {
    provided
        .or_else(|| LAST_DATASET.lock().clone())
        .ok_or_else(|| "No active dataset loaded in memory".to_string())
}

#[command]
pub async fn pick_workspace() -> Result<WorkspaceInfo, String> {
    Err("Use frontend dialog to pick folder".to_string())
}

#[command]
pub async fn detect_workspace_format(path: String) -> Result<DetectedFormat, String> {
    workspace::detector::detect_format(&std::path::PathBuf::from(path))
        .map_err(|e| e.to_string())
}

#[command]
pub async fn prepare_workspace(path: String) -> Result<PrepareWorkspaceResult, String> {
    let input = PathBuf::from(path);
    let (resolved, detected_format, extracted_from_archive, display_name) =
        tokio::task::spawn_blocking(move || workspace::detector::prepare_workspace_path(&input))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
    Ok(PrepareWorkspaceResult {
        resolved_path: resolved.to_string_lossy().to_string(),
        detected_format,
        extracted_from_archive,
        display_name,
    })
}

#[command]
pub async fn scan_workspace(window: tauri::Window, path: String, options: Option<ScanOptions>) -> Result<UnifiedDataset, String> {
    let opts = options.clone().unwrap_or_default();
    let emit_progress = opts.emit_progress.unwrap_or(false);
    let cache_full = opts.offset.is_none() && opts.limit.is_none();

    if emit_progress {
        let _ = window.emit("scan-progress", serde_json::json!({
            "current": 0,
            "total": 100,
            "stage": "detecting",
        }));
    }

    let path_buf = PathBuf::from(path);
    let result = tokio::task::spawn_blocking(move || {
        workspace::scanner::scan_workspace(&path_buf, options)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if cache_full {
        *LAST_DATASET.lock() = Some(result.clone());
    }

    if emit_progress {
        let _ = window.emit("scan-progress", serde_json::json!({
            "current": 100,
            "total": 100,
            "stage": "complete",
        }));
        let _ = window.emit("scan-complete", serde_json::json!({
            "total_images": result.images.len(),
            "total_annotations": result.info.total_annotations,
            "total_classes": result.categories.len(),
        }));
    }

    Ok(result)
}

#[command]
pub async fn convert_format(
    source: Option<UnifiedDataset>,
    target_format: DetectedFormat,
    options: ConvertOptions,
) -> Result<OperationResult, String> {
    let source = resolve_dataset(source)?;
    let output_dir = match options.output_dir.as_ref().filter(|s| !s.trim().is_empty()) {
        Some(dir) => dir.clone(),
        None => std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join("exports")
            .to_string_lossy()
            .to_string(),
    };

    let source_root = source.info.path.clone();
    let dir_existed = Path::new(&output_dir).exists();
    let result = tokio::task::spawn_blocking(move || {
        converter::pipeline::convert_dataset(source, target_format, output_dir, options)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    add_to_history(OperationLog {
        id: uuid::Uuid::new_v4().to_string(),
        operation_type: "convert_format".to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        description: format!("Converted dataset to {:?}", result.format),
        reversible: !dir_existed || Path::new(&result.output_path).is_file(),
        data: serde_json::json!({ "output_path": result.output_path, "source_path": source_root }),
    });

    Ok(OperationResult {
        success: true,
        message: "Conversion completed successfully".to_string(),
        output_path: Some(result.output_path),
        affected_files: Some(result.affected_files),
        split_info: None,
    })
}

#[command]
pub async fn export_label_studio(
    dataset: Option<UnifiedDataset>,
    config: LSExportConfig,
) -> Result<String, String> {
    let dataset = resolve_dataset(dataset)?;
    let source_root = dataset.info.path.clone();
    let output_path = tokio::task::spawn_blocking(move || {
        formats::label_studio::export_label_studio(dataset, config)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    add_to_history(OperationLog {
        id: uuid::Uuid::new_v4().to_string(),
        operation_type: "export_label_studio".to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        description: "Exported dataset to Label Studio format".to_string(),
        reversible: true,
        data: serde_json::json!({ "output_path": output_path, "source_path": source_root }),
    });

    Ok(output_path)
}

#[command]
pub async fn organize_files(
    dataset: Option<UnifiedDataset>,
    config: OrganizeConfig,
) -> Result<OperationResult, String> {
    let dataset = resolve_dataset(dataset)?;
    let config_dry_run = config.dry_run;
    let source_root = dataset.info.path.clone();
    let result = tokio::task::spawn_blocking(move || {
        organizer::renamer::organize_dataset(dataset, config)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if !config_dry_run {
        add_to_history(OperationLog {
            id: uuid::Uuid::new_v4().to_string(),
            operation_type: "organize_files".to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            description: "Organized dataset files".to_string(),
            reversible: true,
            data: serde_json::json!({
                "output_path": result.output_path,
                "source_path": source_root,
                "mappings": result.mappings
            }),
        });
    }

    let message = if config_dry_run {
        format!("Dry run completed. {} files would be processed.", result.affected_files)
    } else if result.skipped_files > 0 {
        format!(
            "Organized {} files ({} skipped).",
            result.affected_files, result.skipped_files
        )
    } else {
        format!("Organized {} files successfully.", result.affected_files)
    };

    Ok(OperationResult {
        success: true,
        message,
        output_path: Some(result.output_path),
        affected_files: Some(result.affected_files),
        split_info: None,
    })
}

#[command]
pub async fn mix_datasets(
    sources: Vec<MixSource>,
    config: MixConfig,
) -> Result<OperationResult, String> {
    let first_source = sources.first().map(|s| s.path.clone()).unwrap_or_default();
    let result = tokio::task::spawn_blocking(move || {
        mixer::mixer::mix_datasets(sources, config)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    add_to_history(OperationLog {
        id: uuid::Uuid::new_v4().to_string(),
        operation_type: "mix_datasets".to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        description: "Mixed multiple datasets".to_string(),
        reversible: true,
        data: serde_json::json!({ "output_path": result.output_path, "source_path": first_source }),
    });

    Ok(OperationResult {
        success: true,
        message: "Datasets mixed successfully".to_string(),
        output_path: Some(result.output_path),
        affected_files: Some(result.affected_files),
        split_info: None,
    })
}

#[command]
pub async fn preview_augmentation(
    image_path: String,
    pipeline: AugmentPipeline,
) -> Result<Vec<String>, String> {
    crate::augment::pipeline::preview_augmentation(&image_path, pipeline)
        .map_err(|e| e.to_string())
}

#[command]
pub async fn run_augmentation(
    dataset: Option<UnifiedDataset>,
    pipeline: AugmentPipeline,
    output_dir: String,
) -> Result<OperationResult, String> {
    let dataset = resolve_dataset(dataset)?;
    let source_root = dataset.info.path.clone();
    let dir_existed = Path::new(&output_dir).exists();
    let result = tokio::task::spawn_blocking(move || {
        crate::augment::pipeline::run_augmentation(dataset, pipeline, output_dir)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    add_to_history(OperationLog {
        id: uuid::Uuid::new_v4().to_string(),
        operation_type: "run_augmentation".to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        description: "Applied augmentation pipeline".to_string(),
        reversible: !dir_existed,
        data: serde_json::json!({ "output_path": result.output_path, "source_path": source_root }),
    });

    Ok(OperationResult {
        success: true,
        message: "Augmentation completed".to_string(),
        output_path: Some(result.output_path),
        affected_files: Some(result.affected_files),
        split_info: None,
    })
}

#[command]
pub async fn split_dataset(
    dataset: Option<UnifiedDataset>,
    config: SplitConfig,
) -> Result<OperationResult, String> {
    let dataset = resolve_dataset(dataset)?;
    let source_root = dataset.info.path.clone();
    let result = tokio::task::spawn_blocking(move || {
        splitter::splitter::split_dataset(dataset, config)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    add_to_history(OperationLog {
        id: uuid::Uuid::new_v4().to_string(),
        operation_type: "split_dataset".to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        description: "Split dataset into train/val/test".to_string(),
        reversible: true,
        data: serde_json::json!({ "output_path": result.output_path, "source_path": source_root }),
    });

    Ok(OperationResult {
        success: true,
        message: "Dataset split completed".to_string(),
        output_path: Some(result.output_path),
        affected_files: Some(result.affected_files),
        split_info: Some(result.split_info),
    })
}

#[command]
pub async fn get_operation_history() -> Result<Vec<OperationLog>, String> {
    Ok(OPERATION_HISTORY.lock().clone())
}

#[command]
pub async fn undo_last_operation() -> Result<OperationResult, String> {
    let candidate = {
        let mut history = OPERATION_HISTORY.lock();
        let Some(last) = history.last() else {
            return Err("No operations to undo".to_string());
        };
        if !last.reversible {
            return Err("Operation is not reversible".to_string());
        }
        history.pop().unwrap()
    };

    let output_str = candidate
        .data
        .get("output_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing output_path in operation log".to_string())?;
    let source_str = candidate
        .data
        .get("source_path")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let target_path = Path::new(output_str);
    if !target_path.exists() {
        return Ok(OperationResult {
            success: true,
            message: format!("Output already removed: {}", output_str),
            output_path: Some(output_str.to_string()),
            affected_files: Some(0),
            split_info: None,
        });
    }

    if !source_str.is_empty() {
        if let (Ok(canon_out), Ok(canon_src)) = (target_path.canonicalize(), Path::new(source_str).canonicalize()) {
            if canon_out == canon_src {
                return Err("Refusing to remove source dataset directory".to_string());
            }
        }
    }

    if target_path.is_file() {
        std::fs::remove_file(target_path).map_err(|e| e.to_string())?;
    } else if target_path.is_dir() {
        std::fs::remove_dir_all(target_path).map_err(|e| e.to_string())?;
    }

    Ok(OperationResult {
        success: true,
        message: format!("Reverted {} ({})", candidate.operation_type, output_str),
        output_path: Some(output_str.to_string()),
        affected_files: None,
        split_info: None,
    })
}

fn build_cached_thumbnail(path_str: &str, size: u32, cache_dir: &Path) -> Result<String, String> {
    let clean = path_str.strip_prefix("file://").unwrap_or(path_str);
    let path = Path::new(clean);
    if !path.exists() {
        return Err("Image file not found".to_string());
    }

    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let file_len = meta.len();
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut hasher = DefaultHasher::new();
    path_str.hash(&mut hasher);
    file_len.hash(&mut hasher);
    mtime_secs.hash(&mut hasher);
    size.hash(&mut hasher);
    let cache_key = format!("{:016x}.jpg", hasher.finish());
    let cache_path = cache_dir.join(cache_key);

    if let Ok(bytes) = std::fs::read(&cache_path) {
        if !bytes.is_empty() {
            return Ok(format!(
                "data:image/jpeg;base64,{}",
                general_purpose::STANDARD.encode(&bytes)
            ));
        }
    }

    let img = image::io::Reader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .decode()
        .map_err(|e| e.to_string())?;
    let thumbnail = img.thumbnail(size, size);

    let mut buffer = Vec::new();
    DynamicImage::ImageRgb8(thumbnail.into_rgb8())
        .write_to(&mut Cursor::new(&mut buffer), ImageOutputFormat::Jpeg(80))
        .map_err(|e| e.to_string())?;

    let tmp_path = cache_dir.join(format!("{}.tmp", uuid::Uuid::new_v4()));
    if std::fs::write(&tmp_path, &buffer).is_ok() {
        let _ = std::fs::rename(&tmp_path, &cache_path);
        let _ = std::fs::remove_file(&tmp_path);
    }

    Ok(format!(
        "data:image/jpeg;base64,{}",
        general_purpose::STANDARD.encode(&buffer)
    ))
}

/// Largest thumbnail edge we render; bigger requests would upscale and can exhaust memory.
const MAX_THUMBNAIL_SIZE: u32 = 1024;

fn clamp_thumbnail_size(max_size: Option<u32>) -> u32 {
    max_size.unwrap_or(256).clamp(1, MAX_THUMBNAIL_SIZE)
}

#[command]
pub async fn generate_thumbnail(image_path: String, max_size: Option<u32>) -> Result<String, String> {
    let size = clamp_thumbnail_size(max_size);
    tokio::task::spawn_blocking(move || {
        let cache_dir = std::env::temp_dir().join("dataset-manager-thumbs");
        let _ = std::fs::create_dir_all(&cache_dir);
        build_cached_thumbnail(&image_path, size, &cache_dir)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[command]
pub async fn generate_thumbnails_batch(image_paths: Vec<String>, max_size: Option<u32>) -> Result<Vec<String>, String> {
    let size = clamp_thumbnail_size(max_size);
    tokio::task::spawn_blocking(move || {
        let cache_dir = std::env::temp_dir().join("dataset-manager-thumbs");
        let _ = std::fs::create_dir_all(&cache_dir);
        image_paths
            .par_iter()
            .map(|path_str| build_cached_thumbnail(path_str, size, &cache_dir).unwrap_or_default())
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

#[command]
pub async fn cancel_scan() -> Result<String, String> {
    crate::workspace::scanner::set_scan_cancelled(true);
    Ok("Scan cancellation requested".to_string())
}

struct ImageHealthInspection {
    image_id: u64,
    label: String,
    missing: bool,
    empty: bool,
    out_of_bounds_bboxes: usize,
    degenerate_bboxes: usize,
    file_hash: Option<u64>,
}

fn compute_file_fingerprint(path: &Path, width: u32, height: u32) -> Option<u64> {
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut buf = [0u8; 4096];
    let mut total_read = 0usize;
    while total_read < buf.len() {
        match file.read(&mut buf[total_read..]) {
            Ok(0) => break,
            Ok(n) => total_read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    let mut hasher = DefaultHasher::new();
    file_len.hash(&mut hasher);
    width.hash(&mut hasher);
    height.hash(&mut hasher);
    buf[..total_read].hash(&mut hasher);
    Some(hasher.finish())
}

fn push_sample_issue(sample_issues: &mut Vec<String>, issue: String) {
    if sample_issues.len() < 8 {
        sample_issues.push(issue);
    }
}

fn compute_dataset_health(dataset: &UnifiedDataset) -> DatasetHealthReport {
    let total_images = dataset.images.len();
    let total_annotations: usize = dataset.images.iter().map(|img| img.annotations.len()).sum();

    let inspections: Vec<ImageHealthInspection> = dataset
        .images
        .par_iter()
        .map(|img| {
            let clean = img.source_path.strip_prefix("file://").unwrap_or(&img.source_path);
            let path = Path::new(clean);
            let missing = !path.exists();
            let empty = img.annotations.is_empty();

            let mut out_of_bounds_bboxes = 0usize;
            let mut degenerate_bboxes = 0usize;
            for ann in &img.annotations {
                let bbox = &ann.bbox;
                if bbox.width <= 1.0 || bbox.height <= 1.0 {
                    degenerate_bboxes += 1;
                }
                if bbox.x < -0.5
                    || bbox.y < -0.5
                    || bbox.x + bbox.width > img.width as f32 + 0.5
                    || bbox.y + bbox.height > img.height as f32 + 0.5
                {
                    out_of_bounds_bboxes += 1;
                }
            }

            let file_hash = if missing {
                None
            } else {
                compute_file_fingerprint(path, img.width, img.height)
            };

            let label = if img.file_name.is_empty() {
                path.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(clean)
                    .to_string()
            } else {
                img.file_name.clone()
            };

            ImageHealthInspection {
                image_id: img.id,
                label,
                missing,
                empty,
                out_of_bounds_bboxes,
                degenerate_bboxes,
                file_hash,
            }
        })
        .collect();

    let mut missing_files = 0usize;
    let mut empty_images = 0usize;
    let mut out_of_bounds_bboxes = 0usize;
    let mut degenerate_bboxes = 0usize;
    let mut duplicate_files = 0usize;
    let mut hash_counts: HashMap<u64, usize> = HashMap::new();
    let mut sample_issues = Vec::new();
    let mut missing_items = Vec::new();
    let mut empty_items = Vec::new();
    let mut out_of_bounds_items = Vec::new();
    let mut degenerate_items = Vec::new();
    let mut duplicate_items = Vec::new();

    for item in inspections {
        if item.missing {
            missing_files += 1;
            missing_items.push(HealthIssueImage {
                image_id: item.image_id,
                file_name: item.label.clone(),
                count: 1,
            });
            push_sample_issue(&mut sample_issues, format!("Missing: {}", item.label));
        }
        if item.empty {
            empty_images += 1;
            empty_items.push(HealthIssueImage {
                image_id: item.image_id,
                file_name: item.label.clone(),
                count: 1,
            });
            if !item.missing {
                push_sample_issue(&mut sample_issues, format!("Empty annotations: {}", item.label));
            }
        }
        if item.degenerate_bboxes > 0 {
            degenerate_bboxes += item.degenerate_bboxes;
            degenerate_items.push(HealthIssueImage {
                image_id: item.image_id,
                file_name: item.label.clone(),
                count: item.degenerate_bboxes,
            });
            push_sample_issue(&mut sample_issues, format!("Degenerate bbox: {}", item.label));
        }
        if item.out_of_bounds_bboxes > 0 {
            out_of_bounds_bboxes += item.out_of_bounds_bboxes;
            out_of_bounds_items.push(HealthIssueImage {
                image_id: item.image_id,
                file_name: item.label.clone(),
                count: item.out_of_bounds_bboxes,
            });
            push_sample_issue(&mut sample_issues, format!("Out-of-bounds bbox: {}", item.label));
        }
        if let Some(h) = item.file_hash {
            let count = hash_counts.entry(h).or_insert(0);
            *count += 1;
            if *count > 1 {
                duplicate_files += 1;
                duplicate_items.push(HealthIssueImage {
                    image_id: item.image_id,
                    file_name: item.label.clone(),
                    count: 1,
                });
                push_sample_issue(&mut sample_issues, format!("Duplicate file: {}", item.label));
            }
        }
    }

    let mut class_counts: HashMap<u64, usize> = HashMap::new();
    for img in &dataset.images {
        for ann in &img.annotations {
            *class_counts.entry(ann.category_id).or_insert(0) += 1;
        }
    }
    let nonzero_counts: Vec<usize> = class_counts.values().copied().filter(|&c| c > 0).collect();
    let imbalance_ratio = if nonzero_counts.len() <= 1 {
        1.0
    } else {
        let max_count = *nonzero_counts.iter().max().unwrap_or(&1);
        let min_count = *nonzero_counts.iter().min().unwrap_or(&1);
        max_count as f32 / min_count as f32
    };

    let mut score: i32 = 100;
    if total_images > 0 {
        let img_denom = total_images as f32;
        let ann_denom = total_annotations.max(1) as f32;
        score -= ((missing_files as f32 / img_denom) * 40.0).ceil() as i32;
        score -= ((empty_images as f32 / img_denom) * 15.0).ceil() as i32;
        score -= ((duplicate_files as f32 / img_denom) * 15.0).ceil() as i32;
        score -= ((out_of_bounds_bboxes as f32 / ann_denom) * 25.0).ceil() as i32;
        score -= ((degenerate_bboxes as f32 / ann_denom) * 25.0).ceil() as i32;
        if imbalance_ratio > 2.0 {
            score -= (imbalance_ratio - 2.0).min(10.0).ceil() as i32;
        }
    }
    let health_score = score.clamp(0, 100) as u8;

    DatasetHealthReport {
        total_images,
        total_annotations,
        missing_files,
        empty_images,
        out_of_bounds_bboxes,
        degenerate_bboxes,
        duplicate_files,
        imbalance_ratio,
        health_score,
        sample_issues,
        missing_items,
        empty_items,
        out_of_bounds_items,
        degenerate_items,
        duplicate_items,
    }
}

/// Removes an image and its sidecar label from disk.
///
/// `source_path` is derived from untrusted annotation files (COCO `file_name`, Label Studio
/// URLs, ...), so only files that really are images are deleted, and sidecar labels are
/// only removed for formats that use them and only inside the dataset root. This keeps a
/// crafted dataset from turning "delete image" into "delete any file the user owns".
fn delete_image_files(root: &Path, item: &crate::formats::unified::UnifiedImage) -> Result<(), String> {
    use crate::workspace::safe_path::{has_image_extension, is_within};

    let clean = item
        .source_path
        .strip_prefix("file://")
        .unwrap_or(&item.source_path);
    let img_path = Path::new(clean);
    if !has_image_extension(img_path) {
        return Ok(());
    }
    if let Ok(meta) = std::fs::symlink_metadata(img_path) {
        if !meta.is_dir() {
            // For a symlink this removes the link itself, never its target.
            std::fs::remove_file(img_path).map_err(|e| e.to_string())?;
        }
    }

    let (Some(stem), Some(parent)) = (
        img_path.file_stem().and_then(|s| s.to_str()),
        img_path.parent(),
    ) else {
        return Ok(());
    };
    let grand = parent.parent();
    let candidates: Vec<PathBuf> = match item.source_format {
        DetectedFormat::YOLO { .. } => [
            Some(parent.join(format!("{}.txt", stem))),
            grand.map(|p| p.join("labels").join(format!("{}.txt", stem))),
            mirrored_yolo_label_path(img_path),
        ]
        .into_iter()
        .flatten()
        .collect(),
        DetectedFormat::VOC { .. } => grand
            .map(|p| p.join("Annotations").join(format!("{}.xml", stem)))
            .into_iter()
            .collect(),
        _ => Vec::new(),
    };
    for lbl_path in candidates {
        let is_plain_file = std::fs::symlink_metadata(&lbl_path)
            .map(|m| m.is_file())
            .unwrap_or(false);
        if is_plain_file && is_within(root, &lbl_path) {
            let _ = std::fs::remove_file(&lbl_path);
        }
    }
    Ok(())
}

fn delete_dataset_images_inner(dataset: &mut UnifiedDataset, image_ids: &[u64], delete_files: bool) -> Result<(), String> {
    if image_ids.is_empty() {
        return Err("No images specified".to_string());
    }
    let id_set: std::collections::HashSet<u64> = image_ids.iter().copied().collect();
    let mut removed = Vec::new();
    let mut kept = Vec::with_capacity(dataset.images.len());
    for img in dataset.images.drain(..) {
        if id_set.contains(&img.id) {
            removed.push(img);
        } else {
            kept.push(img);
        }
    }
    if removed.is_empty() {
        dataset.images = kept;
        return Err("Image not found in dataset".to_string());
    }
    dataset.images = kept;

    if delete_files {
        let root = PathBuf::from(dataset.info.path.trim());
        for item in &removed {
            delete_image_files(&root, item)?;
        }
    }

    dataset.info.total_images = dataset.images.len();
    dataset.info.total_annotations = dataset.images.iter().map(|i| i.annotations.len()).sum();

    let cat_names: HashMap<u64, &str> = dataset
        .categories
        .iter()
        .map(|c| (c.id, c.name.as_str()))
        .collect();
    let mut class_distribution: HashMap<String, usize> = HashMap::new();
    for img in &dataset.images {
        for ann in &img.annotations {
            if let Some(&name) = cat_names.get(&ann.category_id) {
                *class_distribution.entry(name.to_string()).or_insert(0) += 1;
            }
        }
    }
    dataset.info.class_distribution = class_distribution;

    Ok(())
}

#[command]
pub async fn delete_dataset_image(image_id: u64, delete_files: bool) -> Result<UnifiedDataset, String> {
    delete_dataset_images(vec![image_id], delete_files).await
}

#[command]
pub async fn delete_dataset_images(image_ids: Vec<u64>, delete_files: bool) -> Result<UnifiedDataset, String> {
    tokio::task::spawn_blocking(move || {
        let mut guard = LAST_DATASET.lock();
        let ds = guard
            .as_mut()
            .ok_or_else(|| "No active dataset loaded in memory".to_string())?;
        delete_dataset_images_inner(ds, &image_ids, delete_files)?;
        Ok(ds.clone())
    })
    .await
    .map_err(|e| e.to_string())?
}

pub(crate) fn recalculate_dataset_stats(dataset: &mut UnifiedDataset) {
    dataset.info.total_images = dataset.images.len();
    dataset.info.total_annotations = dataset.images.iter().map(|i| i.annotations.len()).sum();

    let cat_names: HashMap<u64, &str> = dataset
        .categories
        .iter()
        .map(|c| (c.id, c.name.as_str()))
        .collect();
    let mut class_distribution: HashMap<String, usize> = HashMap::new();
    for img in &dataset.images {
        for ann in &img.annotations {
            if let Some(&name) = cat_names.get(&ann.category_id) {
                *class_distribution.entry(name.to_string()).or_insert(0) += 1;
            }
        }
    }
    dataset.info.class_distribution = class_distribution;
    dataset.info.task_type = crate::formats::unified::infer_task_type(&dataset.images);
    dataset.info.kpt_shape = dataset
        .info
        .kpt_shape
        .or_else(|| crate::formats::unified::infer_kpt_shape(&dataset.images));
}

/// YOLO label file that mirrors an image under the nearest `images` ancestor:
/// `root/images/train/a.jpg` -> `root/labels/train/a.txt` and
/// `root/train/images/a.jpg` -> `root/train/labels/a.txt`.
fn mirrored_yolo_label_path(img_path: &Path) -> Option<PathBuf> {
    let stem = img_path.file_stem()?.to_str()?;
    let parent = img_path.parent()?;
    for ancestor in parent.ancestors().take(4) {
        let is_images = ancestor
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("images"))
            .unwrap_or(false);
        if is_images {
            let rel = parent.strip_prefix(ancestor).ok()?;
            return Some(ancestor.parent()?.join("labels").join(rel).join(format!("{}.txt", stem)));
        }
    }
    None
}

fn resolve_yolo_label_path(source_path: &str) -> Result<PathBuf, String> {
    let clean = source_path.strip_prefix("file://").unwrap_or(source_path);
    let img_path = Path::new(clean);
    let stem = img_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Invalid image path (missing file stem): {}", source_path))?;
    let parent = img_path
        .parent()
        .ok_or_else(|| format!("Invalid image path (missing parent directory): {}", source_path))?;

    // Ultralytics split layout `images/train/a.jpg` keeps its label in
    // `labels/train/a.txt`. Saving next to the image instead (the old
    // behaviour for that layout) left the real label untouched, so edits
    // vanished when the dataset was reopened.
    let mirrored = mirrored_yolo_label_path(img_path);
    if let Some(m) = mirrored.as_ref().filter(|m| m.is_file()) {
        return Ok(m.clone());
    }

    let same_dir_txt = parent.join(format!("{}.txt", stem));
    if same_dir_txt.exists() {
        return Ok(same_dir_txt);
    }

    if let Some(m) = mirrored {
        if let Some(dir) = m.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        return Ok(m);
    }

    if let Some(sibling_labels) = parent.parent().map(|p| p.join("labels")).filter(|p| p.exists()) {
        return Ok(sibling_labels.join(format!("{}.txt", stem)));
    }

    Ok(same_dir_txt)
}

pub(crate) fn sync_yolo_image_to_disk(
    img: &crate::formats::unified::UnifiedImage,
    categories: &[crate::formats::unified::Category],
) -> Result<(), String> {
    if matches!(img.source_format, DetectedFormat::YOLO { .. }) {
        let label_path = resolve_yolo_label_path(&img.source_path)?;
        let lines: Vec<String> = img
            .annotations
            .iter()
            .map(|ann| {
                let class_idx = categories
                    .iter()
                    .position(|c| c.id == ann.category_id)
                    .unwrap_or(ann.category_id as usize);
                crate::formats::unified::format_yolo_annotation_line(
                    ann,
                    class_idx,
                    img.width,
                    img.height,
                )
            })
            .collect();
        let content = if lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", lines.join("\n"))
        };
        std::fs::write(&label_path, content).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn update_image_annotations_inner(
    dataset: &mut UnifiedDataset,
    image_id: u64,
    mut annotations: Vec<crate::formats::unified::UnifiedAnnotation>,
    save_to_disk: bool,
) -> Result<(), String> {
    let idx = dataset
        .images
        .iter()
        .position(|img| img.id == image_id)
        .ok_or_else(|| "Image not found in dataset".to_string())?;

    for ann in &mut annotations {
        ann.image_id = image_id;
        ann.bbox.width = ann.bbox.width.max(0.0);
        ann.bbox.height = ann.bbox.height.max(0.0);
        ann.area = if let Some(polys) = ann.segmentation.as_ref().filter(|p| !p.is_empty()) {
            polys
                .iter()
                .map(|p| crate::formats::unified::polygon_area(p))
                .sum()
        } else {
            (ann.bbox.width * ann.bbox.height).max(0.0)
        };
    }

    dataset.images[idx].annotations = annotations;
    recalculate_dataset_stats(dataset);

    if save_to_disk {
        sync_yolo_image_to_disk(&dataset.images[idx], &dataset.categories)?;
    }

    Ok(())
}

fn approve_image_drafts_inner(
    dataset: &mut UnifiedDataset,
    image_id: u64,
    save_to_disk: bool,
) -> Result<(), String> {
    let idx = dataset
        .images
        .iter()
        .position(|img| img.id == image_id)
        .ok_or_else(|| "Image not found in dataset".to_string())?;

    for ann in &mut dataset.images[idx].annotations {
        ann.is_draft = false;
    }

    if save_to_disk {
        sync_yolo_image_to_disk(&dataset.images[idx], &dataset.categories)?;
    }

    Ok(())
}

#[command]
pub async fn update_image_annotations(
    image_id: u64,
    annotations: Vec<crate::formats::unified::UnifiedAnnotation>,
    save_to_disk: bool,
) -> Result<UnifiedDataset, String> {
    tokio::task::spawn_blocking(move || {
        let mut guard = LAST_DATASET.lock();
        let ds = guard
            .as_mut()
            .ok_or_else(|| "No active dataset loaded in memory".to_string())?;
        update_image_annotations_inner(ds, image_id, annotations, save_to_disk)?;
        Ok(ds.clone())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[command]
pub async fn approve_image_drafts(
    image_id: u64,
    save_to_disk: bool,
) -> Result<UnifiedDataset, String> {
    tokio::task::spawn_blocking(move || {
        let mut guard = LAST_DATASET.lock();
        let ds = guard
            .as_mut()
            .ok_or_else(|| "No active dataset loaded in memory".to_string())?;
        approve_image_drafts_inner(ds, image_id, save_to_disk)?;
        Ok(ds.clone())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[command]
pub async fn check_dataset_health(dataset: Option<UnifiedDataset>) -> Result<DatasetHealthReport, String> {
    let dataset = resolve_dataset(dataset)?;
    tokio::task::spawn_blocking(move || compute_dataset_health(&dataset))
        .await
        .map_err(|e| e.to_string())
}

enum ImageQualityEval {
    Hit(CachedImageQuality),
    Miss(CachedImageQuality),
    Failed,
}

fn compute_bbox_signature(annotations: &[crate::formats::unified::UnifiedAnnotation]) -> u64 {
    let mut hasher = DefaultHasher::new();
    let mut count = 0usize;
    let norm_bits = |v: f32| -> u32 {
        if v == 0.0 {
            0.0_f32.to_bits()
        } else {
            v.to_bits()
        }
    };
    for ann in annotations {
        let b = ann.bbox;
        if crate::quality::is_valid_sharpness_bbox(&b) {
            count += 1;
            norm_bits(b.x).hash(&mut hasher);
            norm_bits(b.y).hash(&mut hasher);
            norm_bits(b.width).hash(&mut hasher);
            norm_bits(b.height).hash(&mut hasher);
        }
    }
    count.hash(&mut hasher);
    hasher.finish()
}

fn evaluate_image_quality_cached(img: &crate::formats::unified::UnifiedImage) -> ImageQualityEval {
    let cleaned_path = crate::quality::clean_source_path(&img.source_path);
    let meta = match std::fs::metadata(&cleaned_path) {
        Ok(m) => m,
        Err(_) => return ImageQualityEval::Failed,
    };
    let file_size = meta.len();
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let bbox_signature = compute_bbox_signature(&img.annotations);
    let key = QualityCacheKey {
        cleaned_path: cleaned_path.to_string_lossy().into_owned(),
        file_size,
        mtime_secs,
        bbox_signature,
    };

    if let Some(cached) = QUALITY_CACHE.lock().get(&key).cloned() {
        return ImageQualityEval::Hit(cached);
    }

    let bboxes: Vec<crate::formats::unified::BBox> = img
        .annotations
        .iter()
        .map(|a| a.bbox)
        .filter(crate::quality::is_valid_sharpness_bbox)
        .collect();
    let Ok((signature, sharpness)) =
        crate::quality::analyze_image_quality(&cleaned_path, &bboxes)
    else {
        return ImageQualityEval::Failed;
    };

    let entry = CachedImageQuality {
        signature,
        sharpness,
    };
    let mut cache = QUALITY_CACHE.lock();
    if cache.len() >= MAX_QUALITY_CACHE_ENTRIES {
        cache.clear();
    }
    cache.insert(key, entry.clone());
    ImageQualityEval::Miss(entry)
}

fn analyze_dataset_quality_with_stats(
    dataset: &UnifiedDataset,
    cfg: &QualityAnalysisConfig,
) -> (QualityAnalysisReport, usize, usize) {
    let start = std::time::Instant::now();

    let evals: Vec<ImageQualityEval> = match QUALITY_POOL.as_ref() {
        Some(pool) => pool.install(|| {
            dataset
                .images
                .par_iter()
                .map(evaluate_image_quality_cached)
                .collect()
        }),
        None => dataset
            .images
            .iter()
            .map(evaluate_image_quality_cached)
            .collect(),
    };

    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;
    let mut analyzed_images = 0usize;
    let mut sharpnesses: Vec<Option<f64>> = Vec::with_capacity(evals.len());
    let mut sigs: Vec<crate::quality::VisualSignature> = Vec::with_capacity(evals.len());

    for ev in evals {
        match ev {
            ImageQualityEval::Hit(v) => {
                cache_hits += 1;
                analyzed_images += 1;
                sharpnesses.push(Some(v.sharpness));
                sigs.push(v.signature);
            }
            ImageQualityEval::Miss(v) => {
                cache_misses += 1;
                analyzed_images += 1;
                sharpnesses.push(Some(v.sharpness));
                sigs.push(v.signature);
            }
            ImageQualityEval::Failed => {
                sharpnesses.push(None);
                sigs.push(crate::quality::VisualSignature::default());
            }
        }
    }

    let clusters =
        crate::quality::cluster_near_duplicates_verified(&sigs, cfg.hamming_threshold, 50);

    let mut near_duplicate_clusters = Vec::new();
    for (cluster_idx, (members, avg_similarity_pct)) in clusters.into_iter().enumerate() {
        if members.len() < 2 {
            continue;
        }
        let keep_idx = *members
            .iter()
            .max_by(|&&a, &&b| {
                let ann_cmp = dataset.images[a]
                    .annotations
                    .len()
                    .cmp(&dataset.images[b].annotations.len());
                if ann_cmp != std::cmp::Ordering::Equal {
                    return ann_cmp;
                }
                let sa = sharpnesses[a].unwrap_or(0.0);
                let sb = sharpnesses[b].unwrap_or(0.0);
                sa.total_cmp(&sb).then_with(|| b.cmp(&a))
            })
            .expect("cluster has at least 2 members");

        let mut duplicate_image_ids = Vec::with_capacity(members.len() - 1);
        let mut duplicate_file_names = Vec::with_capacity(members.len() - 1);

        for &idx in &members {
            if idx == keep_idx {
                continue;
            }
            duplicate_image_ids.push(dataset.images[idx].id);
            duplicate_file_names.push(dataset.images[idx].file_name.clone());
        }

        near_duplicate_clusters.push(NearDuplicateCluster {
            cluster_id: cluster_idx + 1,
            keep_image_id: dataset.images[keep_idx].id,
            keep_file_name: dataset.images[keep_idx].file_name.clone(),
            duplicate_image_ids,
            duplicate_file_names,
            avg_similarity_pct,
        });
    }

    let near_duplicate_count = near_duplicate_clusters
        .iter()
        .map(|c| c.duplicate_image_ids.len())
        .sum();

    let mut blurry_items: Vec<BlurryImageItem> = dataset
        .images
        .iter()
        .zip(sharpnesses.iter())
        .filter_map(|(img, sharpness)| match sharpness {
            Some(s) if *s < cfg.blur_threshold => Some(BlurryImageItem {
                image_id: img.id,
                file_name: img.file_name.clone(),
                sharpness_score: *s,
            }),
            _ => None,
        })
        .collect();
    blurry_items.sort_by(|a, b| {
        a.sharpness_score
            .total_cmp(&b.sharpness_score)
            .then_with(|| a.image_id.cmp(&b.image_id))
    });

    let report = QualityAnalysisReport {
        analyzed_images,
        near_duplicate_clusters,
        near_duplicate_count,
        blurry_items,
        elapsed_ms: start.elapsed().as_millis() as u64,
    };
    (report, cache_hits, cache_misses)
}

pub(crate) fn analyze_dataset_quality_inner(
    dataset: &UnifiedDataset,
    cfg: &QualityAnalysisConfig,
) -> QualityAnalysisReport {
    analyze_dataset_quality_with_stats(dataset, cfg).0
}

#[command]
pub async fn analyze_dataset_quality(
    config: Option<QualityAnalysisConfig>,
) -> Result<QualityAnalysisReport, String> {
    let cfg = config.unwrap_or_default();
    let dataset = LAST_DATASET
        .lock()
        .clone()
        .ok_or_else(|| "No active dataset loaded in memory".to_string())?;
    tokio::task::spawn_blocking(move || analyze_dataset_quality_inner(&dataset, &cfg))
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::{BBox, Category, DatasetInfo, UnifiedAnnotation, UnifiedImage};

    fn make_ann(id: u64, image_id: u64, category_id: u64, bbox: BBox) -> UnifiedAnnotation {
        UnifiedAnnotation {
            id,
            image_id,
            category_id,
            bbox,
            segmentation: None,
            obb: None,
            keypoints: None,
            area: bbox.width * bbox.height,
            iscrowd: false,
            is_draft: false,
            confidence: None,
        }
    }

    #[test]
    fn compute_dataset_health_detects_issues_and_missing_files() {
        let temp_dir = std::env::temp_dir().join(format!("dm_health_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let file_a = temp_dir.join("a.jpg");
        let file_dup = temp_dir.join("dup.jpg");
        let file_missing = temp_dir.join("missing.jpg");
        std::fs::write(&file_a, b"identical-image-payload").unwrap();
        std::fs::write(&file_dup, b"identical-image-payload").unwrap();

        let dataset = UnifiedDataset {
            info: DatasetInfo {
                name: "test".to_string(),
                path: temp_dir.to_string_lossy().to_string(),
                total_images: 3,
                total_annotations: 5,
                class_distribution: HashMap::new(),                task_type: Default::default(),
                kpt_shape: None,
            },
            images: vec![
                UnifiedImage {
                    id: 0,
                    file_name: "a.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![
                        make_ann(0, 0, 0, BBox::new(10.0, 10.0, 20.0, 20.0)),
                        make_ann(1, 0, 0, BBox::new(10.0, 10.0, 1.0, 15.0)),
                        make_ann(2, 0, 1, BBox::new(90.0, 10.0, 20.0, 20.0)),
                        make_ann(3, 0, 1, BBox::new(-2.0, 5.0, 10.0, 10.0)),
                    ],
                    source_format: DetectedFormat::Unknown,
                    source_path: file_a.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 1,
                    file_name: "missing.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: file_missing.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 2,
                    file_name: "dup.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![
                        make_ann(4, 2, 0, BBox::new(5.0, 5.0, 15.0, 15.0)),
                    ],
                    source_format: DetectedFormat::Unknown,
                    source_path: file_dup.to_string_lossy().to_string(),
                },
            ],
            categories: vec![
                Category {
                    id: 0,
                    name: "cat".to_string(),
                    supercategory: None,
                    color: "#ff0000".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
                Category {
                    id: 1,
                    name: "dog".to_string(),
                    supercategory: None,
                    color: "#00ff00".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
            ],
        };

        let report = compute_dataset_health(&dataset);
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert_eq!(report.total_images, 3);
        assert_eq!(report.total_annotations, 5);
        assert_eq!(report.missing_files, 1);
        assert_eq!(report.empty_images, 1);
        assert_eq!(report.degenerate_bboxes, 1);
        assert_eq!(report.out_of_bounds_bboxes, 2);
        assert_eq!(report.duplicate_files, 1);
        assert!((report.imbalance_ratio - 1.5).abs() < 1e-4);
        assert!(report.health_score < 100);
        assert!(!report.sample_issues.is_empty());
        assert!(report.sample_issues.len() <= 8);
        assert!(report.sample_issues.iter().any(|s| s.contains("Missing: missing.jpg")));
        assert!(report.sample_issues.iter().any(|s| s.contains("Degenerate bbox: a.jpg")));
        assert!(report.sample_issues.iter().any(|s| s.contains("Out-of-bounds bbox: a.jpg")));
        assert_eq!(report.missing_items.len(), 1);
        assert_eq!(report.missing_items[0].image_id, 1);
        assert_eq!(report.missing_items[0].file_name, "missing.jpg");
        assert_eq!(report.missing_items[0].count, 1);
        assert_eq!(report.empty_items.len(), 1);
        assert_eq!(report.empty_items[0].image_id, 1);
        assert_eq!(report.empty_items[0].file_name, "missing.jpg");
        assert_eq!(report.empty_items[0].count, 1);
        assert_eq!(report.degenerate_items.len(), 1);
        assert_eq!(report.degenerate_items[0].image_id, 0);
        assert_eq!(report.degenerate_items[0].file_name, "a.jpg");
        assert_eq!(report.degenerate_items[0].count, 1);
        assert_eq!(report.out_of_bounds_items.len(), 1);
        assert_eq!(report.out_of_bounds_items[0].image_id, 0);
        assert_eq!(report.out_of_bounds_items[0].file_name, "a.jpg");
        assert_eq!(report.out_of_bounds_items[0].count, 2);
        assert_eq!(report.duplicate_items.len(), 1);
        assert_eq!(report.duplicate_items[0].image_id, 2);
        assert_eq!(report.duplicate_items[0].file_name, "dup.jpg");
        assert_eq!(report.duplicate_items[0].count, 1);
    }

    #[test]
    fn compute_dataset_health_clean_dataset_scores_100() {
        let temp_dir = std::env::temp_dir().join(format!("dm_health_clean_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let file_a = temp_dir.join("a.jpg");
        let file_b = temp_dir.join("b.jpg");
        std::fs::write(&file_a, b"unique-payload-a").unwrap();
        std::fs::write(&file_b, b"unique-payload-b").unwrap();

        let dataset = UnifiedDataset {
            info: DatasetInfo::default(),
            images: vec![
                UnifiedImage {
                    id: 0,
                    file_name: "a.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![make_ann(0, 0, 0, BBox::new(0.0, 0.0, 50.0, 50.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: file_a.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 1,
                    file_name: "b.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![make_ann(1, 1, 1, BBox::new(10.0, 10.0, 40.0, 40.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: file_b.to_string_lossy().to_string(),
                },
            ],
            categories: vec![
                Category {
                    id: 0,
                    name: "cat".to_string(),
                    supercategory: None,
                    color: "#ff0000".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
                Category {
                    id: 1,
                    name: "dog".to_string(),
                    supercategory: None,
                    color: "#00ff00".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
            ],
        };

        let report = compute_dataset_health(&dataset);
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert_eq!(report.missing_files, 0);
        assert_eq!(report.empty_images, 0);
        assert_eq!(report.out_of_bounds_bboxes, 0);
        assert_eq!(report.degenerate_bboxes, 0);
        assert_eq!(report.duplicate_files, 0);
        assert!((report.imbalance_ratio - 1.0).abs() < 1e-4);
        assert_eq!(report.health_score, 100);
        assert!(report.sample_issues.is_empty());
        assert!(report.missing_items.is_empty());
        assert!(report.empty_items.is_empty());
        assert!(report.out_of_bounds_items.is_empty());
        assert!(report.degenerate_items.is_empty());
        assert!(report.duplicate_items.is_empty());
    }

    #[test]
    fn delete_dataset_image_removes_files_and_updates_stats() {
        let temp_dir = std::env::temp_dir().join(format!("dm_delete_img_{}", uuid::Uuid::new_v4()));
        let images_dir = temp_dir.join("images");
        let labels_dir = temp_dir.join("labels");
        std::fs::create_dir_all(&images_dir).unwrap();
        std::fs::create_dir_all(&labels_dir).unwrap();

        let img_a = images_dir.join("a.jpg");
        let lbl_a = labels_dir.join("a.txt");
        let img_b = images_dir.join("b.jpg");
        let lbl_b = labels_dir.join("b.txt");
        std::fs::write(&img_a, b"img-a").unwrap();
        std::fs::write(&lbl_a, b"0 0.5 0.5 0.2 0.2").unwrap();
        std::fs::write(&img_b, b"img-b").unwrap();
        std::fs::write(&lbl_b, b"1 0.5 0.5 0.2 0.2").unwrap();

        let mut initial_dist = HashMap::new();
        initial_dist.insert("cat".to_string(), 2);
        initial_dist.insert("dog".to_string(), 1);

        let mut dataset = UnifiedDataset {
            info: DatasetInfo {
                name: "test".to_string(),
                path: temp_dir.to_string_lossy().to_string(),
                total_images: 2,
                total_annotations: 3,
                class_distribution: initial_dist,
            task_type: Default::default(),
            kpt_shape: None,
            },
            images: vec![
                UnifiedImage {
                    id: 10,
                    file_name: "a.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![
                        make_ann(0, 10, 0, BBox::new(10.0, 10.0, 20.0, 20.0)),
                        make_ann(1, 10, 0, BBox::new(30.0, 30.0, 20.0, 20.0)),
                    ],
                    source_format: DetectedFormat::YOLO { classes_file: None },
                    source_path: format!("file://{}", img_a.to_string_lossy()),
                },
                UnifiedImage {
                    id: 20,
                    file_name: "b.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![make_ann(2, 20, 1, BBox::new(15.0, 15.0, 25.0, 25.0))],
                    source_format: DetectedFormat::YOLO { classes_file: None },
                    source_path: img_b.to_string_lossy().to_string(),
                },
            ],
            categories: vec![
                Category {
                    id: 0,
                    name: "cat".to_string(),
                    supercategory: None,
                    color: "#ff0000".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
                Category {
                    id: 1,
                    name: "dog".to_string(),
                    supercategory: None,
                    color: "#00ff00".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
            ],
        };

        delete_dataset_images_inner(&mut dataset, &[10], true).unwrap();

        let img_a_exists = img_a.exists();
        let lbl_a_exists = lbl_a.exists();
        let img_b_exists = img_b.exists();
        let lbl_b_exists = lbl_b.exists();
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert!(!img_a_exists);
        assert!(!lbl_a_exists);
        assert!(img_b_exists);
        assert!(lbl_b_exists);
        assert_eq!(dataset.images.len(), 1);
        assert_eq!(dataset.images[0].id, 20);
        assert_eq!(dataset.info.total_images, 1);
        assert_eq!(dataset.info.total_annotations, 1);
        assert_eq!(dataset.info.class_distribution.get("cat"), None);
        assert_eq!(dataset.info.class_distribution.get("dog"), Some(&1));
    }

    #[test]
    fn delete_files_never_touches_non_images_or_files_outside_dataset() {
        let base = std::env::temp_dir().join(format!("dm_delete_guard_{}", uuid::Uuid::new_v4()));
        let root = base.join("dataset");
        let images_dir = root.join("images");
        std::fs::create_dir_all(&images_dir).unwrap();
        // Victim files a malicious annotation file points at.
        let secret = base.join("secret.txt");
        std::fs::write(&secret, b"secret").unwrap();
        let outside_dir = base.join("other");
        std::fs::create_dir_all(outside_dir.join("labels")).unwrap();
        std::fs::create_dir_all(outside_dir.join("imgs")).unwrap();
        let outside_img = outside_dir.join("imgs").join("notes.jpg");
        let outside_lbl = outside_dir.join("labels").join("notes.txt");
        std::fs::write(&outside_img, b"img").unwrap();
        std::fs::write(&outside_lbl, b"user notes").unwrap();
        // COCO image whose stem collides with an unrelated user text file.
        let coco_img = images_dir.join("readme.jpg");
        let unrelated = images_dir.join("readme.txt");
        std::fs::write(&coco_img, b"img").unwrap();
        std::fs::write(&unrelated, b"keep me").unwrap();

        let mk = |id: u64, path: &Path, fmt: DetectedFormat| UnifiedImage {
            id,
            file_name: "x.jpg".to_string(),
            width: 10,
            height: 10,
            annotations: vec![],
            source_format: fmt,
            source_path: path.to_string_lossy().to_string(),
        };
        let coco = || DetectedFormat::COCO { annotation_file: String::new() };
        let mut dataset = UnifiedDataset {
            info: DatasetInfo {
                path: root.to_string_lossy().to_string(),
                ..DatasetInfo::default()
            },
            images: vec![
                mk(1, &secret, coco()),
                mk(2, &outside_img, DetectedFormat::YOLO { classes_file: None }),
                mk(3, &coco_img, coco()),
            ],
            categories: vec![],
        };

        delete_dataset_images_inner(&mut dataset, &[1, 2, 3], true).unwrap();

        let secret_exists = secret.exists();
        let outside_lbl_exists = outside_lbl.exists();
        let outside_img_exists = outside_img.exists();
        let unrelated_exists = unrelated.exists();
        let coco_img_exists = coco_img.exists();
        let _ = std::fs::remove_dir_all(&base);

        assert!(secret_exists, "non-image file must never be deleted");
        assert!(outside_lbl_exists, "labels outside the dataset root must not be deleted");
        assert!(!outside_img_exists, "the image itself is still removed");
        assert!(unrelated_exists, "COCO datasets have no per-image .txt sidecars");
        assert!(!coco_img_exists);
        assert!(dataset.images.is_empty());
    }

    #[test]
    fn security_config_stays_locked_down() {
        let conf: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let sec = &conf["app"]["security"];
        let csp = sec["csp"].as_str().unwrap();
        let script_src = csp
            .split(';')
            .map(str::trim)
            .find(|d| d.starts_with("script-src"))
            .expect("CSP must define script-src");
        assert!(!script_src.contains("unsafe-inline") && !script_src.contains("unsafe-eval"));
        assert!(csp.contains("object-src 'none'"));

        // The asset protocol must not expose the whole disk to the webview: only images.
        let allow = sec["assetProtocol"]["scope"]["allow"].as_array().expect("scope.allow list");
        assert!(!allow.is_empty());
        for pattern in allow {
            let pattern = pattern.as_str().unwrap();
            assert!(pattern.starts_with("**/*.") && pattern.len() > "**/*.".len(), "{pattern}");
        }

        // An updater without a signing key must not be reachable from the webview.
        let caps: serde_json::Value =
            serde_json::from_str(include_str!("../capabilities/default.json")).unwrap();
        let perms: Vec<&str> = caps["permissions"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p.as_str())
            .collect();
        let pubkey = conf["plugins"]["updater"]["pubkey"].as_str().unwrap_or("");
        if pubkey.trim().is_empty() {
            assert!(!perms.iter().any(|p| p.starts_with("updater:")));
        }
    }

    #[test]
    fn thumbnail_size_is_clamped() {
        assert_eq!(clamp_thumbnail_size(None), 256);
        assert_eq!(clamp_thumbnail_size(Some(0)), 1);
        assert_eq!(clamp_thumbnail_size(Some(u32::MAX)), MAX_THUMBNAIL_SIZE);
    }

    #[test]
    fn delete_dataset_images_removes_multiple_and_updates_stats() {
        let mut dataset = UnifiedDataset {
            info: DatasetInfo::default(),
            images: vec![
                UnifiedImage {
                    id: 1,
                    file_name: "a.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![make_ann(0, 1, 0, BBox::new(5.0, 5.0, 10.0, 10.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: "nonexistent_a.jpg".to_string(),
                },
                UnifiedImage {
                    id: 2,
                    file_name: "b.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![make_ann(1, 2, 0, BBox::new(5.0, 5.0, 10.0, 10.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: "nonexistent_b.jpg".to_string(),
                },
                UnifiedImage {
                    id: 3,
                    file_name: "c.jpg".to_string(),
                    width: 100,
                    height: 100,
                    annotations: vec![make_ann(2, 3, 1, BBox::new(5.0, 5.0, 10.0, 10.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: "nonexistent_c.jpg".to_string(),
                },
            ],
            categories: vec![
                Category {
                    id: 0,
                    name: "cat".to_string(),
                    supercategory: None,
                    color: "#ff0000".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
                Category {
                    id: 1,
                    name: "dog".to_string(),
                    supercategory: None,
                    color: "#00ff00".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
            ],
        };

        delete_dataset_images_inner(&mut dataset, &[1, 2], false).unwrap();
        assert_eq!(dataset.images.len(), 1);
        assert_eq!(dataset.images[0].id, 3);
        assert_eq!(dataset.info.total_images, 1);
        assert_eq!(dataset.info.total_annotations, 1);
        assert_eq!(dataset.info.class_distribution.get("cat"), None);
        assert_eq!(dataset.info.class_distribution.get("dog"), Some(&1));
    }

    #[test]
    fn update_image_annotations_updates_memory_stats_and_yolo_txt() {
        let temp_dir = std::env::temp_dir().join(format!("dm_update_ann_{}", uuid::Uuid::new_v4()));
        let images_dir = temp_dir.join("images");
        let labels_dir = temp_dir.join("labels");
        std::fs::create_dir_all(&images_dir).unwrap();
        std::fs::create_dir_all(&labels_dir).unwrap();

        let img_a = images_dir.join("a.jpg");
        let lbl_a = labels_dir.join("a.txt");
        std::fs::write(&img_a, b"img-a").unwrap();
        std::fs::write(&lbl_a, b"0 0.2 0.2 0.2 0.2\n0 0.7 0.7 0.2 0.2\n").unwrap();

        let mut initial_dist = HashMap::new();
        initial_dist.insert("cat".to_string(), 2);

        let mut dataset = UnifiedDataset {
            info: DatasetInfo {
                name: "test".to_string(),
                path: temp_dir.to_string_lossy().to_string(),
                total_images: 1,
                total_annotations: 2,
                class_distribution: initial_dist,
                task_type: Default::default(),
                kpt_shape: None,
            },
            images: vec![UnifiedImage {
                id: 10,
                file_name: "a.jpg".to_string(),
                width: 100,
                height: 100,
                annotations: vec![
                    make_ann(0, 10, 0, BBox::new(10.0, 10.0, 20.0, 20.0)),
                    make_ann(1, 10, 0, BBox::new(60.0, 60.0, 20.0, 20.0)),
                ],
                source_format: DetectedFormat::YOLO { classes_file: None },
                source_path: format!("file://{}", img_a.to_string_lossy()),
            }],
            categories: vec![
                Category {
                    id: 0,
                    name: "cat".to_string(),
                    supercategory: None,
                    color: "#ff0000".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
                Category {
                    id: 5,
                    name: "dog".to_string(),
                    supercategory: None,
                    color: "#00ff00".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
            ],
        };

        let mut updated_ann = make_ann(0, 999, 5, BBox::new(10.0, 20.0, 40.0, 60.0));
        updated_ann.area = 0.0;

        update_image_annotations_inner(&mut dataset, 10, vec![updated_ann], true).unwrap();
        let disk_after_update = std::fs::read_to_string(&lbl_a).unwrap();
        let updated_len = dataset.images[0].annotations.len();
        let updated_image_id = dataset.images[0].annotations[0].image_id;
        let updated_area = dataset.images[0].annotations[0].area;
        let total_after_update = dataset.info.total_annotations;
        let cat_count_after_update = dataset.info.class_distribution.get("cat").copied();
        let dog_count_after_update = dataset.info.class_distribution.get("dog").copied();
        let task_type_after_update = dataset.info.task_type;

        update_image_annotations_inner(&mut dataset, 10, vec![], true).unwrap();
        let disk_after_clear = std::fs::read_to_string(&lbl_a).unwrap();

        let missing_res = update_image_annotations_inner(&mut dataset, 9999, vec![], false);
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert_eq!(updated_len, 1);
        assert_eq!(updated_image_id, 10);
        assert!((updated_area - 2400.0).abs() < 1e-4);
        assert_eq!(total_after_update, 1);
        assert_eq!(cat_count_after_update, None);
        assert_eq!(dog_count_after_update, Some(1));
        assert_eq!(task_type_after_update, crate::formats::unified::TaskType::Detection);
        assert_eq!(disk_after_update, "1 0.300000 0.500000 0.400000 0.600000\n");
        assert_eq!(disk_after_clear, "");
        assert_eq!(dataset.info.total_annotations, 0);
        assert!(missing_res.is_err());
    }

    #[test]
    fn yolo_split_layout_labels_are_saved_and_deleted_in_labels_split_dir() {
        let root = std::env::temp_dir().join(format!("dm_split_layout_{}", uuid::Uuid::new_v4()));
        let img = root.join("images").join("val").join("a.jpg");
        let lbl = root.join("labels").join("val").join("a.txt");
        std::fs::create_dir_all(img.parent().unwrap()).unwrap();
        std::fs::create_dir_all(lbl.parent().unwrap()).unwrap();
        std::fs::write(&img, b"img").unwrap();
        std::fs::write(&lbl, "0 0.5 0.5 0.1 0.1\n").unwrap();

        let resolved = resolve_yolo_label_path(&img.to_string_lossy()).unwrap();
        assert_eq!(resolved, lbl);

        // A label that does not exist yet goes to labels/<split>/, not next to the image.
        let img_b = root.join("images").join("val").join("b.jpg");
        std::fs::write(&img_b, b"img").unwrap();
        let resolved_b = resolve_yolo_label_path(&img_b.to_string_lossy()).unwrap();
        assert_eq!(resolved_b, root.join("labels").join("val").join("b.txt"));

        // Flat layout keeps working.
        assert_eq!(
            mirrored_yolo_label_path(&root.join("images").join("c.jpg")),
            Some(root.join("labels").join("c.txt"))
        );

        let item = UnifiedImage {
            id: 0,
            file_name: "a.jpg".to_string(),
            width: 10,
            height: 10,
            annotations: vec![],
            source_format: DetectedFormat::YOLO { classes_file: None },
            source_path: img.to_string_lossy().to_string(),
        };
        delete_image_files(&root, &item).unwrap();
        let img_gone = !img.exists();
        let lbl_gone = !lbl.exists();
        let _ = std::fs::remove_dir_all(&root);
        assert!(img_gone, "image must be deleted");
        assert!(lbl_gone, "label in labels/<split>/ must be deleted with its image");
    }

    #[test]
    fn approve_image_drafts_clears_draft_flag() {
        let temp_dir = std::env::temp_dir().join(format!("dm_approve_draft_{}", uuid::Uuid::new_v4()));
        let images_dir = temp_dir.join("images");
        let labels_dir = temp_dir.join("labels");
        std::fs::create_dir_all(&images_dir).unwrap();
        std::fs::create_dir_all(&labels_dir).unwrap();

        let img_a = images_dir.join("a.jpg");
        let lbl_a = labels_dir.join("a.txt");
        std::fs::write(&img_a, b"img-a").unwrap();

        let mut draft_ann = make_ann(0, 10, 0, BBox::new(10.0, 20.0, 40.0, 60.0));
        draft_ann.is_draft = true;
        draft_ann.confidence = Some(0.85);

        let mut dataset = UnifiedDataset {
            info: DatasetInfo::default(),
            images: vec![UnifiedImage {
                id: 10,
                file_name: "a.jpg".to_string(),
                width: 100,
                height: 100,
                annotations: vec![draft_ann],
                source_format: DetectedFormat::YOLO { classes_file: None },
                source_path: format!("file://{}", img_a.to_string_lossy()),
            }],
            categories: vec![Category {
                id: 0,
                name: "cat".to_string(),
                supercategory: None,
                color: "#ff0000".to_string(),
                keypoint_names: None,
                skeleton: None,
            }],
        };

        approve_image_drafts_inner(&mut dataset, 10, true).unwrap();
        let disk_content = std::fs::read_to_string(&lbl_a).unwrap();
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert!(!dataset.images[0].annotations[0].is_draft);
        assert_eq!(dataset.images[0].annotations[0].confidence, Some(0.85));
        assert_eq!(disk_content, "0 0.300000 0.500000 0.400000 0.600000\n");
    }

    #[test]
    fn analyze_dataset_quality_selects_best_representative_and_detects_blur() {
        let temp_dir =
            std::env::temp_dir().join(format!("dm_quality_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let write_luma_png = |name: &str, f: &dyn Fn(u32, u32) -> u8| -> PathBuf {
            let mut img = image::GrayImage::new(64, 64);
            for y in 0..64u32 {
                for x in 0..64u32 {
                    img.put_pixel(x, y, image::Luma([f(x, y)]));
                }
            }
            let p = temp_dir.join(name);
            DynamicImage::ImageLuma8(img).save(&p).unwrap();
            p
        };

        // Cluster 1: two identical sharp images; id=2 has more annotations so it must be kept.
        let p1 = write_luma_png("dup_fewer.png", &|x, y| {
            let base = ((x / 8) * 25 + (y / 8) * 6).min(190) as i32;
            let detail = if ((x / 3) + (y / 3)) % 2 == 0 { 45 } else { -45 };
            (base + detail).clamp(0, 255) as u8
        });
        let p2 = write_luma_png("dup_more.png", &|x, y| {
            let base = ((x / 8) * 25 + (y / 8) * 6).min(190) as i32;
            let detail = if ((x / 3) + (y / 3)) % 2 == 0 { 45 } else { -45 };
            (base + detail).clamp(0, 255) as u8
        });

        // Cluster 2: two near-duplicate images with 0 annotations; id=4 is sharper than id=3.
        let p3 = write_luma_png("pair_softer.png", &|x, y| {
            let base = (((63 - x) / 8) * 25 + (y / 8) * 6).min(190) as i32;
            let detail = if ((x / 3) + (y / 3)) % 2 == 0 { 22 } else { -22 };
            (base + detail).clamp(0, 255) as u8
        });
        let p4 = write_luma_png("pair_sharper.png", &|x, y| {
            let base = (((63 - x) / 8) * 25 + (y / 8) * 6).min(190) as i32;
            let detail = if ((x / 3) + (y / 3)) % 2 == 0 { 50 } else { -50 };
            (base + detail).clamp(0, 255) as u8
        });

        // Blurry images: smooth gradients with low Laplacian variance, distinct from sharp ones.
        let p5 = write_luma_png("blurry_mid.png", &|x, _y| {
            (128.0 + 40.0 * (x as f64 * std::f64::consts::PI / 16.0).sin()).round() as u8
        });
        let p6 = write_luma_png("blurry_flat.png", &|x, _y| (120 + (x / 32)) as u8);

        let dataset = UnifiedDataset {
            info: DatasetInfo::default(),
            images: vec![
                UnifiedImage {
                    id: 1,
                    file_name: "dup_fewer.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![make_ann(1, 1, 0, BBox::new(4.0, 4.0, 40.0, 40.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: p1.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 2,
                    file_name: "dup_more.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![
                        make_ann(2, 2, 0, BBox::new(4.0, 4.0, 30.0, 30.0)),
                        make_ann(3, 2, 0, BBox::new(20.0, 20.0, 30.0, 30.0)),
                    ],
                    source_format: DetectedFormat::Unknown,
                    source_path: p2.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 3,
                    file_name: "pair_softer.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p3.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 4,
                    file_name: "pair_sharper.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p4.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 5,
                    file_name: "blurry_mid.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p5.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 6,
                    file_name: "blurry_flat.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p6.to_string_lossy().to_string(),
                },
            ],
            categories: vec![Category {
                id: 0,
                name: "cat".to_string(),
                supercategory: None,
                color: "#ff0000".to_string(),
                keypoint_names: None,
                skeleton: None,
            }],
        };

        let cfg = QualityAnalysisConfig {
            hamming_threshold: 6,
            blur_threshold: 60.0,
        };
        let report = analyze_dataset_quality_inner(&dataset, &cfg);
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert_eq!(report.analyzed_images, 6);
        assert_eq!(report.near_duplicate_clusters.len(), 2);
        assert_eq!(report.near_duplicate_count, 2);

        let ann_cluster = report
            .near_duplicate_clusters
            .iter()
            .find(|c| c.keep_image_id == 2 || c.duplicate_image_ids.contains(&2))
            .expect("cluster with images 1 and 2");
        assert_eq!(ann_cluster.keep_image_id, 2);
        assert_eq!(ann_cluster.duplicate_image_ids, vec![1]);
        assert!((ann_cluster.avg_similarity_pct - 100.0).abs() < 1e-4);

        let sharp_cluster = report
            .near_duplicate_clusters
            .iter()
            .find(|c| c.keep_image_id == 4 || c.duplicate_image_ids.contains(&4))
            .expect("cluster with images 3 and 4");
        assert_eq!(sharp_cluster.keep_image_id, 4);
        assert_eq!(sharp_cluster.duplicate_image_ids, vec![3]);

        let blurry_ids: Vec<u64> = report.blurry_items.iter().map(|b| b.image_id).collect();
        assert_eq!(blurry_ids, vec![6, 5]);
        assert!(report.blurry_items[0].sharpness_score <= report.blurry_items[1].sharpness_score);
        assert!(report.blurry_items.iter().all(|b| b.sharpness_score < cfg.blur_threshold));
    }

    #[test]
    fn analyze_dataset_quality_uses_cache_across_threshold_and_bbox_updates() {
        let temp_dir =
            std::env::temp_dir().join(format!("dm_quality_cache_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let write_luma_png = |name: &str, f: &dyn Fn(u32, u32) -> u8| -> PathBuf {
            let mut img = image::GrayImage::new(64, 64);
            for y in 0..64u32 {
                for x in 0..64u32 {
                    img.put_pixel(x, y, image::Luma([f(x, y)]));
                }
            }
            let p = temp_dir.join(name);
            DynamicImage::ImageLuma8(img).save(&p).unwrap();
            p
        };

        let p_dup_a = write_luma_png("dup_a.png", &|x, y| {
            let base = ((x / 8) * 25 + (y / 8) * 6).min(190) as i32;
            let detail = if ((x / 3) + (y / 3)) % 2 == 0 { 45 } else { -45 };
            (base + detail).clamp(0, 255) as u8
        });
        let p_dup_b = write_luma_png("dup_b.png", &|x, y| {
            let mut base = ((x / 8) * 25 + (y / 8) * 6).min(190) as i32;
            if y < 8 && x < 16 {
                base += 80;
            }
            let detail = if ((x / 3) + (y / 3)) % 2 == 0 { 30 } else { -30 };
            (base + detail).clamp(0, 255) as u8
        });
        let p_bokeh = write_luma_png("bokeh_subject.png", &|x, y| {
            if (16..48).contains(&x) && (16..48).contains(&y) {
                if ((x / 4) + (y / 4)) % 2 == 0 {
                    235
                } else {
                    20
                }
            } else {
                120
            }
        });
        let p_soft = write_luma_png("mid_soft.png", &|x, _y| {
            (128.0 + 40.0 * (x as f64 * std::f64::consts::PI / 8.0).sin()).round() as u8
        });

        let mut dataset = UnifiedDataset {
            info: DatasetInfo::default(),
            images: vec![
                UnifiedImage {
                    id: 10,
                    file_name: "dup_a.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p_dup_a.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 11,
                    file_name: "dup_b.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p_dup_b.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 12,
                    file_name: "bokeh_subject.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![make_ann(1, 12, 0, BBox::new(16.0, 16.0, 32.0, 32.0))],
                    source_format: DetectedFormat::Unknown,
                    source_path: p_bokeh.to_string_lossy().to_string(),
                },
                UnifiedImage {
                    id: 13,
                    file_name: "mid_soft.png".to_string(),
                    width: 64,
                    height: 64,
                    annotations: vec![],
                    source_format: DetectedFormat::Unknown,
                    source_path: p_soft.to_string_lossy().to_string(),
                },
            ],
            categories: vec![Category {
                id: 0,
                name: "cat".to_string(),
                supercategory: None,
                color: "#ff0000".to_string(),
                keypoint_names: None,
                skeleton: None,
            }],
        };

        // Pass 1: cold cache with strict thresholds.
        let cfg_strict = QualityAnalysisConfig {
            hamming_threshold: 0,
            blur_threshold: 5.0,
        };
        let (report_1, hits_1, misses_1) = analyze_dataset_quality_with_stats(&dataset, &cfg_strict);
        assert_eq!(hits_1, 0);
        assert_eq!(misses_1, 4);
        assert_eq!(report_1.analyzed_images, 4);
        assert_eq!(report_1.near_duplicate_count, 0);
        assert!(report_1.blurry_items.is_empty());

        // Pass 2: repeat scan with adjusted thresholds must hit cache for all 4 images.
        let cfg_relaxed = QualityAnalysisConfig {
            hamming_threshold: 10,
            blur_threshold: 60.0,
        };
        let report_inner = analyze_dataset_quality_inner(&dataset, &cfg_relaxed);
        let (report_2, hits_2, misses_2) =
            analyze_dataset_quality_with_stats(&dataset, &cfg_relaxed);
        assert_eq!(hits_2, 4);
        assert_eq!(misses_2, 0);
        assert_eq!(report_2.analyzed_images, 4);
        assert_eq!(report_inner.near_duplicate_count, 1);
        assert_eq!(report_2.near_duplicate_clusters.len(), 1);
        assert_eq!(report_2.near_duplicate_clusters[0].keep_image_id, 10);
        assert_eq!(
            report_2.near_duplicate_clusters[0].duplicate_image_ids,
            vec![11]
        );
        let blurry_2: Vec<u64> = report_2.blurry_items.iter().map(|b| b.image_id).collect();
        assert_eq!(blurry_2, vec![13]);
        assert_eq!(
            report_inner
                .blurry_items
                .iter()
                .map(|b| b.image_id)
                .collect::<Vec<_>>(),
            blurry_2
        );

        // Pass 3: changing a bbox invalidates only that image's cache entry and recomputes sharpness.
        dataset.images[2].annotations =
            vec![make_ann(1, 12, 0, BBox::new(0.0, 0.0, 12.0, 12.0))];
        let (report_3, hits_3, misses_3) =
            analyze_dataset_quality_with_stats(&dataset, &cfg_relaxed);
        let _ = std::fs::remove_dir_all(&temp_dir);

        assert_eq!(hits_3, 3);
        assert_eq!(misses_3, 1);
        let blurry_3: Vec<u64> = report_3.blurry_items.iter().map(|b| b.image_id).collect();
        assert_eq!(blurry_3, vec![12, 13]);
    }
}
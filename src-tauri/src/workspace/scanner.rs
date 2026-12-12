use crate::formats::{coco, huggingface, label_studio, tfrecord, voc, yolo};
use crate::formats::unified::{
    infer_kpt_shape, infer_task_type, Category, DatasetInfo, UnifiedDataset,
};
use crate::types::{DetectedFormat, ScanOptions};
use crate::workspace::archive;
use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static SCAN_CANCELLED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone)]
pub struct ScanProgress {
    pub current: usize,
    pub total: usize,
    pub stage: String,
}

pub fn set_scan_cancelled(cancelled: bool) {
    SCAN_CANCELLED.store(cancelled, Ordering::SeqCst);
}

pub fn is_scan_cancelled() -> bool {
    SCAN_CANCELLED.load(Ordering::SeqCst)
}

pub fn scan_workspace(root: &Path, options: Option<ScanOptions>) -> Result<UnifiedDataset> {
    SCAN_CANCELLED.store(false, Ordering::SeqCst);
    let opts = options.unwrap_or_default();
    let emit_progress = opts.emit_progress.unwrap_or(false);
    let offset = opts.offset.unwrap_or(0);
    let limit = opts.limit.unwrap_or(usize::MAX);

    let effective_root: PathBuf = if archive::is_archive_file(root) {
        archive::extract_zip_archive(root)?
    } else if archive::is_yaml_file(root) {
        root.parent().unwrap_or(root).to_path_buf()
    } else {
        root.to_path_buf()
    };

    let format = if archive::is_yaml_file(root) {
        DetectedFormat::YOLO {
            classes_file: Some(root.to_string_lossy().to_string()),
        }
    } else {
        crate::workspace::detector::detect_format(&effective_root)?
    };

    let scan_root = if effective_root.is_file() {
        effective_root.parent().unwrap_or(&effective_root)
    } else {
        effective_root.as_path()
    };

    let mut dataset = match &format {
        DetectedFormat::YOLO { classes_file } => {
            yolo::parse_yolo_dataset(scan_root, classes_file.as_deref(), emit_progress)?
        }
        DetectedFormat::COCO { annotation_file } => {
            coco::parse_coco_dataset(scan_root, annotation_file, emit_progress)?
        }
        DetectedFormat::VOC { annotations_dir } => {
            voc::parse_voc_dataset(scan_root, annotations_dir, emit_progress)?
        }
        DetectedFormat::LabelStudio { json_file } => {
            label_studio::parse_label_studio_dataset(scan_root, json_file, emit_progress)?
        }
        DetectedFormat::TFRecord { record_files } => {
            tfrecord::parse_tfrecord_dataset(scan_root, record_files)?
        }
        DetectedFormat::HuggingFace { files } => {
            huggingface::parse_huggingface_dataset(scan_root, files)?
        }
        DetectedFormat::RawImages { .. } => scan_raw_images(scan_root, emit_progress)?,
        DetectedFormat::Mixed { formats } => {
            let mut combined = UnifiedDataset::default();
            let mut cat_by_name: HashMap<String, Category> = HashMap::new();
            let mut next_cat_id = 0u64;
            let mut next_img_id = 0u64;
            let mut next_ann_id = 0u64;
            for fmt in formats {
                let single = scan_single_format(scan_root, fmt, emit_progress)?;
                let mut local_cat_map: HashMap<u64, u64> = HashMap::new();
                for cat in single.categories {
                    let unified = cat_by_name.entry(cat.name.clone()).or_insert_with(|| {
                        let id = next_cat_id;
                        next_cat_id += 1;
                        Category {
                            id,
                            name: cat.name,
                            supercategory: cat.supercategory,
                            color: cat.color,
                            keypoint_names: cat.keypoint_names,
                            skeleton: cat.skeleton,
                        }
                    });
                    local_cat_map.insert(cat.id, unified.id);
                }
                for mut img in single.images {
                    img.id = next_img_id;
                    for ann in &mut img.annotations {
                        if let Some(&mapped) = local_cat_map.get(&ann.category_id) {
                            ann.category_id = mapped;
                        }
                        ann.image_id = next_img_id;
                        ann.id = next_ann_id;
                        next_ann_id += 1;
                    }
                    next_img_id += 1;
                    combined.images.push(img);
                }
            }
            let mut categories: Vec<Category> = cat_by_name.into_values().collect();
            categories.sort_by_key(|c| c.id);
            combined.categories = categories;
            combined
        }
        DetectedFormat::Unknown => {
            return Err(anyhow::anyhow!("Unknown dataset format"));
        }
    };

    if is_scan_cancelled() {
        return Err(anyhow::anyhow!("Scan cancelled by user"));
    }

    let info = generate_dataset_info(&dataset, &effective_root);

    if offset > 0 || limit < usize::MAX {
        let len = dataset.images.len();
        let skip = offset.min(len);
        let take = (offset.saturating_add(limit)).min(len).saturating_sub(skip);
        dataset.images = dataset.images.into_iter().skip(skip).take(take).collect();
        for (i, img) in dataset.images.iter_mut().enumerate() {
            img.id = i as u64;
            for ann in &mut img.annotations {
                ann.image_id = i as u64;
            }
        }
    }

    Ok(UnifiedDataset { info, ..dataset })
}

fn scan_single_format(
    root: &Path,
    format: &DetectedFormat,
    emit_progress: bool,
) -> Result<UnifiedDataset> {
    match format {
        DetectedFormat::YOLO { classes_file } => {
            yolo::parse_yolo_dataset(root, classes_file.as_deref(), emit_progress)
        }
        DetectedFormat::COCO { annotation_file } => {
            coco::parse_coco_dataset(root, annotation_file, emit_progress)
        }
        DetectedFormat::VOC { annotations_dir } => {
            voc::parse_voc_dataset(root, annotations_dir, emit_progress)
        }
        DetectedFormat::LabelStudio { json_file } => {
            label_studio::parse_label_studio_dataset(root, json_file, emit_progress)
        }
        DetectedFormat::TFRecord { record_files } => {
            tfrecord::parse_tfrecord_dataset(root, record_files)
        }
        DetectedFormat::HuggingFace { files } => {
            huggingface::parse_huggingface_dataset(root, files)
        }
        DetectedFormat::RawImages { .. } => scan_raw_images(root, emit_progress),
        _ => Err(anyhow::anyhow!("Unsupported format for single scan")),
    }
}

fn scan_raw_images(root: &Path, emit_progress: bool) -> Result<UnifiedDataset> {
    use crate::formats::unified::UnifiedImage;
    use crate::workspace::detector::{is_image_ext, is_skipped_dir};
    use rayon::prelude::*;
    use walkdir::WalkDir;

    let _ = emit_progress;

    let mut paths: Vec<PathBuf> = WalkDir::new(root)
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
        .map(|e| e.path().to_path_buf())
        .collect();

    paths.sort();
    let image_count = paths.len();

    let dims: Vec<Option<(u32, u32)>> = paths
        .par_iter()
        .map(|p| {
            if is_scan_cancelled() {
                return None;
            }
            let wh = image::io::Reader::open(p)
                .ok()
                .and_then(|r| r.with_guessed_format().ok())
                .and_then(|r| r.into_dimensions().ok())
                .unwrap_or((0, 0));
            Some(wh)
        })
        .collect();

    if is_scan_cancelled() {
        return Err(anyhow::anyhow!("Scan cancelled by user"));
    }

    let images: Vec<UnifiedImage> = paths
        .into_iter()
        .zip(dims.into_iter())
        .enumerate()
        .map(|(idx, (p, wh))| {
            let (width, height) = wh.unwrap_or((0, 0));
            let file_name = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let raw_path = p.to_string_lossy().to_string();
            let source_path = raw_path.strip_prefix(r"\\?\").unwrap_or(&raw_path).to_string();

            UnifiedImage {
                id: idx as u64,
                file_name,
                width,
                height,
                annotations: vec![],
                source_format: DetectedFormat::RawImages { image_count },
                source_path,
            }
        })
        .collect();

    Ok(UnifiedDataset {
        info: DatasetInfo::default(),
        images,
        categories: vec![],
    })
}

fn generate_dataset_info(dataset: &UnifiedDataset, root: &Path) -> DatasetInfo {
    let mut class_distribution: HashMap<String, usize> = HashMap::new();
    let total_annotations: usize = dataset.images.iter().map(|img| img.annotations.len()).sum();

    for img in &dataset.images {
        for ann in &img.annotations {
            if let Some(cat) = dataset.categories.iter().find(|c| c.id == ann.category_id) {
                *class_distribution.entry(cat.name.clone()).or_insert(0) += 1;
            }
        }
    }

    let task_type = infer_task_type(&dataset.images);
    let kpt_shape = dataset.info.kpt_shape.or_else(|| infer_kpt_shape(&dataset.images));

    DatasetInfo {
        name: root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Unknown")
            .to_string(),
        path: root.to_string_lossy().to_string(),
        total_images: dataset.images.len(),
        total_annotations,
        class_distribution,
        task_type,
        kpt_shape,
    }
}

impl Default for UnifiedDataset {
    fn default() -> Self {
        Self {
            info: DatasetInfo::default(),
            images: Vec::new(),
            categories: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn scans_raw_images_folder() {
        let dir = std::env::temp_dir().join(format!("dm_scan_raw_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("sub")).unwrap();

        let img1 = image::RgbImage::from_pixel(16, 12, image::Rgb([10, 20, 30]));
        img1.save(dir.join("a.png")).unwrap();
        let img2 = image::RgbImage::from_pixel(32, 24, image::Rgb([40, 50, 60]));
        img2.save(dir.join("sub").join("b.png")).unwrap();

        let dataset = scan_workspace(&dir, None).unwrap();
        assert_eq!(dataset.images.len(), 2);
        assert!(dataset.categories.is_empty());
        assert_eq!(dataset.info.total_images, 2);
        assert_eq!(dataset.info.total_annotations, 0);

        for img in &dataset.images {
            assert!(img.annotations.is_empty());
            assert!(matches!(
                img.source_format,
                DetectedFormat::RawImages { image_count: 2 }
            ));
        }
        assert_eq!(dataset.images[0].file_name, "a.png");
        assert_eq!((dataset.images[0].width, dataset.images[0].height), (16, 12));
        assert_eq!(dataset.images[1].file_name, "b.png");
        assert_eq!((dataset.images[1].width, dataset.images[1].height), (32, 24));

        let _ = fs::remove_dir_all(&dir);
    }
}

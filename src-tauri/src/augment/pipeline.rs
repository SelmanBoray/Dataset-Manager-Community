use crate::formats::unified::{format_ultralytics_yaml, format_yolo_annotation_line, infer_kpt_shape, infer_task_type, BBox, UnifiedAnnotation, UnifiedDataset};
use crate::types::{AugmentOp, AugmentPipeline};
use anyhow::{anyhow, Result};
use base64::{engine::general_purpose, Engine as _};
use image::{DynamicImage, Rgb, RgbImage};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct AugmentResult {
    pub output_path: String,
    pub affected_files: usize,
}

const PREVIEW_VARIANTS: usize = 3;
const PREVIEW_DEFAULT_SEED: u64 = 42;

/// Upper bound on operations per pipeline (same as the recipe validator's MAX_AUGMENT_OPS).
pub const MAX_AUGMENT_OPS: usize = 32;

const ROTATE_DEGREES_RANGE: (f64, f64) = (-360.0, 360.0);
const FACTOR_RANGE: (f64, f64) = (0.0, 10.0);
const NOISE_STD_RANGE: (f64, f64) = (0.0, 255.0);
const BLUR_SIGMA_RANGE: (f64, f64) = (0.0, 50.0);

fn numeric_param_range(op_type: &str) -> Option<(&'static str, (f64, f64))> {
    match op_type {
        "Rotate" => Some(("degrees", ROTATE_DEGREES_RANGE)),
        "Brightness" | "Contrast" => Some(("factor", FACTOR_RANGE)),
        "Noise" => Some(("std", NOISE_STD_RANGE)),
        "Blur" => Some(("sigma", BLUR_SIGMA_RANGE)),
        _ => None,
    }
}

/// Rejects pipelines whose parameters could panic the sampler (NaN/inf ranges; release builds
/// abort on panic) or make a single image take unbounded time/memory (huge blur sigma, op count).
/// Limits mirror the recipe validator so the direct (UI/MCP) path and recipes agree.
pub fn validate_augment_pipeline(pipeline: &AugmentPipeline) -> Result<()> {
    if pipeline.operations.len() > MAX_AUGMENT_OPS {
        return Err(anyhow!(
            "Too many augmentation operations: {} (at most {} allowed)",
            pipeline.operations.len(),
            MAX_AUGMENT_OPS
        ));
    }
    for (idx, op) in pipeline.operations.iter().enumerate() {
        let n = idx + 1;
        if !matches!(
            op.op_type.as_str(),
            "Rotate" | "Flip" | "Brightness" | "Contrast" | "Noise" | "Blur"
        ) {
            return Err(anyhow!(
                "Operation #{n}: unsupported augmentation type '{}'",
                op.op_type
            ));
        }
        if !op.probability.is_finite() || !(0.0..=1.0).contains(&op.probability) {
            return Err(anyhow!(
                "Operation #{n} ({}): probability must be between 0 and 1 (got {})",
                op.op_type,
                op.probability
            ));
        }
        if let Some((key, (min, max))) = numeric_param_range(&op.op_type) {
            match op.params.get(key) {
                None | Some(serde_json::Value::Null) => {}
                Some(v) => {
                    let value = v.as_f64().ok_or_else(|| {
                        anyhow!("Operation #{n} ({}): '{key}' must be a number", op.op_type)
                    })?;
                    if !value.is_finite() || value < min || value > max {
                        return Err(anyhow!(
                            "Operation #{n} ({}): '{key}' must be between {min} and {max} (got {value})",
                            op.op_type
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Reads a numeric parameter, falling back to `default` for missing/non-finite values and
/// clamping into `range`. Second line of defence behind `validate_augment_pipeline`.
fn bounded_param(op: &AugmentOp, key: &str, default: f64, range: (f64, f64)) -> f32 {
    let v = op
        .params
        .get(key)
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .unwrap_or(default);
    v.clamp(range.0, range.1) as f32
}

pub fn preview_augmentation(image_path: &str, pipeline: AugmentPipeline) -> Result<Vec<String>> {
    validate_augment_pipeline(&pipeline)?;
    let clean = image_path.strip_prefix("file://").unwrap_or(image_path);
    let img = image::open(clean)?;
    let mut results = Vec::new();

    let mut orig_bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut orig_bytes), image::ImageFormat::Png)?;
    results.push(general_purpose::STANDARD.encode(&orig_bytes));

    let base_seed = pipeline.seed.unwrap_or(PREVIEW_DEFAULT_SEED);
    for variant in 0..PREVIEW_VARIANTS {
        let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(variant as u64));
        let mut aug_img = img.clone();
        let mut dummy_anns = Vec::new();
        for op in &pipeline.operations {
            aug_img = apply_augment_op(aug_img, &mut dummy_anns, op, &mut rng)?;
        }

        let mut bytes = Vec::new();
        aug_img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)?;
        results.push(general_purpose::STANDARD.encode(&bytes));
    }

    Ok(results)
}

pub fn run_augmentation(
    dataset: UnifiedDataset,
    pipeline: AugmentPipeline,
    output_dir: String,
) -> Result<AugmentResult> {
    validate_augment_pipeline(&pipeline)?;
    if dataset.images.is_empty() {
        return Err(anyhow!("Dataset contains no images to augment"));
    }

    let output_path = Path::new(&output_dir);
    let source_root = Path::new(&dataset.info.path);
    if let (Ok(a), Ok(b)) = (output_path.canonicalize(), source_root.canonicalize()) {
        if a == b {
            return Err(anyhow!(
                "Output folder must differ from the dataset folder to avoid overwriting source files"
            ));
        }
    }

    let images_dir = output_path.join("images");
    let labels_dir = output_path.join("labels");
    fs::create_dir_all(&images_dir)?;
    fs::create_dir_all(&labels_dir)?;

    let mut rng = match pipeline.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };

    let mut augmented_count = 0;

    for image in &dataset.images {
        let clean_path = image.source_path.strip_prefix("file://").unwrap_or(&image.source_path);
        let src_path = Path::new(clean_path);
        if !src_path.exists() {
            continue;
        }

        let mut img = image::open(src_path)?;
        let mut transformed_anns = image.annotations.clone();

        for op in &pipeline.operations {
            if rng.gen::<f32>() < op.probability {
                img = apply_augment_op(img, &mut transformed_anns, op, &mut rng)?;
            }
        }

        let ext = src_path.extension().and_then(|s| s.to_str()).unwrap_or("jpg");
        let stem = Path::new(&image.file_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image");
        let new_name = unique_name(&images_dir, &format!("{}_aug.{}", stem, ext));
        let new_image_path = images_dir.join(&new_name);
        img.save(&new_image_path)?;

        let new_label_name = Path::new(&new_name)
            .file_stem()
            .map(|s| format!("{}.txt", s.to_string_lossy()))
            .unwrap_or_else(|| "labels.txt".to_string());
        let new_label_path = labels_dir.join(new_label_name);
        let label_content = generate_yolo_labels(&transformed_anns, img.width(), img.height(), &dataset);
        fs::write(&new_label_path, label_content)?;

        augmented_count += 1;
    }

    if !dataset.categories.is_empty() {
        let class_names: Vec<String> = dataset.categories.iter().map(|c| c.name.clone()).collect();
        fs::write(output_path.join("classes.txt"), class_names.join("\n"))?;
        let task_type = infer_task_type(&dataset.images);
        let kpt_shape = dataset.info.kpt_shape.or_else(|| infer_kpt_shape(&dataset.images));
        let yaml = format_ultralytics_yaml(output_path, "images", "images", None, &class_names, kpt_shape, task_type);
        fs::write(output_path.join("data.yaml"), yaml)?;
    } else {
        let classes_src = Path::new(&dataset.info.path).join("classes.txt");
        if classes_src.exists() {
            fs::copy(classes_src, output_path.join("classes.txt"))?;
        }
    }

    Ok(AugmentResult {
        output_path: output_dir,
        affected_files: augmented_count,
    })
}

fn unique_name(dir: &Path, file_name: &str) -> String {
    if !dir.join(file_name).exists() {
        return file_name.to_string();
    }
    let path = Path::new(file_name);
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "image".to_string());
    let ext = path.extension().map(|s| s.to_string_lossy().to_string());
    let mut counter = 1;
    loop {
        let candidate = match &ext {
            Some(ext) => format!("{}_{}.{}", stem, counter, ext),
            None => format!("{}_{}", stem, counter),
        };
        if !dir.join(&candidate).exists() {
            return candidate;
        }
        counter += 1;
    }
}

fn apply_augment_op(
    img: DynamicImage,
    annotations: &mut Vec<UnifiedAnnotation>,
    op: &AugmentOp,
    rng: &mut StdRng,
) -> Result<DynamicImage> {
    match op.op_type.as_str() {
        "Rotate" => {
            let degrees = bounded_param(op, "degrees", 10.0, ROTATE_DEGREES_RANGE).abs();
            if degrees <= f32::EPSILON {
                return Ok(img);
            }
            let angle = rng.gen_range(-degrees..=degrees);
            let (w, h) = (img.width() as f32, img.height() as f32);
            rotate_annotations(annotations, angle, w, h);
            Ok(rotate_image(&img, angle))
        }
        "Flip" => {
            let horizontal = op.params.get("horizontal").and_then(|v| v.as_bool()).unwrap_or(true);
            let vertical = op.params.get("vertical").and_then(|v| v.as_bool()).unwrap_or(false);
            let (w, h) = (img.width() as f32, img.height() as f32);
            let mut result = img;
            if horizontal {
                result = result.fliph();
                flip_annotations_h(annotations, w);
            }
            if vertical {
                result = result.flipv();
                flip_annotations_v(annotations, h);
            }
            Ok(result)
        }
        "Brightness" => {
            let raw = bounded_param(op, "factor", 1.2, FACTOR_RANGE);
            let delta = (raw - 1.0).abs();
            if delta <= f32::EPSILON {
                return Ok(img);
            }
            let lo = (1.0 - delta).max(0.05);
            let hi = (1.0 + delta).max(lo);
            let sampled = if (hi - lo).abs() <= f32::EPSILON {
                lo
            } else {
                rng.gen_range(lo..=hi)
            };
            let amount = ((sampled - 1.0) * 128.0).round() as i32;
            Ok(img.brighten(amount.clamp(-255, 255)))
        }
        "Contrast" => {
            let raw = bounded_param(op, "factor", 1.2, FACTOR_RANGE);
            let delta = (raw - 1.0).abs();
            if delta <= f32::EPSILON {
                return Ok(img);
            }
            let max_c = (delta * 100.0).min(100.0);
            let c = rng.gen_range(-max_c..=max_c);
            Ok(img.adjust_contrast(c))
        }
        "Noise" => {
            let std = bounded_param(op, "std", 10.0, NOISE_STD_RANGE);
            if std <= f32::EPSILON {
                return Ok(img);
            }
            Ok(add_noise(img, std, rng))
        }
        "Blur" => {
            let sigma = bounded_param(op, "sigma", 1.5, BLUR_SIGMA_RANGE);
            if sigma <= 0.0 {
                return Ok(img);
            }
            Ok(img.blur(sigma.max(0.1)))
        }
        _ => Ok(img),
    }
}

fn flip_annotations_h(annotations: &mut [UnifiedAnnotation], w: f32) {
    if w <= 0.0 {
        return;
    }
    for ann in annotations.iter_mut() {
        ann.bbox.x = (w - (ann.bbox.x + ann.bbox.width)).clamp(0.0, w);
        if let Some(polys) = &mut ann.segmentation {
            for poly in polys.iter_mut() {
                for (idx, coord) in poly.iter_mut().enumerate() {
                    if idx % 2 == 0 {
                        *coord = (w - *coord).clamp(0.0, w);
                    }
                }
            }
        }
        if let Some(obb) = &mut ann.obb {
            for i in 0..4 { obb[i * 2] = (w - obb[i * 2]).clamp(0.0, w); }
        }
        if let Some(kps) = &mut ann.keypoints {
            for kp in kps.iter_mut() { if kp.visibility > 0 { kp.x = (w - kp.x).clamp(0.0, w); } }
        }
    }
}

fn flip_annotations_v(annotations: &mut [UnifiedAnnotation], h: f32) {
    if h <= 0.0 {
        return;
    }
    for ann in annotations.iter_mut() {
        ann.bbox.y = (h - (ann.bbox.y + ann.bbox.height)).clamp(0.0, h);
        if let Some(polys) = &mut ann.segmentation {
            for poly in polys.iter_mut() {
                for (idx, coord) in poly.iter_mut().enumerate() {
                    if idx % 2 == 1 {
                        *coord = (h - *coord).clamp(0.0, h);
                    }
                }
            }
        }
        if let Some(obb) = &mut ann.obb {
            for i in 0..4 { obb[i * 2 + 1] = (h - obb[i * 2 + 1]).clamp(0.0, h); }
        }
        if let Some(kps) = &mut ann.keypoints {
            for kp in kps.iter_mut() { if kp.visibility > 0 { kp.y = (h - kp.y).clamp(0.0, h); } }
        }
    }
}

fn rotate_annotations(annotations: &mut Vec<UnifiedAnnotation>, angle_deg: f32, w: f32, h: f32) {
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let cx = w / 2.0;
    let cy = h / 2.0;
    let (sin, cos) = angle_deg.to_radians().sin_cos();

    for ann in annotations.iter_mut() {
        let b = ann.bbox;
        let corners = [
            (b.x, b.y),
            (b.x + b.width, b.y),
            (b.x + b.width, b.y + b.height),
            (b.x, b.y + b.height),
        ];
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for (px, py) in corners {
            let dx = px - cx;
            let dy = py - cy;
            let tx = cos * dx - sin * dy + cx;
            let ty = sin * dx + cos * dy + cy;
            min_x = min_x.min(tx);
            max_x = max_x.max(tx);
            min_y = min_y.min(ty);
            max_y = max_y.max(ty);
        }

        let nx1 = min_x.clamp(0.0, w);
        let nx2 = max_x.clamp(0.0, w);
        let ny1 = min_y.clamp(0.0, h);
        let ny2 = max_y.clamp(0.0, h);
        ann.bbox = BBox::new(nx1, ny1, (nx2 - nx1).max(0.0), (ny2 - ny1).max(0.0));
        ann.area = ann.bbox.width * ann.bbox.height;

        if let Some(polys) = &mut ann.segmentation {
            for poly in polys.iter_mut() {
                for pair in poly.chunks_exact_mut(2) {
                    let dx = pair[0] - cx;
                    let dy = pair[1] - cy;
                    pair[0] = (cos * dx - sin * dy + cx).clamp(0.0, w);
                    pair[1] = (sin * dx + cos * dy + cy).clamp(0.0, h);
                }
            }
        }
        if let Some(obb) = &mut ann.obb {
            for i in 0..4 {
                let dx = obb[i * 2] - cx; let dy = obb[i * 2 + 1] - cy;
                obb[i * 2] = (cos * dx - sin * dy + cx).clamp(0.0, w);
                obb[i * 2 + 1] = (sin * dx + cos * dy + cy).clamp(0.0, h);
            }
        }
        if let Some(kps) = &mut ann.keypoints {
            for kp in kps.iter_mut() {
                if kp.visibility > 0 {
                    let dx = kp.x - cx; let dy = kp.y - cy;
                    kp.x = (cos * dx - sin * dy + cx).clamp(0.0, w);
                    kp.y = (sin * dx + cos * dy + cy).clamp(0.0, h);
                }
            }
        }
    }

    annotations.retain(|ann| ann.bbox.width > 0.5 && ann.bbox.height > 0.5);
}

fn rotate_image(img: &DynamicImage, angle_deg: f32) -> DynamicImage {
    let src = img.to_rgb8();
    let (w, h) = (src.width(), src.height());
    if w == 0 || h == 0 {
        return DynamicImage::ImageRgb8(src);
    }
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let theta = angle_deg.to_radians();
    let (sin, cos) = theta.sin_cos();
    let mut dst = RgbImage::from_pixel(w, h, Rgb([0, 0, 0]));

    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let sx = cos * dx + sin * dy + cx;
            let sy = -sin * dx + cos * dy + cy;
            if sx >= 0.0 && sy >= 0.0 {
                let (ix, iy) = (sx as u32, sy as u32);
                if ix < w && iy < h {
                    dst.put_pixel(x, y, *src.get_pixel(ix, iy));
                }
            }
        }
    }

    DynamicImage::ImageRgb8(dst)
}

fn add_noise(img: DynamicImage, std: f32, rng: &mut StdRng) -> DynamicImage {
    let mut result = img.to_rgb8();

    for pixel in result.pixels_mut() {
        let mut channels = pixel.0;
        for channel in &mut channels {
            let noise: f32 = rng.gen_range(-std..=std);
            let val = *channel as f32 + noise;
            *channel = val.clamp(0.0, 255.0) as u8;
        }
        pixel.0 = channels;
    }

    DynamicImage::ImageRgb8(result)
}

fn generate_yolo_labels(
    annotations: &[UnifiedAnnotation],
    img_w: u32,
    img_h: u32,
    dataset: &UnifiedDataset,
) -> String {
    let mut content = String::new();
    for ann in annotations {
        let class_idx = if dataset.categories.is_empty() {
            Some(ann.category_id as usize)
        } else {
            dataset.categories.iter().position(|c| c.id == ann.category_id)
        };
        if let Some(idx) = class_idx {
            content.push_str(&format_yolo_annotation_line(ann, idx, img_w, img_h));
            content.push('\n');
        }
    }
    content
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::{BBox, Category, DatasetInfo, UnifiedAnnotation, UnifiedImage};
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("dm_aug_{}_{}", tag, std::process::id()))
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
                    is_draft: false, confidence: None,
                }],
                source_format: crate::types::DetectedFormat::YOLO { classes_file: None },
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

    fn all_ops_pipeline() -> AugmentPipeline {
        let make = |op_type: &str, params: Vec<(&str, serde_json::Value)>| AugmentOp {
            op_type: op_type.to_string(),
            params: params.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            probability: 1.0,
        };
        AugmentPipeline {
            operations: vec![
                make("Rotate", vec![("degrees", serde_json::json!(15.0))]),
                make("Flip", vec![("horizontal", serde_json::json!(true))]),
                make("Brightness", vec![("factor", serde_json::json!(1.3))]),
                make("Contrast", vec![("factor", serde_json::json!(1.3))]),
                make("Noise", vec![("std", serde_json::json!(8.0))]),
                make("Blur", vec![("sigma", serde_json::json!(1.5))]),
            ],
            seed: Some(7),
        }
    }

    #[test]
    fn preview_returns_original_plus_variants_deterministically() {
        let dir = temp_dir("preview");
        let _ = fs::remove_dir_all(&dir);
        let dataset = build_dataset(&dir);
        let image_path = dataset.images[0].source_path.clone();

        let first = preview_augmentation(&image_path, all_ops_pipeline()).unwrap();
        assert_eq!(first.len(), 1 + PREVIEW_VARIANTS, "original + variants expected");
        assert!(first.iter().all(|s| !s.is_empty()), "preview images must be non-empty");

        let second = preview_augmentation(&image_path, all_ops_pipeline()).unwrap();
        assert_eq!(first, second, "seeded preview must be deterministic");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_augmentation_writes_images_and_labels_to_target() {
        let dir = temp_dir("run");
        let _ = fs::remove_dir_all(&dir);
        let dataset = build_dataset(&dir);
        let out = dir.join("augout");

        let result = run_augmentation(dataset, all_ops_pipeline(), out.to_string_lossy().to_string()).unwrap();
        assert_eq!(result.affected_files, 1);

        let image_path = out.join("images").join("a_aug.jpg");
        let label_path = out.join("labels").join("a_aug.txt");
        assert!(image_path.exists(), "augmented image missing: {}", image_path.display());
        assert!(label_path.exists(), "augmented label missing: {}", label_path.display());
        assert!(fs::metadata(&image_path).unwrap().len() > 0, "augmented image must not be empty");
        assert!(!fs::read_to_string(&label_path).unwrap().is_empty(), "augmented label must not be empty");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_augmentation_rejects_source_folder() {
        let dir = temp_dir("guard");
        let _ = fs::remove_dir_all(&dir);
        let dataset = build_dataset(&dir);
        let out = dir.clone();

        let result = run_augmentation(dataset, all_ops_pipeline(), out.to_string_lossy().to_string());
        assert!(result.is_err(), "augmenting into the source folder must be rejected");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flip_and_rotate_update_bbox_and_zero_params_do_not_panic() {
        let mut anns = vec![UnifiedAnnotation {
            id: 0,
            image_id: 0,
            category_id: 0,
            bbox: BBox::new(10.0, 20.0, 30.0, 10.0),
            segmentation: None,
            obb: None,
            keypoints: None,
            area: 300.0,
            iscrowd: false,
            is_draft: false,
            confidence: None,
        }];
        flip_annotations_h(&mut anns, 100.0);
        assert!((anns[0].bbox.x - 60.0).abs() < 1e-4);
        flip_annotations_v(&mut anns, 80.0);
        assert!((anns[0].bbox.y - 50.0).abs() < 1e-4);

        rotate_annotations(&mut anns, 180.0, 100.0, 80.0);
        assert!((anns[0].bbox.x - 10.0).abs() < 1e-3);
        assert!((anns[0].bbox.y - 20.0).abs() < 1e-3);

        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(16, 16, Rgb([100, 100, 100])));
        let mut rng = StdRng::seed_from_u64(1);
        for (op_type, key, val) in [
            ("Rotate", "degrees", 0.0),
            ("Brightness", "factor", 1.0),
            ("Brightness", "factor", 0.7),
            ("Contrast", "factor", 1.0),
            ("Contrast", "factor", 0.7),
            ("Noise", "std", 0.0),
            ("Blur", "sigma", 0.0),
        ] {
            let mut params = HashMap::new();
            params.insert(key.to_string(), serde_json::json!(val));
            let op = AugmentOp {
                op_type: op_type.to_string(),
                params,
                probability: 1.0,
            };
            let _ = apply_augment_op(img.clone(), &mut anns, &op, &mut rng).unwrap();
        }
    }

    fn single_op(op_type: &str, key: &str, val: serde_json::Value, probability: f32) -> AugmentPipeline {
        let mut params = HashMap::new();
        params.insert(key.to_string(), val);
        AugmentPipeline {
            operations: vec![AugmentOp { op_type: op_type.to_string(), params, probability }],
            seed: Some(1),
        }
    }

    #[test]
    fn validate_rejects_out_of_range_and_non_numeric_params() {
        for (op_type, key, val) in [
            ("Rotate", "degrees", serde_json::json!(1e30)),
            ("Rotate", "degrees", serde_json::json!(-361.0)),
            ("Brightness", "factor", serde_json::json!(-0.5)),
            ("Brightness", "factor", serde_json::json!(1e300)),
            ("Contrast", "factor", serde_json::json!(11.0)),
            ("Noise", "std", serde_json::json!(-1.0)),
            ("Noise", "std", serde_json::json!(1e20)),
            ("Blur", "sigma", serde_json::json!(1e9)),
            ("Blur", "sigma", serde_json::json!("big")),
        ] {
            let p = single_op(op_type, key, val.clone(), 1.0);
            assert!(validate_augment_pipeline(&p).is_err(), "{op_type} {key}={val} must be rejected");
        }
        for prob in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
            let p = single_op("Flip", "horizontal", serde_json::json!(true), prob);
            assert!(validate_augment_pipeline(&p).is_err(), "probability {prob} must be rejected");
        }
        let unknown = single_op("Explode", "x", serde_json::json!(1), 1.0);
        assert!(validate_augment_pipeline(&unknown).is_err());

        let mut many = single_op("Flip", "horizontal", serde_json::json!(true), 1.0);
        many.operations = vec![many.operations[0].clone(); MAX_AUGMENT_OPS + 1];
        assert!(validate_augment_pipeline(&many).is_err());

        assert!(validate_augment_pipeline(&all_ops_pipeline()).is_ok());
        let null_param = single_op("Blur", "sigma", serde_json::Value::Null, 0.0);
        assert!(validate_augment_pipeline(&null_param).is_ok());
    }

    #[test]
    fn direct_paths_reject_bad_params_before_touching_files() {
        let dir = temp_dir("badparams");
        let _ = fs::remove_dir_all(&dir);
        let dataset = build_dataset(&dir);
        let image_path = dataset.images[0].source_path.clone();
        let bad = single_op("Noise", "std", serde_json::json!(1e300), 1.0);
        assert!(preview_augmentation(&image_path, bad.clone()).is_err());
        let out = dir.join("augout_bad");
        assert!(run_augmentation(dataset, bad, out.to_string_lossy().to_string()).is_err());
        assert!(!out.exists(), "no output folder may be created for a rejected pipeline");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_op_clamps_extreme_values_without_panicking() {
        // Bypasses the validator: apply_augment_op must still never panic on hostile params.
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(8, 8, Rgb([50, 50, 50])));
        let mut rng = StdRng::seed_from_u64(3);
        let mut anns = Vec::new();
        for (op_type, key, val) in [
            ("Rotate", "degrees", serde_json::json!(1e300)),
            ("Rotate", "degrees", serde_json::json!(-1e300)),
            ("Brightness", "factor", serde_json::json!(1e300)),
            ("Brightness", "factor", serde_json::json!(-1e300)),
            ("Contrast", "factor", serde_json::json!(1e300)),
            ("Noise", "std", serde_json::json!(1e300)),
            ("Noise", "std", serde_json::json!(-1e300)),
            ("Blur", "sigma", serde_json::json!(1e300)),
            ("Blur", "sigma", serde_json::json!("NaN")),
        ] {
            let p = single_op(op_type, key, val, 1.0);
            let out = apply_augment_op(img.clone(), &mut anns, &p.operations[0], &mut rng).unwrap();
            assert_eq!((out.width(), out.height()), (8, 8));
        }
    }
}


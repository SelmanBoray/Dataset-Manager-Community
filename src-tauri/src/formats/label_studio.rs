use crate::formats::unified::{
    infer_kpt_shape, infer_task_type, polygon_area, BBox, Category, DatasetInfo, Keypoint,
    UnifiedAnnotation, UnifiedDataset, UnifiedImage,
};
use crate::types::DetectedFormat;
use anyhow::Result;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct LSTask {
    data: LSData,
    #[serde(default)]
    annotations: Option<Vec<LSAnnotation>>,
    #[serde(default)]
    predictions: Option<Vec<LSAnnotation>>,
}

#[derive(Debug, Deserialize)]
struct LSData {
    image: String,
}

#[derive(Debug, Deserialize)]
struct LSAnnotation {
    #[serde(default)]
    result: Vec<LSResult>,
}

#[derive(Debug, Deserialize)]
struct LSResult {
    #[serde(rename = "type", default)]
    result_type: String,
    #[serde(default)]
    value: serde_json::Value,
    #[serde(default)]
    original_width: Option<u32>,
    #[serde(default)]
    original_height: Option<u32>,
}

#[derive(Debug, Deserialize, Default)]
struct LSRectValue {
    #[serde(default)]
    x: f32,
    #[serde(default)]
    y: f32,
    #[serde(default)]
    width: f32,
    #[serde(default)]
    height: f32,
    #[serde(default)]
    rotation: f32,
    #[serde(default)]
    rectanglelabels: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
struct LSPolygonValue {
    #[serde(default)]
    points: Vec<[f32; 2]>,
    #[serde(default)]
    polygonlabels: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
struct LSKeypointValue {
    #[serde(default)]
    x: f32,
    #[serde(default)]
    y: f32,
    #[serde(default)]
    keypointlabels: Vec<String>,
}

fn ensure_category(
    category_map: &mut HashMap<String, Category>,
    counter: &mut u64,
    label: &str,
) -> Category {
    category_map
        .entry(label.to_string())
        .or_insert_with(|| {
            let id = *counter;
            *counter += 1;
            Category {
                id,
                name: label.to_string(),
                supercategory: None,
                color: generate_color(id as usize),
                keypoint_names: None,
                skeleton: None,
            }
        })
        .clone()
}

/// Label Studio rotates rectangles around their top-left corner `(x, y)` clockwise by `rotation` degrees.
fn ls_rotated_rect_to_obb(bbox: BBox, rotation_deg: f32) -> [f32; 8] {
    let rad = rotation_deg.to_radians();
    let (sin, cos) = rad.sin_cos();
    let ox = bbox.x;
    let oy = bbox.y;
    let corners = [
        (0.0, 0.0),
        (bbox.width, 0.0),
        (bbox.width, bbox.height),
        (0.0, bbox.height),
    ];
    let mut out = [0.0f32; 8];
    for (i, (dx, dy)) in corners.iter().enumerate() {
        out[i * 2] = ox + dx * cos - dy * sin;
        out[i * 2 + 1] = oy + dx * sin + dy * cos;
    }
    out
}

pub fn parse_label_studio_dataset(
    root: &Path,
    json_file: &str,
    _emit_progress: bool,
) -> Result<UnifiedDataset> {
    let json_path = PathBuf::from(json_file);
    let content = std::fs::read_to_string(&json_path)?;
    let tasks: Vec<LSTask> = serde_json::from_str(&content)?;

    let mut category_map: HashMap<String, Category> = HashMap::new();
    let mut category_id_counter = 0u64;

    let mut images = Vec::new();
    let mut annotation_id = 0u64;

    for task in tasks {
        let image_url = &task.data.image;
        let (image_path, image_name) = resolve_image_path(root, &json_path, image_url);

        let (width, height) = if image_path.exists() {
            get_image_dimensions(&image_path).unwrap_or((1280, 720))
        } else {
            (1280, 720)
        };

        let mut annotations = Vec::new();
        let all_groups = task
            .annotations
            .into_iter()
            .flatten()
            .chain(task.predictions.into_iter().flatten());

        let mut loose_keypoints: Vec<(String, Keypoint)> = Vec::new();

        for ann in all_groups {
            for result in ann.result {
                let orig_w = result.original_width.filter(|&w| w > 0).unwrap_or(width);
                let orig_h = result.original_height.filter(|&h| h > 0).unwrap_or(height);

                match result.result_type.as_str() {
                    "rectanglelabels" => {
                        let Ok(rect) = serde_json::from_value::<LSRectValue>(result.value) else {
                            continue;
                        };
                        for label in &rect.rectanglelabels {
                            let category =
                                ensure_category(&mut category_map, &mut category_id_counter, label);
                            let raw_bbox = BBox::from_label_studio(
                                rect.x, rect.y, rect.width, rect.height, orig_w, orig_h,
                            );
                            let (bbox, obb, area) = if rect.rotation.abs() > 1e-3 {
                                let o = ls_rotated_rect_to_obb(raw_bbox, rect.rotation);
                                let pts = [(o[0], o[1]), (o[2], o[3]), (o[4], o[5]), (o[6], o[7])];
                                (BBox::from_points(&pts), Some(o), polygon_area(&o))
                            } else {
                                (raw_bbox, None, raw_bbox.width * raw_bbox.height)
                            };
                            annotations.push(UnifiedAnnotation {
                                id: annotation_id,
                                image_id: images.len() as u64,
                                category_id: category.id,
                                bbox,
                                segmentation: None,
                                obb,
                                keypoints: None,
                                area,
                                iscrowd: false,
                                is_draft: false,
                                confidence: None,
                            });
                            annotation_id += 1;
                        }
                    }
                    "polygonlabels" => {
                        let Ok(poly_val) = serde_json::from_value::<LSPolygonValue>(result.value)
                        else {
                            continue;
                        };
                        if poly_val.points.len() < 3 {
                            continue;
                        }
                        let mut flat = Vec::with_capacity(poly_val.points.len() * 2);
                        let mut pts = Vec::with_capacity(poly_val.points.len());
                        for [px, py] in &poly_val.points {
                            let x = (px / 100.0) * orig_w as f32;
                            let y = (py / 100.0) * orig_h as f32;
                            flat.push(x);
                            flat.push(y);
                            pts.push((x, y));
                        }
                        let bbox = BBox::from_points(&pts);
                        let area = polygon_area(&flat);
                        for label in &poly_val.polygonlabels {
                            let category =
                                ensure_category(&mut category_map, &mut category_id_counter, label);
                            annotations.push(UnifiedAnnotation {
                                id: annotation_id,
                                image_id: images.len() as u64,
                                category_id: category.id,
                                bbox,
                                segmentation: Some(vec![flat.clone()]),
                                obb: None,
                                keypoints: None,
                                area,
                                iscrowd: false,
                                is_draft: false,
                                confidence: None,
                            });
                            annotation_id += 1;
                        }
                    }
                    "keypointlabels" => {
                        let Ok(kp_val) = serde_json::from_value::<LSKeypointValue>(result.value)
                        else {
                            continue;
                        };
                        let kp = Keypoint {
                            x: (kp_val.x / 100.0) * orig_w as f32,
                            y: (kp_val.y / 100.0) * orig_h as f32,
                            visibility: 2,
                        };
                        for label in &kp_val.keypointlabels {
                            loose_keypoints.push((label.clone(), kp));
                        }
                    }
                    _ => {}
                }
            }
        }

        if !loose_keypoints.is_empty() {
            // Attach keypoints to the containing bounding box if present, else group as a pose annotation.
            let mut unassigned = Vec::new();
            for (label, kp) in loose_keypoints {
                let mut attached = false;
                for ann in &mut annotations {
                    let b = ann.bbox;
                    if kp.x >= b.x && kp.x <= b.x + b.width && kp.y >= b.y && kp.y <= b.y + b.height
                    {
                        ann.keypoints.get_or_insert_with(Vec::new).push(kp);
                        attached = true;
                        break;
                    }
                }
                if !attached {
                    unassigned.push((label, kp));
                }
            }
            if !unassigned.is_empty() {
                let first_label = unassigned[0].0.clone();
                let category =
                    ensure_category(&mut category_map, &mut category_id_counter, &first_label);
                let pts: Vec<(f32, f32)> = unassigned.iter().map(|(_, k)| (k.x, k.y)).collect();
                let bbox = BBox::from_points(&pts);
                let kps: Vec<Keypoint> = unassigned.into_iter().map(|(_, k)| k).collect();
                annotations.push(UnifiedAnnotation {
                    id: annotation_id,
                    image_id: images.len() as u64,
                    is_draft: false,
                    confidence: None,
                    category_id: category.id,
                    bbox,
                    segmentation: None,
                    obb: None,
                    keypoints: Some(kps),
                    area: (bbox.width * bbox.height).max(0.0),
                    iscrowd: false,
                });
                annotation_id += 1;
            }
        }

        images.push(UnifiedImage {
            id: images.len() as u64,
            file_name: image_name,
            width,
            height,
            annotations,
            source_format: DetectedFormat::LabelStudio {
                json_file: json_file.to_string(),
            },
            source_path: image_path.to_string_lossy().to_string(),
        });
    }

    let mut categories: Vec<Category> = category_map.into_values().collect();
    categories.sort_by_key(|c| c.id);

    let task_type = infer_task_type(&images);
    let kpt_shape = infer_kpt_shape(&images);

    Ok(UnifiedDataset {
        info: DatasetInfo {
            task_type,
            kpt_shape,
            ..DatasetInfo::default()
        },
        images,
        categories,
    })
}

fn resolve_image_path(root: &Path, json_path: &Path, image_url: &str) -> (PathBuf, String) {
    if let Some(idx) = image_url.find("local-files/?d=") {
        let raw_param = &image_url[idx + "local-files/?d=".len()..];
        let decoded = urlencoding::decode(raw_param).unwrap_or_else(|_| raw_param.into());
        let candidate = PathBuf::from(decoded.as_ref());
        if candidate.exists() {
            let fname = candidate
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| decoded.to_string());
            return (candidate, fname);
        }
        let rel = root.join(decoded.as_ref());
        if rel.exists() {
            let fname = rel
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| decoded.to_string());
            return (rel, fname);
        }
    }

    if let Some(path_str) = image_url.strip_prefix("local-files://") {
        let decoded = urlencoding::decode(path_str).unwrap_or_else(|_| path_str.into());
        let path = PathBuf::from(decoded.as_ref());
        if path.exists() {
            let fname = path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| decoded.to_string());
            return (path, fname);
        }
    }

    if image_url.starts_with("data:") {
        return (PathBuf::new(), "data_uri".to_string());
    }

    if let Some(parent) = json_path.parent() {
        let relative_path = parent.join(image_url);
        if relative_path.exists() {
            let fname = relative_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| image_url.to_string());
            return (relative_path, fname);
        }
    }

    let root_relative = root.join(image_url);
    if root_relative.exists() {
        let fname = root_relative
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| image_url.to_string());
        return (root_relative, fname);
    }

    let images_dir = root.join("images").join(image_url);
    if images_dir.exists() {
        let fname = images_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| image_url.to_string());
        return (images_dir, fname);
    }

    (PathBuf::new(), image_url.to_string())
}

fn get_image_dimensions(path: &Path) -> Result<(u32, u32)> {
    let reader = image::io::Reader::open(path)?.with_guessed_format()?;
    let dimensions = reader.into_dimensions()?;
    Ok((dimensions.0, dimensions.1))
}

fn generate_color(index: usize) -> String {
    let colors = [
        "#3B82F6", "#EF4444", "#10B981", "#F59E0B", "#8B5CF6",
        "#EC4899", "#06B6D4", "#84CC16", "#F97316", "#6366F1",
    ];
    colors[index % colors.len()].to_string()
}

pub fn export_label_studio(dataset: UnifiedDataset, config: crate::types::LSExportConfig) -> Result<String> {
    use chrono::Utc;
    use std::fs;
    use uuid::Uuid;

    let target_dir = match config
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(dir) => PathBuf::from(dir),
        None => {
            let base = dataset.info.path.trim();
            if base.is_empty() {
                std::env::current_dir()?.join("exports")
            } else {
                Path::new(base).join("exports")
            }
        }
    };
    fs::create_dir_all(&target_dir)?;

    let timestamp = Utc::now().format("%Y%m%d_%H%M%S").to_string();
    let output_file = target_dir.join(format!("label_studio_{}.json", timestamp));

    let mut tasks = Vec::new();

    for image in &dataset.images {
        let image_ref = if config.image_source == "filename" {
            image.file_name.clone()
        } else {
            let encoded = urlencoding::encode(&image.source_path);
            format!("/data/local-files/?d={}", encoded)
        };

        let mut task = serde_json::json!({
            "data": {
                "image": image_ref
            }
        });

        let mut results = Vec::new();
        for ann in &image.annotations {
            if let Some(category) = dataset.categories.iter().find(|c| c.id == ann.category_id) {
                let iw = image.width.max(1) as f32;
                let ih = image.height.max(1) as f32;
                if let Some(obb) = &ann.obb {
                    let points: Vec<[f32; 2]> = (0..4)
                        .map(|i| [(obb[i * 2] / iw) * 100.0, (obb[i * 2 + 1] / ih) * 100.0])
                        .collect();
                    results.push(serde_json::json!({
                        "id": Uuid::new_v4().to_string(),
                        "type": "polygonlabels",
                        "value": {
                            "points": points,
                            "closed": true,
                            "polygonlabels": [category.name]
                        },
                        "to_name": config.to_name,
                        "from_name": config.from_name,
                        "image_rotation": 0,
                        "original_width": image.width,
                        "original_height": image.height
                    }));
                } else if let Some(polys) = &ann.segmentation {
                    for poly in polys {
                        if poly.len() < 6 { continue; }
                        let points: Vec<[f32; 2]> = poly
                            .chunks_exact(2)
                            .map(|c| [(c[0] / iw) * 100.0, (c[1] / ih) * 100.0])
                            .collect();
                        results.push(serde_json::json!({
                            "id": Uuid::new_v4().to_string(),
                            "type": "polygonlabels",
                            "value": {
                                "points": points,
                                "closed": true,
                                "polygonlabels": [category.name]
                            },
                            "to_name": config.to_name,
                            "from_name": config.from_name,
                            "image_rotation": 0,
                            "original_width": image.width,
                            "original_height": image.height
                        }));
                    }
                } else {
                    let (x, y, w, h) = ann.bbox.to_label_studio(image.width.max(1), image.height.max(1));
                    results.push(serde_json::json!({
                        "id": Uuid::new_v4().to_string(),
                        "type": "rectanglelabels",
                        "value": {
                            "x": x,
                            "y": y,
                            "width": w,
                            "height": h,
                            "rotation": 0,
                            "rectanglelabels": [category.name]
                        },
                        "to_name": config.to_name,
                        "from_name": config.from_name,
                        "image_rotation": 0,
                        "original_width": image.width,
                        "original_height": image.height
                    }));
                }
                if let Some(kps) = &ann.keypoints {
                    for (kidx, kp) in kps.iter().enumerate() {
                        if kp.visibility == 0 { continue; }
                        let kp_name = category
                            .keypoint_names
                            .as_ref()
                            .and_then(|names| names.get(kidx))
                            .cloned()
                            .unwrap_or_else(|| format!("{}_kp_{}", category.name, kidx));
                        results.push(serde_json::json!({
                            "id": Uuid::new_v4().to_string(),
                            "type": "keypointlabels",
                            "value": {
                                "x": (kp.x / iw) * 100.0,
                                "y": (kp.y / ih) * 100.0,
                                "width": 0.5,
                                "keypointlabels": [kp_name]
                            },
                            "to_name": config.to_name,
                            "from_name": config.from_name,
                            "image_rotation": 0,
                            "original_width": image.width,
                            "original_height": image.height
                        }));
                    }
                }
            }
        }

        let fmt = config.output_format.as_str();
        if fmt == "Predictions" {
            task["predictions"] = serde_json::json!([{
                "result": results
            }]);
        } else if fmt == "Both" {
            task["annotations"] = serde_json::json!([{
                "result": results.clone(),
                "ground_truth": false
            }]);
            task["predictions"] = serde_json::json!([{
                "result": results
            }]);
        } else {
            task["annotations"] = serde_json::json!([{
                "result": results,
                "ground_truth": false
            }]);
        }

        tasks.push(task);
    }

    fs::write(&output_file, serde_json::to_string_pretty(&tasks)?)?;

    Ok(output_file.to_string_lossy().to_string())
}

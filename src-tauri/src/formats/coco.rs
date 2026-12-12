use crate::formats::unified::{
    infer_kpt_shape, infer_task_type, polygon_area, BBox, Category, DatasetInfo, Keypoint,
    UnifiedAnnotation, UnifiedDataset, UnifiedImage,
};
use crate::types::DetectedFormat;
use anyhow::Result;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};

fn deserialize_iscrowd<'de, D>(deserializer: D) -> std::result::Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Bool(b) => Ok(b),
        serde_json::Value::Number(n) => Ok(n.as_i64().unwrap_or(0) != 0),
        _ => Ok(false),
    }
}

fn deserialize_segmentation<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<Vec<f32>>>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<serde_json::Value>::deserialize(deserializer)?;
    let Some(val) = opt else {
        return Ok(None);
    };
    if let Some(arr) = val.as_array() {
        let mut polys = Vec::new();
        for poly in arr {
            if let Some(coords) = poly.as_array() {
                let pts: Vec<f32> = coords
                    .iter()
                    .filter_map(|v| v.as_f64().map(|n| n as f32))
                    .collect();
                if pts.len() >= 6 {
                    polys.push(pts);
                }
            }
        }
        if !polys.is_empty() {
            return Ok(Some(polys));
        }
    }
    Ok(None)
}

#[derive(Debug, Deserialize)]
struct CocoDataset {
    #[serde(default)]
    images: Vec<CocoImage>,
    #[serde(default)]
    annotations: Vec<CocoAnnotation>,
    #[serde(default)]
    categories: Vec<CocoCategory>,
}

#[derive(Debug, Deserialize)]
struct CocoImage {
    id: u64,
    file_name: String,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
}

#[derive(Debug, Deserialize)]
struct CocoAnnotation {
    id: u64,
    image_id: u64,
    category_id: u64,
    #[serde(default)]
    bbox: [f32; 4],
    #[serde(default, deserialize_with = "deserialize_segmentation")]
    segmentation: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    keypoints: Option<Vec<f32>>,
    #[serde(default)]
    obb: Option<[f32; 8]>,
    #[serde(default)]
    area: f32,
    #[serde(default, deserialize_with = "deserialize_iscrowd")]
    iscrowd: bool,
}

#[derive(Debug, Deserialize)]
struct CocoCategory {
    id: u64,
    name: String,
    #[serde(default)]
    supercategory: Option<String>,
    #[serde(default)]
    keypoints: Option<Vec<String>>,
    #[serde(default)]
    skeleton: Option<Vec<[u32; 2]>>,
}

pub fn parse_coco_dataset(
    root: &Path,
    annotation_file: &str,
    _emit_progress: bool,
) -> Result<UnifiedDataset> {
    let annotation_path = PathBuf::from(annotation_file);
    let file = std::fs::File::open(&annotation_path)?;
    let reader = BufReader::new(file);
    let coco: CocoDataset = serde_json::from_reader(reader)?;

    let images_dir = find_images_dir(root, &annotation_path);

    let mut category_map: HashMap<u64, Category> = HashMap::new();
    for cat in &coco.categories {
        category_map.insert(
            cat.id,
            Category {
                id: cat.id,
                name: cat.name.clone(),
                supercategory: cat.supercategory.clone(),
                color: generate_color(cat.id as usize),
                keypoint_names: cat.keypoints.clone(),
                skeleton: cat.skeleton.clone(),
            },
        );
    }

    let mut image_map: HashMap<u64, UnifiedImage> = HashMap::new();
    for img in &coco.images {
        let mut image_path = images_dir.join(&img.file_name);
        if !image_path.exists() {
            if let Some(parent) = annotation_path.parent() {
                let alt = parent.join(&img.file_name);
                if alt.exists() {
                    image_path = alt;
                }
            }
        }
        let (width, height) = if img.width > 0 && img.height > 0 {
            (img.width, img.height)
        } else if image_path.exists() {
            get_image_dimensions(&image_path).unwrap_or((img.width, img.height))
        } else {
            (img.width, img.height)
        };

        image_map.insert(
            img.id,
            UnifiedImage {
                id: img.id,
                file_name: img.file_name.clone(),
                width,
                height,
                annotations: Vec::new(),
                source_format: DetectedFormat::COCO {
                    annotation_file: annotation_file.to_string(),
                },
                source_path: image_path.to_string_lossy().to_string(),
            },
        );
    }

    for ann in &coco.annotations {
        if let Some(image) = image_map.get_mut(&ann.image_id) {
            let keypoints = ann.keypoints.as_ref().and_then(|vals| {
                if vals.len() >= 3 && vals.len() % 3 == 0 {
                    let kps: Vec<Keypoint> = vals
                        .chunks_exact(3)
                        .map(|c| Keypoint {
                            x: c[0],
                            y: c[1],
                            visibility: c[2].round().clamp(0.0, 2.0) as u8,
                        })
                        .collect();
                    if kps.is_empty() { None } else { Some(kps) }
                } else {
                    None
                }
            });

            let bbox = if ann.bbox[2] > 0.0 || ann.bbox[3] > 0.0 {
                BBox::from_coco(ann.bbox)
            } else if let Some(o) = ann.obb {
                BBox::from_points(&[(o[0], o[1]), (o[2], o[3]), (o[4], o[5]), (o[6], o[7])])
            } else if let Some(polys) = &ann.segmentation {
                let pts: Vec<(f32, f32)> = polys
                    .iter()
                    .flat_map(|p| p.chunks_exact(2).map(|c| (c[0], c[1])))
                    .collect();
                BBox::from_points(&pts)
            } else {
                BBox::from_coco(ann.bbox)
            };

            let area = if ann.area > 0.0 {
                ann.area
            } else if let Some(polys) = &ann.segmentation {
                polys.iter().map(|p| polygon_area(p)).sum()
            } else {
                (bbox.width * bbox.height).max(0.0)
            };

            image.annotations.push(UnifiedAnnotation {
                id: ann.id,
                image_id: ann.image_id,
                category_id: ann.category_id,
                bbox,
                segmentation: ann.segmentation.clone(),
                obb: ann.obb,
                keypoints,
                area,
                iscrowd: ann.iscrowd,
                is_draft: false,
                confidence: None,
            });
        }
    }

    let mut images: Vec<UnifiedImage> = image_map.into_values().collect();
    images.sort_by_key(|i| i.id);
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

#[derive(Debug, Serialize)]
struct CocoDatasetOut {
    images: Vec<CocoImageOut>,
    annotations: Vec<CocoAnnotationOut>,
    categories: Vec<CocoCategoryOut>,
}

#[derive(Debug, Serialize)]
struct CocoImageOut {
    id: u64,
    file_name: String,
    width: u32,
    height: u32,
}

#[derive(Debug, Serialize)]
struct CocoAnnotationOut {
    id: u64,
    image_id: u64,
    category_id: u64,
    bbox: [f32; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    segmentation: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keypoints: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_keypoints: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    obb: Option<[f32; 8]>,
    area: f32,
    iscrowd: u8,
}

#[derive(Debug, Serialize)]
struct CocoCategoryOut {
    id: u64,
    name: String,
    supercategory: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keypoints: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skeleton: Option<Vec<[u32; 2]>>,
}

pub fn write_coco_dataset(dataset: &UnifiedDataset, output_dir: &Path) -> Result<()> {
    let images_dir = output_dir.join("images");
    let annotations_dir = output_dir.join("annotations");
    fs::create_dir_all(&images_dir)?;
    fs::create_dir_all(&annotations_dir)?;

    let mut coco_images = Vec::new();
    let mut coco_annotations = Vec::new();
    let mut annotation_id = 1u64;

    for image in &dataset.images {
        let dst_name = unique_coco_name(&images_dir, &image.file_name);
        let clean_src = image.source_path.strip_prefix("file://").unwrap_or(&image.source_path);
        let src_path = Path::new(clean_src);
        if src_path.exists() {
            let dst_path = images_dir.join(&dst_name);
            fs::copy(src_path, &dst_path)?;
        }

        coco_images.push(CocoImageOut {
            id: image.id,
            file_name: dst_name,
            width: image.width,
            height: image.height,
        });

        for ann in &image.annotations {
            let (keypoints_flat, num_keypoints) = if let Some(kps) = &ann.keypoints {
                let mut flat = Vec::with_capacity(kps.len() * 3);
                let mut visible = 0usize;
                for kp in kps {
                    flat.push(kp.x);
                    flat.push(kp.y);
                    flat.push(kp.visibility as f32);
                    if kp.visibility > 0 {
                        visible += 1;
                    }
                }
                (Some(flat), Some(visible))
            } else {
                (None, None)
            };

            let segmentation = ann
                .segmentation
                .clone()
                .or_else(|| ann.obb.map(|o| vec![o.to_vec()]));

            coco_annotations.push(CocoAnnotationOut {
                id: annotation_id,
                image_id: image.id,
                category_id: ann.category_id,
                bbox: ann.bbox.to_coco(),
                segmentation,
                keypoints: keypoints_flat,
                num_keypoints,
                obb: ann.obb,
                area: ann.area,
                iscrowd: if ann.iscrowd { 1 } else { 0 },
            });
            annotation_id += 1;
        }
    }

    let coco_categories: Vec<CocoCategoryOut> = dataset
        .categories
        .iter()
        .map(|c| CocoCategoryOut {
            id: c.id,
            name: c.name.clone(),
            supercategory: c.supercategory.clone(),
            keypoints: c.keypoint_names.clone(),
            skeleton: c.skeleton.clone(),
        })
        .collect();

    let coco = CocoDatasetOut {
        images: coco_images,
        annotations: coco_annotations,
        categories: coco_categories,
    };

    fs::write(
        annotations_dir.join("instances.json"),
        serde_json::to_string_pretty(&coco)?,
    )?;

    Ok(())
}

fn unique_coco_name(dir: &Path, file_name: &str) -> String {
    let base_name = Path::new(file_name)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "image.jpg".to_string());
    if !dir.join(&base_name).exists() {
        return base_name;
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
        let candidate = format!("{}_{}{}", stem, counter, ext);
        if !dir.join(&candidate).exists() {
            return candidate;
        }
        counter += 1;
    }
}

fn find_images_dir(root: &Path, annotation_path: &Path) -> PathBuf {
    let mut candidates = vec![
        annotation_path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| root.to_path_buf()),
        root.join("images"),
        root.join("JPEGImages"),
        root.to_path_buf(),
    ];
    if let Some(parent) = annotation_path.parent() {
        candidates.insert(1, parent.join("images"));
        if let Some(grand) = parent.parent() {
            candidates.insert(2, grand.join("images"));
        }
    }

    for candidate in &candidates {
        if candidate.is_dir() && dir_has_images(candidate) {
            return candidate.clone();
        }
    }
    for candidate in &candidates {
        if candidate.is_dir() {
            return candidate.clone();
        }
    }
    root.to_path_buf()
}

fn dir_has_images(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if let Some(ext) = entry.path().extension().and_then(|s| s.to_str()) {
            if matches!(
                ext.to_ascii_lowercase().as_str(),
                "jpg" | "jpeg" | "png" | "bmp" | "webp" | "tif" | "tiff"
            ) {
                return true;
            }
        }
    }
    false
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::TaskType;

    #[test]
    fn coco_parses_integer_iscrowd_and_pose_keypoints_roundtrip() {
        let dir = std::env::temp_dir().join(format!("dm_coco_pose_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("images")).unwrap();
        let img = image::RgbImage::from_pixel(100, 100, image::Rgb([10, 20, 30]));
        img.save(dir.join("images").join("p.jpg")).unwrap();

        let raw = r#"{
            "images": [{"id": 1, "file_name": "p.jpg", "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "person", "keypoints": ["nose", "eye"], "skeleton": [[1, 2]]}],
            "annotations": [{
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 40, 60],
                "keypoints": [25, 20, 2, 30, 18, 1],
                "area": 2400,
                "iscrowd": 0
            }]
        }"#;
        let ann_file = dir.join("_annotations.coco.json");
        fs::write(&ann_file, raw).unwrap();

        let parsed = parse_coco_dataset(&dir, &ann_file.to_string_lossy(), false).unwrap();
        assert_eq!(parsed.info.task_type, TaskType::Pose);
        assert_eq!(parsed.categories[0].skeleton.as_ref().unwrap().len(), 1);
        assert_eq!(parsed.images[0].annotations[0].keypoints.as_ref().unwrap().len(), 2);

        let out = dir.join("out");
        write_coco_dataset(&parsed, &out).unwrap();
        let reparsed = parse_coco_dataset(
            &out,
            &out.join("annotations").join("instances.json").to_string_lossy(),
            false,
        )
        .unwrap();
        assert_eq!(reparsed.info.task_type, TaskType::Pose);
        assert_eq!(reparsed.images[0].annotations[0].keypoints.as_ref().unwrap().len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }
}

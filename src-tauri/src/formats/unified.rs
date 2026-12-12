use crate::types::DetectedFormat;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TaskType {
    #[default]
    Detection,
    Segmentation,
    Obb,
    Pose,
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub visibility: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedDataset {
    pub info: DatasetInfo,
    pub images: Vec<UnifiedImage>,
    pub categories: Vec<Category>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DatasetInfo {
    pub name: String,
    pub path: String,
    pub total_images: usize,
    pub total_annotations: usize,
    pub class_distribution: HashMap<String, usize>,
    #[serde(default)]
    pub task_type: TaskType,
    #[serde(default)]
    pub kpt_shape: Option<[usize; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedImage {
    pub id: u64,
    pub file_name: String,
    pub width: u32,
    pub height: u32,
    pub annotations: Vec<UnifiedAnnotation>,
    pub source_format: DetectedFormat,
    pub source_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedAnnotation {
    pub id: u64,
    pub image_id: u64,
    pub category_id: u64,
    pub bbox: BBox,
    pub segmentation: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    pub obb: Option<[f32; 8]>,
    #[serde(default)]
    pub keypoints: Option<Vec<Keypoint>>,
    pub area: f32,
    pub iscrowd: bool,
    #[serde(default)]
    pub is_draft: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Copy)]
pub struct BBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Category {
    pub id: u64,
    pub name: String,
    pub supercategory: Option<String>,
    pub color: String,
    #[serde(default)]
    pub keypoint_names: Option<Vec<String>>,
    #[serde(default)]
    pub skeleton: Option<Vec<[u32; 2]>>,
}

impl BBox {
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self { x, y, width, height }
    }

    pub fn from_points(pts: &[(f32, f32)]) -> Self {
        if pts.is_empty() {
            return Self::new(0.0, 0.0, 0.0, 0.0);
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in pts {
            if x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
        if !min_x.is_finite() || !min_y.is_finite() {
            return Self::new(0.0, 0.0, 0.0, 0.0);
        }
        Self {
            x: min_x,
            y: min_y,
            width: (max_x - min_x).max(0.0),
            height: (max_y - min_y).max(0.0),
        }
    }

    pub fn from_yolo(_class_id: u64, x_center: f32, y_center: f32, w: f32, h: f32, img_w: u32, img_h: u32) -> Self {
        let x = (x_center - w / 2.0) * img_w as f32;
        let y = (y_center - h / 2.0) * img_h as f32;
        let width = w * img_w as f32;
        let height = h * img_h as f32;
        Self { x, y, width, height }
    }

    pub fn to_yolo(&self, img_w: u32, img_h: u32) -> (f32, f32, f32, f32) {
        let iw = (img_w.max(1)) as f32;
        let ih = (img_h.max(1)) as f32;
        let x_center = (self.x + self.width / 2.0) / iw;
        let y_center = (self.y + self.height / 2.0) / ih;
        let w = self.width / iw;
        let h = self.height / ih;
        (x_center, y_center, w, h)
    }

    pub fn to_voc(&self) -> (f32, f32, f32, f32) {
        (self.x, self.y, self.x + self.width, self.y + self.height)
    }

    pub fn to_coco(&self) -> [f32; 4] {
        [self.x, self.y, self.width, self.height]
    }

    pub fn to_label_studio(&self, img_w: u32, img_h: u32) -> (f32, f32, f32, f32) {
        let iw = (img_w.max(1)) as f32;
        let ih = (img_h.max(1)) as f32;
        let x = (self.x / iw) * 100.0;
        let y = (self.y / ih) * 100.0;
        let w = (self.width / iw) * 100.0;
        let h = (self.height / ih) * 100.0;
        (x, y, w, h)
    }

    pub fn from_voc(xmin: f32, ymin: f32, xmax: f32, ymax: f32) -> Self {
        Self { x: xmin, y: ymin, width: xmax - xmin, height: ymax - ymin }
    }

    pub fn from_coco(bbox: [f32; 4]) -> Self {
        Self { x: bbox[0], y: bbox[1], width: bbox[2], height: bbox[3] }
    }

    pub fn from_label_studio(x: f32, y: f32, width: f32, height: f32, img_w: u32, img_h: u32) -> Self {
        let bx = (x / 100.0) * img_w as f32;
        let by = (y / 100.0) * img_h as f32;
        let bw = (width / 100.0) * img_w as f32;
        let bh = (height / 100.0) * img_h as f32;
        Self { x: bx, y: by, width: bw, height: bh }
    }
}

/// Computes polygon area using the Shoelace formula on flat `[x1, y1, x2, y2, ...]` coordinates.
pub fn polygon_area(coords: &[f32]) -> f32 {
    let n = coords.len() / 2;
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let j = (i + 1) % n;
        let x1 = coords[i * 2];
        let y1 = coords[i * 2 + 1];
        let x2 = coords[j * 2];
        let y2 = coords[j * 2 + 1];
        sum += x1 * y2 - x2 * y1;
    }
    (sum * 0.5).abs()
}

pub fn infer_task_type(images: &[UnifiedImage]) -> TaskType {
    let mut has_det = false;
    let mut has_seg = false;
    let mut has_obb = false;
    let mut has_pose = false;

    for img in images {
        for ann in &img.annotations {
            let is_pose = ann.keypoints.as_ref().map(|k| !k.is_empty()).unwrap_or(false);
            let is_obb = ann.obb.is_some();
            let is_seg = ann
                .segmentation
                .as_ref()
                .map(|polys| polys.iter().any(|p| p.len() >= 6))
                .unwrap_or(false);

            if is_pose {
                has_pose = true;
            } else if is_obb {
                has_obb = true;
            } else if is_seg {
                has_seg = true;
            } else {
                has_det = true;
            }
        }
    }

    let kinds = [has_det, has_seg, has_obb, has_pose].into_iter().filter(|&b| b).count();
    match (kinds, has_det, has_seg, has_obb, has_pose) {
        (0, _, _, _, _) => TaskType::Detection,
        (1, true, _, _, _) => TaskType::Detection,
        (1, _, true, _, _) => TaskType::Segmentation,
        (1, _, _, true, _) => TaskType::Obb,
        (1, _, _, _, true) => TaskType::Pose,
        _ => TaskType::Mixed,
    }
}

pub fn infer_kpt_shape(images: &[UnifiedImage]) -> Option<[usize; 2]> {
    let mut max_kpts = 0usize;
    for img in images {
        for ann in &img.annotations {
            if let Some(kpts) = &ann.keypoints {
                if kpts.len() > max_kpts {
                    max_kpts = kpts.len();
                }
            }
        }
    }
    if max_kpts > 0 {
        Some([max_kpts, 3])
    } else {
        None
    }
}

/// Formats a single annotation line in the appropriate Ultralytics YOLO format:
/// - Pose: `cls cx cy w h x1 y1 v1 ...`
/// - OBB:  `cls x1 y1 x2 y2 x3 y3 x4 y4`
/// - Seg:  `cls x1 y1 x2 y2 ...`
/// - Det:  `cls cx cy w h`
pub fn format_yolo_annotation_line(
    ann: &UnifiedAnnotation,
    class_idx: usize,
    img_w: u32,
    img_h: u32,
) -> String {
    let iw = (img_w.max(1)) as f32;
    let ih = (img_h.max(1)) as f32;

    if let Some(kpts) = &ann.keypoints {
        if !kpts.is_empty() {
            let (cx, cy, w, h) = ann.bbox.to_yolo(img_w, img_h);
            let mut line = format!("{} {:.6} {:.6} {:.6} {:.6}", class_idx, cx, cy, w, h);
            for kp in kpts {
                line.push_str(&format!(" {:.6} {:.6} {}", kp.x / iw, kp.y / ih, kp.visibility));
            }
            return line;
        }
    }

    if let Some(obb) = &ann.obb {
        let mut line = format!("{}", class_idx);
        for i in 0..4 {
            let nx = obb[i * 2] / iw;
            let ny = obb[i * 2 + 1] / ih;
            line.push_str(&format!(" {:.6} {:.6}", nx, ny));
        }
        return line;
    }

    if let Some(polys) = &ann.segmentation {
        if let Some(poly) = polys.iter().find(|p| p.len() >= 6) {
            let mut line = format!("{}", class_idx);
            for pair in poly.chunks_exact(2) {
                line.push_str(&format!(" {:.6} {:.6}", pair[0] / iw, pair[1] / ih));
            }
            return line;
        }
    }

    let (x_center, y_center, w, h) = ann.bbox.to_yolo(img_w, img_h);
    format!("{} {:.6} {:.6} {:.6} {:.6}", class_idx, x_center, y_center, w, h)
}

/// Generates an Ultralytics-compatible `data.yaml` string.
pub fn format_ultralytics_yaml(
    root: &Path,
    train_rel: &str,
    val_rel: &str,
    test_rel: Option<&str>,
    class_names: &[String],
    kpt_shape: Option<[usize; 2]>,
    task_type: TaskType,
) -> String {
    let mut lines = Vec::new();
    let norm_root = root.to_string_lossy().replace('\\', "/");
    lines.push(format!("path: {}", norm_root));
    lines.push(format!("train: {}", train_rel));
    lines.push(format!("val: {}", val_rel));
    if let Some(test) = test_rel {
        lines.push(format!("test: {}", test));
    }
    match task_type {
        TaskType::Segmentation => lines.push("task: segment".to_string()),
        TaskType::Obb => lines.push("task: obb".to_string()),
        TaskType::Pose => lines.push("task: pose".to_string()),
        _ => {}
    }
    if let Some([n, d]) = kpt_shape {
        lines.push(format!("kpt_shape: [{}, {}]", n, d));
    }
    lines.push(format!("nc: {}", class_names.len()));
    lines.push(String::new());
    lines.push("names:".to_string());
    for (i, name) in class_names.iter().enumerate() {
        lines.push(format!("  {}: {}", i, name));
    }
    lines.push(String::new());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbox_from_points_and_polygon_area_work() {
        let pts = [(10.0, 20.0), (50.0, 20.0), (50.0, 60.0), (10.0, 60.0)];
        let bbox = BBox::from_points(&pts);
        assert!((bbox.x - 10.0).abs() < 1e-4);
        assert!((bbox.y - 20.0).abs() < 1e-4);
        assert!((bbox.width - 40.0).abs() < 1e-4);
        assert!((bbox.height - 40.0).abs() < 1e-4);

        let area = polygon_area(&[10.0, 20.0, 50.0, 20.0, 50.0, 60.0, 10.0, 60.0]);
        assert!((area - 1600.0).abs() < 1e-2);
    }

    #[test]
    fn format_yolo_line_supports_all_task_types() {
        let pose_ann = UnifiedAnnotation {
            id: 0,
            image_id: 0,
            category_id: 0,
            bbox: BBox::new(20.0, 20.0, 40.0, 40.0),
            segmentation: None,
            obb: None,
            keypoints: Some(vec![
                Keypoint { x: 30.0, y: 30.0, visibility: 2 },
                Keypoint { x: 50.0, y: 50.0, visibility: 1 },
            ]),
            area: 1600.0,
            iscrowd: false,
            is_draft: false,
            confidence: None,
        };
        let line = format_yolo_annotation_line(&pose_ann, 0, 100, 100);
        let tokens: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(tokens.len(), 5 + 2 * 3);
        assert_eq!(tokens[7], "2");
        assert_eq!(tokens[10], "1");

        let obb_ann = UnifiedAnnotation {
            obb: Some([10.0, 10.0, 50.0, 10.0, 50.0, 50.0, 10.0, 50.0]),
            keypoints: None,
            ..pose_ann.clone()
        };
        let obb_line = format_yolo_annotation_line(&obb_ann, 1, 100, 100);
        assert_eq!(obb_line.split_whitespace().count(), 9);

        let seg_ann = UnifiedAnnotation {
            segmentation: Some(vec![vec![10.0, 10.0, 50.0, 10.0, 50.0, 50.0]]),
            obb: None,
            keypoints: None,
            ..pose_ann
        };
        let seg_line = format_yolo_annotation_line(&seg_ann, 2, 100, 100);
        assert_eq!(seg_line.split_whitespace().count(), 7);
    }

    #[test]
    fn infer_task_type_classifies_single_and_mixed() {
        let mk_img = |ann: UnifiedAnnotation| UnifiedImage {
            id: 0,
            file_name: "a.jpg".to_string(),
            width: 100,
            height: 100,
            annotations: vec![ann],
            source_format: DetectedFormat::Unknown,
            source_path: String::new(),
        };
        let base = UnifiedAnnotation {
            id: 0,
            image_id: 0,
            category_id: 0,
            bbox: BBox::new(0.0, 0.0, 10.0, 10.0),
            segmentation: None,
            obb: None,
            keypoints: None,
            area: 100.0,
            iscrowd: false,
            is_draft: false,
            confidence: None,
        };
        assert_eq!(infer_task_type(&[mk_img(base.clone())]), TaskType::Detection);
        let seg = UnifiedAnnotation {
            segmentation: Some(vec![vec![0.0, 0.0, 10.0, 0.0, 10.0, 10.0]]),
            ..base.clone()
        };
        assert_eq!(infer_task_type(&[mk_img(seg.clone())]), TaskType::Segmentation);
        assert_eq!(infer_task_type(&[mk_img(base), mk_img(seg)]), TaskType::Mixed);
    }
}

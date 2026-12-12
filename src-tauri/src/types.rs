use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(tag = "type")]
pub enum DetectedFormat {
    YOLO {
        #[serde(default)]
        classes_file: Option<String>,
    },
    COCO {
        #[serde(default)]
        annotation_file: String,
    },
    VOC {
        #[serde(default)]
        annotations_dir: String,
    },
    LabelStudio {
        #[serde(default)]
        json_file: String,
    },
    TFRecord {
        #[serde(default)]
        record_files: Vec<String>,
    },
    HuggingFace {
        #[serde(default)]
        files: Vec<String>,
    },
    RawImages {
        #[serde(default)]
        image_count: usize,
    },
    Mixed { formats: Vec<DetectedFormat> },
    Unknown,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceInfo {
    pub id: String,
    pub path: String,
    pub name: String,
    pub detected_format: DetectedFormat,
    pub last_opened: String,
    pub custom_class_names: Option<HashMap<String, String>>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct PrepareWorkspaceResult {
    pub resolved_path: String,
    pub detected_format: DetectedFormat,
    pub extracted_from_archive: bool,
    pub display_name: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct ScanOptions {
    pub offset: Option<usize>,
    pub limit: Option<usize>,
    #[serde(alias = "emit_progress")]
    pub emit_progress: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ConvertOptions {
    pub class_mapping: Option<HashMap<String, String>>,
    pub normalize_coordinates: Option<bool>,
    pub output_dir: Option<String>,
    #[serde(default, alias = "export_zip")]
    pub export_zip: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct LSExportConfig {
    pub from_name: String,
    pub to_name: String,
    pub image_source: String,
    pub output_format: String,
    #[serde(default)]
    pub output_dir: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct OrganizeConfig {
    pub naming_template: String,
    pub create_class_folders: bool,
    pub conflict_strategy: String,
    pub dry_run: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct MixSource {
    pub path: String,
    pub weight: f32,
    #[serde(alias = "max_samples")]
    pub max_samples: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct MixConfig {
    pub sources: Vec<MixSource>,
    pub strategy: String,
    pub output_format: DetectedFormat,
    pub balance_classes: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AugmentOp {
    #[serde(alias = "op_type")]
    pub op_type: String,
    pub params: HashMap<String, serde_json::Value>,
    pub probability: f32,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AugmentPipeline {
    pub operations: Vec<AugmentOp>,
    pub seed: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SplitRatios {
    pub train: f32,
    pub val: f32,
    pub test: f32,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SplitConfig {
    pub ratios: SplitRatios,
    pub strategy: String,
    pub output_formats: Vec<DetectedFormat>,
    pub seed: u64,
    #[serde(default)]
    pub similarity_aware: bool,
    #[serde(default)]
    pub similarity_hamming: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SplitClassDist {
    pub train: usize,
    pub val: usize,
    pub test: usize,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SplitInfo {
    pub train_count: usize,
    pub val_count: usize,
    pub test_count: usize,
    pub train_images: Vec<String>,
    pub val_images: Vec<String>,
    pub test_images: Vec<String>,
    pub class_distribution: HashMap<String, SplitClassDist>,
    #[serde(default)]
    pub preserved_clusters: usize,
    #[serde(default)]
    pub leakage_prevented: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct OperationResult {
    pub success: bool,
    pub message: String,
    pub output_path: Option<String>,
    pub affected_files: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_info: Option<SplitInfo>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct OperationLog {
    pub id: String,
    pub operation_type: String,
    pub timestamp: String,
    pub description: String,
    pub reversible: bool,
    pub data: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct HealthIssueImage {
    pub image_id: u64,
    pub file_name: String,
    pub count: usize,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DatasetHealthReport {
    pub total_images: usize,
    pub total_annotations: usize,
    pub missing_files: usize,
    pub empty_images: usize,
    pub out_of_bounds_bboxes: usize,
    pub degenerate_bboxes: usize,
    pub duplicate_files: usize,
    pub imbalance_ratio: f32,
    pub health_score: u8,
    pub sample_issues: Vec<String>,
    pub missing_items: Vec<HealthIssueImage>,
    pub empty_items: Vec<HealthIssueImage>,
    pub out_of_bounds_items: Vec<HealthIssueImage>,
    pub degenerate_items: Vec<HealthIssueImage>,
    pub duplicate_items: Vec<HealthIssueImage>,
}

fn default_hamming() -> u32 {
    6
}

fn default_blur_threshold() -> f64 {
    60.0
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct QualityAnalysisConfig {
    #[serde(default = "default_hamming")]
    pub hamming_threshold: u32,
    #[serde(default = "default_blur_threshold")]
    pub blur_threshold: f64,
}

impl Default for QualityAnalysisConfig {
    fn default() -> Self {
        Self {
            hamming_threshold: default_hamming(),
            blur_threshold: default_blur_threshold(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct NearDuplicateCluster {
    pub cluster_id: usize,
    pub keep_image_id: u64,
    pub keep_file_name: String,
    pub duplicate_image_ids: Vec<u64>,
    pub duplicate_file_names: Vec<String>,
    pub avg_similarity_pct: f32,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct BlurryImageItem {
    pub image_id: u64,
    pub file_name: String,
    pub sharpness_score: f64,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct QualityAnalysisReport {
    pub analyzed_images: usize,
    pub near_duplicate_clusters: Vec<NearDuplicateCluster>,
    pub near_duplicate_count: usize,
    pub blurry_items: Vec<BlurryImageItem>,
    pub elapsed_ms: u64,
}
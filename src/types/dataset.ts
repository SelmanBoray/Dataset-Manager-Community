export type TaskType = 'Detection' | 'Segmentation' | 'Obb' | 'Pose' | 'Mixed';

export interface Keypoint {
  x: number;
  y: number;
  visibility: number;
}

export interface Category {
  id: number;
  name: string;
  supercategory?: string;
  color: string;
  keypoint_names?: string[];
  skeleton?: [number, number][];
}

export interface BBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface UnifiedAnnotation {
  id: number;
  image_id: number;
  category_id: number;
  bbox: BBox;
  segmentation?: number[][];
  obb?: number[];
  keypoints?: Keypoint[];
  area: number;
  iscrowd: boolean;
  is_draft?: boolean;
  confidence?: number;
}

export interface UnifiedImage {
  id: number;
  file_name: string;
  width: number;
  height: number;
  annotations: UnifiedAnnotation[];
  source_format: DetectedFormat;
  source_path: string;
}

export interface DatasetInfo {
  name: string;
  path: string;
  total_images: number;
  total_annotations: number;
  class_distribution: Record<string, number>;
  task_type?: TaskType;
  kpt_shape?: [number, number];
}

export interface UnifiedDataset {
  info: DatasetInfo;
  images: UnifiedImage[];
  categories: Category[];
}

export type DetectedFormat =
  | { type: 'YOLO'; classes_file?: string }
  | { type: 'COCO'; annotation_file: string }
  | { type: 'VOC'; annotations_dir: string }
  | { type: 'LabelStudio'; json_file: string }
  | { type: 'TFRecord'; record_files: string[] }
  | { type: 'HuggingFace'; files: string[] }
  | { type: 'RawImages'; image_count: number }
  | { type: 'Mixed'; formats: DetectedFormat[] }
  | { type: 'Unknown' };

export interface WorkspaceInfo {
  id: string;
  path: string;
  name: string;
  detected_format: DetectedFormat;
  last_opened: string;
  custom_class_names?: Record<string, string>;
}

export interface OperationLog {
  id: string;
  operationType: string;
  timestamp: string;
  description: string;
  reversible: boolean;
  data: any;
}

export interface SplitClassDist {
  train: number;
  val: number;
  test: number;
}

export interface SplitInfo {
  trainCount: number;
  valCount: number;
  testCount: number;
  trainImages: string[];
  valImages: string[];
  testImages: string[];
  classDistribution: Record<string, SplitClassDist>;
  preservedClusters?: number;
  leakagePrevented?: boolean;
}

export interface OperationResult {
  success: boolean;
  message: string;
  outputPath?: string;
  affectedFiles?: number;
  splitInfo?: SplitInfo;
}

export interface PrepareWorkspaceResult {
  resolvedPath: string;
  detectedFormat: DetectedFormat;
  extractedFromArchive: boolean;
  displayName: string;
}

export interface ConvertOptions {
  class_mapping?: Record<string, string>;
  normalize_coordinates?: boolean;
  output_dir?: string;
  outputDir?: string;
  exportZip?: boolean;
}

export interface LSExportConfig {
  from_name?: string;
  to_name?: string;
  image_source?: string;
  output_format?: 'Tasks' | 'Annotations' | 'Both' | 'Predictions';
  output_dir?: string;
  fromName?: string;
  toName?: string;
  imageSource?: string;
  outputFormat?: 'Tasks' | 'Annotations' | 'Both' | 'Predictions';
  outputDir?: string;
}

export interface OrganizeConfig {
  naming_template: string;
  create_class_folders: boolean;
  conflict_strategy: 'Skip' | 'Overwrite' | 'AutoRename';
  dry_run: boolean;
}

export interface MixSource {
  path: string;
  weight: number;
  maxSamples?: number;
}

export interface MixConfig {
  sources: MixSource[];
  strategy: 'Concatenate' | 'Stratified' | 'Balanced';
  output_format: DetectedFormat;
  balance_classes: boolean;
}

export interface AugmentOp {
  opType: string;
  params: Record<string, any>;
  probability: number;
}

export interface AugmentPipeline {
  operations: AugmentOp[];
  seed?: number;
}

export interface SplitRatios {
  train: number;
  val: number;
  test: number;
}

export interface SplitConfig {
  ratios: SplitRatios;
  strategy: 'Random' | 'Stratified' | 'BySource' | 'ByDate';
  output_formats: DetectedFormat[];
  seed: number;
  similarityAware?: boolean;
  similarityHamming?: number;
}

export interface ScanOptions {
  offset?: number;
  limit?: number;
  emitProgress?: boolean;
}

export interface ScanProgress {
  current: number;
  total: number;
  stage: string;
}

export interface ThumbnailOptions {
  max_size?: number;
}

export interface HealthIssueImage {
  imageId: number;
  fileName: string;
  count: number;
}

export interface DatasetHealthReport {
  totalImages: number;
  totalAnnotations: number;
  missingFiles: number;
  emptyImages: number;
  outOfBoundsBboxes: number;
  degenerateBboxes: number;
  duplicateFiles: number;
  imbalanceRatio: number;
  healthScore: number;
  sampleIssues: string[];
  missingItems: HealthIssueImage[];
  emptyItems: HealthIssueImage[];
  outOfBoundsItems: HealthIssueImage[];
  degenerateItems: HealthIssueImage[];
  duplicateItems: HealthIssueImage[];
}

export interface QualityAnalysisConfig {
  hammingThreshold: number;
  blurThreshold: number;
}

export interface NearDuplicateCluster {
  clusterId: number;
  keepImageId: number;
  keepFileName: string;
  duplicateImageIds: number[];
  duplicateFileNames: string[];
  avgSimilarityPct: number;
}

export interface BlurryImageItem {
  imageId: number;
  fileName: string;
  sharpnessScore: number;
}

export interface QualityAnalysisReport {
  analyzedImages: number;
  nearDuplicateClusters: NearDuplicateCluster[];
  nearDuplicateCount: number;
  blurryItems: BlurryImageItem[];
  elapsedMs: number;
}

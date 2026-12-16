use crate::formats::unified::{format_ultralytics_yaml, infer_kpt_shape, infer_task_type, UnifiedDataset, UnifiedImage, UnifiedAnnotation, Category, DatasetInfo};
use crate::converter::pipeline::convert_dataset;
use crate::types::{SplitConfig, SplitRatios, DetectedFormat, SplitInfo, SplitClassDist};
use anyhow::{Context, Result};
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::fs;

#[derive(Debug)]
pub struct SplitResult {
    pub output_path: String,
    pub affected_files: usize,
    pub split_info: SplitInfo,
}

pub fn split_dataset(dataset: UnifiedDataset, config: SplitConfig) -> Result<SplitResult> {
    let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
    let output_dir = Path::new(&dataset.info.path).join(format!("splits_{}", timestamp));
    split_dataset_to_dir(dataset, config, &output_dir)
}

pub fn split_dataset_to_dir(
    dataset: UnifiedDataset,
    config: SplitConfig,
    output_dir: &Path,
) -> Result<SplitResult> {
    validate_split_ratios(&config.ratios)?;
    if dataset.images.is_empty() {
        return Err(anyhow::anyhow!("Dataset contains no images to split"));
    }
    fs::create_dir_all(output_dir)?;

    let mut rng = StdRng::seed_from_u64(config.seed);

    let (train_images, val_images, test_images, preserved_clusters, leakage_prevented) =
        if config.similarity_aware {
            let (train, val, test, clusters) = similarity_aware_split(&dataset, &config, &mut rng)?;
            (train, val, test, clusters, true)
        } else {
            let (train, val, test) = match config.strategy.as_str() {
                "Stratified" => stratified_split(&dataset, &config.ratios, &mut rng)?,
                "BySource" => split_by_source(&dataset, &config.ratios, &mut rng)?,
                _ => random_split(&dataset, &config.ratios, &mut rng)?,
            };
            (train, val, test, 0, false)
        };

    // Create split datasets
    let train_dataset = create_split_dataset(&dataset, &train_images, "train");
    let val_dataset = create_split_dataset(&dataset, &val_images, "val");
    let test_dataset = create_split_dataset(&dataset, &test_images, "test");

    // Export in each requested format
    for format in &config.output_formats {
        let split_output = output_dir.join(format_dir_name(format));
        fs::create_dir_all(&split_output)?;

        let convert_options = crate::types::ConvertOptions {
            class_mapping: None,
            normalize_coordinates: None,
            output_dir: None,
            export_zip: None,
        };
        convert_dataset(train_dataset.clone(), format.clone(), split_output.join("train").to_string_lossy().to_string(), convert_options.clone())?;
        convert_dataset(val_dataset.clone(), format.clone(), split_output.join("val").to_string_lossy().to_string(), convert_options.clone())?;
        convert_dataset(test_dataset.clone(), format.clone(), split_output.join("test").to_string_lossy().to_string(), convert_options)?;
        if matches!(format, DetectedFormat::YOLO { .. }) {
            let class_names: Vec<String> = dataset.categories.iter().map(|c| c.name.clone()).collect();
            let task_type = infer_task_type(&dataset.images);
            let kpt_shape = dataset.info.kpt_shape.or_else(|| infer_kpt_shape(&dataset.images));
            let test_rel = if test_dataset.images.is_empty() { None } else { Some("test/images") };
            let yaml = format_ultralytics_yaml(
                &split_output,
                "train/images",
                "val/images",
                test_rel,
                &class_names,
                kpt_shape,
                task_type,
            );
            fs::write(split_output.join("data.yaml"), yaml)?;
        }
    }

    // Generate split info
    let split_info = generate_split_info(
        &dataset,
        &train_images,
        &val_images,
        &test_images,
        preserved_clusters,
        leakage_prevented,
    );

    // Save split info
    fs::write(output_dir.join("split_info.json"), serde_json::to_string_pretty(&split_info)?)?;

    if !dataset.categories.is_empty() {
        let class_names: Vec<String> = dataset.categories.iter().map(|c| c.name.clone()).collect();
        fs::write(output_dir.join("classes.txt"), class_names.join("\n"))?;
    } else {
        let classes_src = Path::new(&dataset.info.path).join("classes.txt");
        if classes_src.exists() {
            fs::copy(classes_src, output_dir.join("classes.txt"))?;
        }
    }

    Ok(SplitResult {
        output_path: output_dir.to_string_lossy().to_string(),
        affected_files: dataset.images.len(),
        split_info,
    })
}

fn format_dir_name(format: &DetectedFormat) -> String {
    match format {
        DetectedFormat::YOLO { .. } => "yolo",
        DetectedFormat::COCO { .. } => "coco",
        DetectedFormat::VOC { .. } => "voc",
        DetectedFormat::LabelStudio { .. } => "labelstudio",
        DetectedFormat::TFRecord { .. } => "tfrecord",
        DetectedFormat::HuggingFace { .. } => "huggingface",
        DetectedFormat::RawImages { .. } => "raw_images",
        DetectedFormat::Mixed { .. } => "mixed",
        DetectedFormat::Unknown => "unknown",
    }
    .to_string()
}

fn similarity_aware_split(
    dataset: &UnifiedDataset,
    config: &SplitConfig,
    rng: &mut StdRng,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>, usize)> {
    use rayon::prelude::*;
    use std::thread::available_parallelism;

    if dataset.images.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new(), 0));
    }

    // Bounded thread pool: (available_parallelism / 2).clamp(2, 4)
    let num_threads = available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 4))
        .unwrap_or(2);
    let compute_sigs = || {
        dataset
            .images
            .par_iter()
            .map(|img| {
                let path = crate::quality::clean_source_path(&img.source_path);
                crate::quality::compute_visual_signature(&path).unwrap_or_default()
            })
            .collect::<Vec<_>>()
    };
    let sigs: Vec<crate::quality::VisualSignature> = match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|idx| format!("split-sig-worker-{idx}"))
        .build()
    {
        Ok(pool) => pool.install(compute_sigs),
        Err(_) => compute_sigs(),
    };

    let max_hamming = config.similarity_hamming.unwrap_or(6);
    let clustered_results = crate::quality::cluster_near_duplicates_verified(&sigs, max_hamming, 50);

    // Unpack (cluster, _sim) into groups
    let clusters: Vec<Vec<usize>> = clustered_results
        .into_iter()
        .map(|(cluster, _sim)| cluster)
        .collect();
    let preserved_clusters = clusters.iter().filter(|c| c.len() >= 2).count();

    let mut clustered = vec![false; dataset.images.len()];
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(dataset.images.len());
    for cluster in clusters {
        for &idx in &cluster {
            clustered[idx] = true;
        }
        groups.push(cluster);
    }
    for (idx, &is_clustered) in clustered.iter().enumerate() {
        if !is_clustered {
            groups.push(vec![idx]);
        }
    }

    groups.shuffle(rng);
    groups.sort_by(|a, b| b.len().cmp(&a.len()));

    let raw_ratios = [
        config.ratios.train.max(0.0) as f64,
        config.ratios.val.max(0.0) as f64,
        config.ratios.test.max(0.0) as f64,
    ];
    let ratio_sum: f64 = raw_ratios.iter().sum();
    let target_ratio = if ratio_sum <= 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        [
            raw_ratios[0] / ratio_sum,
            raw_ratios[1] / ratio_sum,
            raw_ratios[2] / ratio_sum,
        ]
    };

    let active_splits: Vec<usize> = (0..3).filter(|&s| target_ratio[s] > 0.0).collect();
    let total_images = dataset.images.len() as f64;
    let total_target = [
        total_images * target_ratio[0],
        total_images * target_ratio[1],
        total_images * target_ratio[2],
    ];

    let is_stratified = config.strategy == "Stratified";
    let group_classes: Vec<u64> = if is_stratified {
        groups
            .iter()
            .map(|g| find_group_dominant_class(dataset, g))
            .collect()
    } else {
        Vec::new()
    };

    let mut class_totals: HashMap<u64, usize> = HashMap::new();
    if is_stratified {
        for (g, &cls) in groups.iter().zip(group_classes.iter()) {
            *class_totals.entry(cls).or_insert(0) += g.len();
        }
    }

    let mut counts = [0usize; 3];
    let mut class_counts: HashMap<u64, [usize; 3]> = HashMap::new();
    let mut split_indices = [Vec::new(), Vec::new(), Vec::new()];

    for (gi, group) in groups.into_iter().enumerate() {
        let mut best_split = active_splits[0];
        let mut best_score = f64::NEG_INFINITY;

        if is_stratified {
            let cls = group_classes[gi];
            let class_total = *class_totals.get(&cls).unwrap_or(&0) as f64;
            let class_targets = [
                class_total * target_ratio[0],
                class_total * target_ratio[1],
                class_total * target_ratio[2],
            ];
            let cls_cnt = class_counts.get(&cls).copied().unwrap_or([0, 0, 0]);

            for &s in &active_splits {
                let global_rem_ratio =
                    (total_target[s] - counts[s] as f64) / total_target[s].max(1e-9);
                let class_rem_ratio =
                    (class_targets[s] - cls_cnt[s] as f64) / class_targets[s].max(1e-9);
                let score = 0.75 * class_rem_ratio + 0.25 * global_rem_ratio;

                if is_better_split(score, target_ratio[s], best_score, target_ratio[best_split]) {
                    best_score = score;
                    best_split = s;
                }
            }

            let entry = class_counts.entry(cls).or_insert([0, 0, 0]);
            entry[best_split] += group.len();
        } else {
            for &s in &active_splits {
                let global_rem_ratio =
                    (total_target[s] - counts[s] as f64) / total_target[s].max(1e-9);
                if is_better_split(
                    global_rem_ratio,
                    target_ratio[s],
                    best_score,
                    target_ratio[best_split],
                ) {
                    best_score = global_rem_ratio;
                    best_split = s;
                }
            }
        }

        counts[best_split] += group.len();
        split_indices[best_split].extend(group);
    }

    let [train, val, test] = split_indices;
    Ok((train, val, test, preserved_clusters))
}

fn is_better_split(score: f64, ratio: f64, best_score: f64, best_ratio: f64) -> bool {
    const EPS: f64 = 1e-12;
    if score > best_score + EPS {
        true
    } else if (score - best_score).abs() <= EPS {
        ratio > best_ratio + EPS
    } else {
        false
    }
}

fn find_group_dominant_class(dataset: &UnifiedDataset, group: &[usize]) -> u64 {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for &idx in group {
        for ann in &dataset.images[idx].annotations {
            *counts.entry(ann.category_id).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .max_by(|(id_a, cnt_a), (id_b, cnt_b)| cnt_a.cmp(cnt_b).then_with(|| id_b.cmp(id_a)))
        .map(|(id, _)| id)
        .unwrap_or(0)
}

/// Tolerance on train + val + test (same as the recipe validator and the MCP split tool).
const RATIO_SUM_TOLERANCE: f32 = 0.01;

/// Each ratio must be a finite number in [0, 1] and they must sum to 1 (within tolerance).
pub fn validate_split_ratios(ratios: &SplitRatios) -> Result<()> {
    let vals = [ratios.train, ratios.val, ratios.test];
    if vals.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
        return Err(anyhow::anyhow!(
            "Split ratios (train, val, test) must be finite numbers between 0 and 1"
        ));
    }
    let sum: f32 = vals.iter().sum();
    if (sum - 1.0).abs() > RATIO_SUM_TOLERANCE {
        return Err(anyhow::anyhow!(
            "Split ratios (train + val + test) must sum to 1.0 (got {:.4})",
            sum
        ));
    }
    Ok(())
}

/// Train/val cut points for `len` items, always within `0..=len` (never panics on slicing,
/// even for ratios that slipped past validation, e.g. a sum slightly above 1 or NaN).
fn split_points(len: usize, ratios: &SplitRatios) -> (usize, usize) {
    let part = |r: f32| -> usize {
        if r.is_finite() && r > 0.0 {
            ((len as f64 * r as f64) as usize).min(len)
        } else {
            0
        }
    };
    let train_end = part(ratios.train);
    let val_end = train_end.saturating_add(part(ratios.val)).min(len);
    (train_end, val_end)
}

fn random_split(
    dataset: &UnifiedDataset,
    ratios: &SplitRatios,
    rng: &mut StdRng,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut indices: Vec<usize> = (0..dataset.images.len()).collect();
    indices.shuffle(rng);

    let (train_end, val_end) = split_points(dataset.images.len(), ratios);

    Ok((
        indices[..train_end].to_vec(),
        indices[train_end..val_end].to_vec(),
        indices[val_end..].to_vec(),
    ))
}

fn stratified_split(
    dataset: &UnifiedDataset,
    ratios: &SplitRatios,
    rng: &mut StdRng,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut class_groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();

    for (idx, image) in dataset.images.iter().enumerate() {
        let primary = find_primary_class(image);
        class_groups.entry(primary).or_default().push(idx);
    }

    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    for (_, mut indices) in class_groups {
        indices.shuffle(rng);
        let (train_end, val_end) = split_points(indices.len(), ratios);

        train.extend(&indices[..train_end]);
        val.extend(&indices[train_end..val_end]);
        test.extend(&indices[val_end..]);
    }

    train.shuffle(rng);
    val.shuffle(rng);
    test.shuffle(rng);

    Ok((train, val, test))
}

fn split_by_source(
    dataset: &UnifiedDataset,
    ratios: &SplitRatios,
    rng: &mut StdRng,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut source_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, image) in dataset.images.iter().enumerate() {
        let source = Path::new(&image.source_path)
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        source_groups.entry(source).or_default().push(idx);
    }

    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    for (_, mut indices) in source_groups {
        indices.shuffle(rng);
        let (train_end, val_end) = split_points(indices.len(), ratios);

        train.extend(&indices[..train_end]);
        val.extend(&indices[train_end..val_end]);
        test.extend(&indices[val_end..]);
    }

    train.shuffle(rng);
    val.shuffle(rng);
    test.shuffle(rng);

    Ok((train, val, test))
}

fn find_primary_class(image: &UnifiedImage) -> u64 {
    let mut class_counts: HashMap<u64, usize> = HashMap::new();
    for ann in &image.annotations {
        *class_counts.entry(ann.category_id).or_insert(0) += 1;
    }
    // Ties (one box each of two classes) must not depend on HashMap
    // iteration order, or the same seed gives a different split each run.
    class_counts.into_iter()
        .max_by_key(|(id, count)| (*count, std::cmp::Reverse(*id)))
        .map(|(id, _)| id)
        .unwrap_or(0)
}

fn create_split_dataset(dataset: &UnifiedDataset, indices: &[usize], split_name: &str) -> UnifiedDataset {
    let mut images = Vec::new();
    for &idx in indices {
        let mut img = dataset.images[idx].clone();
        img.id = images.len() as u64;
        for ann in &mut img.annotations {
            ann.image_id = img.id;
        }
        images.push(img);
    }

    UnifiedDataset {
        info: DatasetInfo {
            name: format!("{}_dataset", split_name),
            path: dataset.info.path.clone(),
            total_images: images.len(),
            total_annotations: images.iter().map(|i| i.annotations.len()).sum(),
            class_distribution: HashMap::new(),
            task_type: dataset.info.task_type,
            kpt_shape: dataset.info.kpt_shape,
        },
        images,
        categories: dataset.categories.clone(),
    }
}

fn generate_split_info(
    dataset: &UnifiedDataset,
    train: &[usize],
    val: &[usize],
    test: &[usize],
    preserved_clusters: usize,
    leakage_prevented: bool,
) -> SplitInfo {
    let mut class_dist: HashMap<String, SplitClassDist> = HashMap::new();

    for cat in &dataset.categories {
        class_dist.insert(cat.name.clone(), SplitClassDist { train: 0, val: 0, test: 0 });
    }

    fn count_classes(indices: &[usize], dataset: &UnifiedDataset, dist: &mut HashMap<String, SplitClassDist>, split: &str) {
        for &idx in indices {
            for ann in &dataset.images[idx].annotations {
                if let Some(cat) = dataset.categories.iter().find(|c| c.id == ann.category_id) {
                    if let Some(entry) = dist.get_mut(&cat.name) {
                        match split {
                            "train" => entry.train += 1,
                            "val" => entry.val += 1,
                            "test" => entry.test += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    count_classes(train, dataset, &mut class_dist, "train");
    count_classes(val, dataset, &mut class_dist, "val");
    count_classes(test, dataset, &mut class_dist, "test");

    SplitInfo {
        train_count: train.len(),
        val_count: val.len(),
        test_count: test.len(),
        train_images: train.iter().map(|&i| dataset.images[i].file_name.clone()).collect(),
        val_images: val.iter().map(|&i| dataset.images[i].file_name.clone()).collect(),
        test_images: test.iter().map(|&i| dataset.images[i].file_name.clone()).collect(),
        class_distribution: class_dist,
        preserved_clusters,
        leakage_prevented,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::{BBox, Category, DatasetInfo, UnifiedAnnotation, UnifiedImage};

    fn ratios(train: f32, val: f32, test: f32) -> SplitRatios {
        SplitRatios { train, val, test }
    }

    fn fileless_dataset(n: usize) -> UnifiedDataset {
        UnifiedDataset {
            info: DatasetInfo::default(),
            images: (0..n)
                .map(|i| UnifiedImage {
                    id: i as u64,
                    file_name: format!("{i}.jpg"),
                    width: 10,
                    height: 10,
                    annotations: vec![],
                    source_format: DetectedFormat::YOLO { classes_file: None },
                    source_path: format!("/nonexistent/src{}/images/{i}.jpg", i % 3),
                })
                .collect(),
            categories: vec![],
        }
    }

    #[test]
    fn split_ratio_validation_rejects_bad_values() {
        for r in [
            ratios(f32::NAN, 0.0, 1.0),
            ratios(f32::INFINITY, 0.0, 0.0),
            ratios(-0.2, 0.6, 0.6),
            ratios(1.5, -0.5, 0.0),
            ratios(0.5, 0.5, 0.5),
            ratios(0.1, 0.1, 0.1),
            ratios(0.0, 0.0, 0.0),
        ] {
            assert!(validate_split_ratios(&r).is_err(), "{r:?} must be rejected");
        }
        assert!(validate_split_ratios(&ratios(0.7, 0.2, 0.1)).is_ok());
        assert!(validate_split_ratios(&ratios(1.0, 0.0, 0.0)).is_ok());
        assert!(validate_split_ratios(&ratios(0.7, 0.15, 0.15)).is_ok());
    }

    #[test]
    fn split_rejects_empty_dataset_and_bad_ratios_without_writing() {
        let dir = std::env::temp_dir().join(format!("dm_split_reject_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mk = |r: SplitRatios| SplitConfig {
            ratios: r,
            strategy: "Random".to_string(),
            output_formats: vec![DetectedFormat::YOLO { classes_file: None }],
            seed: 1,
            similarity_aware: false,
            similarity_hamming: None,
        };
        assert!(split_dataset_to_dir(fileless_dataset(0), mk(ratios(0.8, 0.1, 0.1)), &dir).is_err());
        assert!(split_dataset_to_dir(fileless_dataset(5), mk(ratios(2.0, 0.0, 0.0)), &dir).is_err());
        assert!(split_dataset_to_dir(fileless_dataset(5), mk(ratios(f32::NAN, 0.5, 0.5)), &dir).is_err());
        assert!(!dir.exists(), "rejected splits must not create the output folder");
    }

    #[test]
    fn split_points_never_exceed_len() {
        // Sum slightly above 1 (inside tolerance) and unvalidated extremes must not panic.
        let mut rng = StdRng::seed_from_u64(9);
        for r in [
            ratios(0.6, 0.405, 0.0),
            ratios(5.0, 5.0, 0.0),
            ratios(f32::NAN, f32::INFINITY, 0.0),
            ratios(-1.0, 0.5, 0.5),
        ] {
            for n in [0usize, 1, 7, 1000] {
                let (t, v) = split_points(n, &r);
                assert!(t <= v && v <= n, "{r:?} n={n} -> ({t},{v})");
            }
            let ds = fileless_dataset(1000);
            let (a, b, c) = random_split(&ds, &r, &mut rng).unwrap();
            assert_eq!(a.len() + b.len() + c.len(), 1000);
            let (a, b, c) = stratified_split(&ds, &r, &mut rng).unwrap();
            assert_eq!(a.len() + b.len() + c.len(), 1000);
            let (a, b, c) = split_by_source(&ds, &r, &mut rng).unwrap();
            assert_eq!(a.len() + b.len() + c.len(), 1000);
        }
    }

    #[test]
    fn split_writes_files_with_clean_format_dir() {
        let dir = std::env::temp_dir().join(format!("dm_splitter_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let images_dir = dir.join("images");
        let labels_dir = dir.join("labels");
        fs::create_dir_all(&images_dir).unwrap();
        fs::create_dir_all(&labels_dir).unwrap();

        let img = image::RgbImage::from_pixel(32, 24, image::Rgb([1, 2, 3]));
        img.save(images_dir.join("a.jpg")).unwrap();
        fs::write(labels_dir.join("a.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();
        fs::write(dir.join("classes.txt"), "class_0\n").unwrap();

        let dataset = UnifiedDataset {
            info: DatasetInfo {
                name: "test".to_string(),
                path: dir.to_string_lossy().to_string(),
                total_images: 1,
                total_annotations: 1,
                class_distribution: HashMap::new(),
                task_type: Default::default(),
                kpt_shape: None,
            },
            images: vec![UnifiedImage {
                id: 0,
                file_name: "a.jpg".to_string(),
                width: 32,
                height: 24,
                annotations: vec![UnifiedAnnotation {
                    id: 0,
                    image_id: 0,
                    category_id: 0,
                    bbox: BBox::new(6.4, 4.8, 6.4, 4.8),
                    segmentation: None,
                    obb: None,
                    keypoints: None,
                    area: 30.0,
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
        };

        let config = SplitConfig {
            ratios: SplitRatios { train: 1.0, val: 0.0, test: 0.0 },
            strategy: "Stratified".to_string(),
            output_formats: vec![DetectedFormat::YOLO { classes_file: None }],
            seed: 42,
            similarity_aware: false,
            similarity_hamming: None,
        };

        let result = split_dataset(dataset, config).unwrap();
        let yolo_dir = Path::new(&result.output_path).join("yolo");
        assert!(yolo_dir.exists(), "yolo dir missing");
        assert!(
            yolo_dir.join("train").join("images").join("a.jpg").exists(),
            "train image missing"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn similarity_aware_split_keeps_near_duplicates_in_same_split() {
        let dir = std::env::temp_dir().join(format!("dm_splitter_sim_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let images_dir = dir.join("images");
        fs::create_dir_all(&images_dir).unwrap();

        let make_img = |name: &str, gen: &dyn Fn(u32, u32) -> u8| -> String {
            let mut img = image::RgbImage::new(72, 64);
            for y in 0..64 {
                for x in 0..72 {
                    let v = gen(x, y);
                    img.put_pixel(x, y, image::Rgb([v, v, v]));
                }
            }
            let p = images_dir.join(name);
            img.save(&p).unwrap();
            p.to_string_lossy().to_string()
        };

        // Pair 1: left-to-right horizontal gradient (near-identical pair)
        let p1a = make_img("p1a.png", &|x, _| ((x * 255) / 71) as u8);
        let p1b = make_img("p1b.png", &|x, _| (((x * 255) / 71).min(245) + 10) as u8);

        // Pair 2: right-to-left horizontal inverse gradient (near-identical pair)
        let p2a = make_img("p2a.png", &|x, _| (((71 - x) * 255) / 71) as u8);
        let p2b = make_img("p2b.png", &|x, _| ((((71 - x) * 255) / 71).min(245) + 10) as u8);

        // 4 distinct non-flat patterns (Hamming distance 32+ from pairs and each other)
        let d1 = make_img("d1.png", &|x, y| {
            if y < 32 {
                ((x * 255) / 71) as u8
            } else {
                (((71 - x) * 255) / 71) as u8
            }
        });
        let d2 = make_img("d2.png", &|x, y| {
            if y < 32 {
                (((71 - x) * 255) / 71) as u8
            } else {
                ((x * 255) / 71) as u8
            }
        });
        let d3 = make_img("d3.png", &|x, _| {
            let bx = (x * 9) / 72;
            if bx % 2 == 0 { 220 } else { 30 }
        });
        let d4 = make_img("d4.png", &|x, y| {
            let bx = (x * 9) / 72;
            let by = (y * 8) / 64;
            if (bx + by) % 2 == 0 { 220 } else { 30 }
        });

        let specs = [
            ("p1a.png", p1a, 0u64),
            ("p1b.png", p1b, 0u64),
            ("p2a.png", p2a, 1u64),
            ("p2b.png", p2b, 1u64),
            ("d1.png", d1, 0u64),
            ("d2.png", d2, 1u64),
            ("d3.png", d3, 0u64),
            ("d4.png", d4, 1u64),
        ];

        let images: Vec<UnifiedImage> = specs
            .iter()
            .enumerate()
            .map(|(i, (name, path, cat_id))| UnifiedImage {
                id: i as u64,
                file_name: (*name).to_string(),
                width: 72,
                height: 64,
                annotations: vec![UnifiedAnnotation {
                    id: i as u64,
                    image_id: i as u64,
                    category_id: *cat_id,
                    bbox: BBox::new(10.0, 10.0, 20.0, 20.0),
                    segmentation: None,
                    obb: None,
                    keypoints: None,
                    area: 400.0,
                    iscrowd: false,
                    is_draft: false,
                    confidence: None,
                }],
                source_format: DetectedFormat::YOLO { classes_file: None },
                source_path: path.clone(),
            })
            .collect();

        let dataset = UnifiedDataset {
            info: DatasetInfo {
                name: "sim_test".to_string(),
                path: dir.to_string_lossy().to_string(),
                total_images: images.len(),
                total_annotations: images.len(),
                class_distribution: HashMap::new(),
                task_type: Default::default(),
                kpt_shape: None,
            },
            images,
            categories: vec![
                Category {
                    id: 0,
                    name: "class_0".to_string(),
                    supercategory: None,
                    color: "#3B82F6".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
                Category {
                    id: 1,
                    name: "class_1".to_string(),
                    supercategory: None,
                    color: "#10B981".to_string(),
                    keypoint_names: None,
                    skeleton: None,
                },
            ],
        };

        let config = SplitConfig {
            ratios: SplitRatios { train: 0.5, val: 0.25, test: 0.25 },
            strategy: "Stratified".to_string(),
            output_formats: vec![],
            seed: 42,
            similarity_aware: true,
            similarity_hamming: Some(6),
        };

        let result = split_dataset(dataset, config).unwrap();
        let info = &result.split_info;

        assert!(info.leakage_prevented);
        assert_eq!(info.preserved_clusters, 2);
        assert_eq!(info.train_count + info.val_count + info.test_count, 8);

        let same_split = |a: &str, b: &str| -> bool {
            let in_train = info.train_images.iter().any(|x| x == a)
                && info.train_images.iter().any(|x| x == b);
            let in_val = info.val_images.iter().any(|x| x == a)
                && info.val_images.iter().any(|x| x == b);
            let in_test = info.test_images.iter().any(|x| x == a)
                && info.test_images.iter().any(|x| x == b);
            in_train || in_val || in_test
        };

        assert!(same_split("p1a.png", "p1b.png"), "pair 1 split across sets: {:?}", info);
        assert!(same_split("p2a.png", "p2b.png"), "pair 2 split across sets: {:?}", info);

        let _ = fs::remove_dir_all(&dir);
    }
}
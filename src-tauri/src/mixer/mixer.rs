use crate::formats::unified::{Category, DatasetInfo, UnifiedDataset, UnifiedImage};
use crate::types::{MixConfig, MixSource, ScanOptions};
use crate::workspace::scanner;
use anyhow::Result;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[derive(Debug)]
pub struct MixResult {
    pub output_path: String,
    pub affected_files: usize,
}

pub fn mix_datasets(sources: Vec<MixSource>, config: MixConfig) -> Result<MixResult> {
    if sources.is_empty() {
        return Err(anyhow::anyhow!("No source datasets provided"));
    }
    let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
    let output_dir = Path::new(&sources[0].path).join(format!("mixed_{}", timestamp));
    mix_datasets_to_dir(sources, config, &output_dir, Some(42))
}

pub fn mix_datasets_to_dir(
    sources: Vec<MixSource>,
    config: MixConfig,
    output_dir: &Path,
    seed: Option<u64>,
) -> Result<MixResult> {
    mix_datasets_detailed(sources, config, output_dir, seed).map(|(res, _)| res)
}

pub(crate) fn mix_datasets_detailed(
    sources: Vec<MixSource>,
    config: MixConfig,
    output_dir: &Path,
    seed: Option<u64>,
) -> Result<(MixResult, usize)> {
    if sources.is_empty() {
        return Err(anyhow::anyhow!("No source datasets provided"));
    }

    let mut scanned_sources = Vec::with_capacity(sources.len());
    let mut category_map: HashMap<String, Category> = HashMap::new();
    let mut category_id_counter = 0u64;
    let mut total_input_images = 0usize;

    for source in &sources {
        let dataset = scanner::scan_workspace(Path::new(&source.path), Some(ScanOptions::default()))?;
        total_input_images += dataset.images.len();
        for cat in &dataset.categories {
            category_map.entry(cat.name.clone()).or_insert_with(|| {
                let mut new_cat = cat.clone();
                new_cat.id = category_id_counter;
                category_id_counter += 1;
                new_cat
            });
        }
        scanned_sources.push(dataset);
    }

    let mut categories: Vec<Category> = category_map.values().cloned().collect();
    categories.sort_by_key(|c| c.id);

    let mut rng = match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::seed_from_u64(42),
    };
    let max_weight = sources
        .iter()
        .map(|s| s.weight.max(0.0))
        .fold(0.0_f32, f32::max);

    let mut merged_images: Vec<UnifiedImage> = Vec::new();

    for (source, dataset) in sources.iter().zip(scanned_sources.into_iter()) {
        let mut source_cat_map: HashMap<u64, u64> = HashMap::new();
        for cat in &dataset.categories {
            if let Some(unified_cat) = category_map.get(&cat.name) {
                source_cat_map.insert(cat.id, unified_cat.id);
            }
        }

        let mut mapped_images = Vec::with_capacity(dataset.images.len());
        for mut image in dataset.images {
            for ann in &mut image.annotations {
                if let Some(&new_cat_id) = source_cat_map.get(&ann.category_id) {
                    ann.category_id = new_cat_id;
                }
            }
            mapped_images.push(image);
        }

        let mut target_len = mapped_images.len();
        if sources.len() > 1 && max_weight > 0.0 {
            let ratio = (source.weight.max(0.0) / max_weight).clamp(0.0, 1.0);
            if (ratio - 1.0).abs() > 1e-4 {
                target_len = ((target_len as f32) * ratio).round() as usize;
                if !mapped_images.is_empty() && source.weight > 0.0 {
                    target_len = target_len.max(1);
                }
            }
        }
        if let Some(limit) = source.max_samples {
            target_len = target_len.min(limit);
        }

        let sampled = sample_source_images(mapped_images, target_len, &config.strategy, &mut rng);
        merged_images.extend(sampled);
    }

    let mut final_images = apply_mix_strategy(merged_images, &config, &mut rng);
    reindex_images(&mut final_images);

    let combined = UnifiedDataset {
        info: DatasetInfo {
            name: String::new(),
            path: String::new(),
            total_images: final_images.len(),
            total_annotations: final_images.iter().map(|i| i.annotations.len()).sum(),
            class_distribution: HashMap::new(),
            task_type: crate::formats::unified::infer_task_type(&final_images),
            kpt_shape: crate::formats::unified::infer_kpt_shape(&final_images),
        },
        images: final_images,
        categories,
    };

    std::fs::create_dir_all(output_dir)?;

    let affected_count = combined.images.len();

    let convert_options = crate::types::ConvertOptions {
        class_mapping: None,
        normalize_coordinates: None,
        output_dir: None,
        export_zip: None,
    };
    crate::converter::pipeline::convert_dataset(
        combined,
        config.output_format,
        output_dir.to_string_lossy().to_string(),
        convert_options,
    )?;

    Ok((
        MixResult {
            output_path: output_dir.to_string_lossy().to_string(),
            affected_files: affected_count,
        },
        total_input_images,
    ))
}

fn find_primary_class(image: &UnifiedImage) -> u64 {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for ann in &image.annotations {
        *counts.entry(ann.category_id).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(id, _)| id)
        .unwrap_or(u64::MAX)
}

fn sample_source_images(
    mut images: Vec<UnifiedImage>,
    target_len: usize,
    strategy: &str,
    rng: &mut StdRng,
) -> Vec<UnifiedImage> {
    if target_len >= images.len() {
        return images;
    }
    if target_len == 0 {
        return Vec::new();
    }
    if strategy == "Concatenate" {
        images.shuffle(rng);
        images.truncate(target_len);
        return images;
    }

    let total = images.len();
    let mut groups: BTreeMap<u64, Vec<UnifiedImage>> = BTreeMap::new();
    for img in images {
        groups.entry(find_primary_class(&img)).or_default().push(img);
    }

    let mut selected = Vec::with_capacity(target_len);
    let mut leftovers = Vec::new();

    for (_, mut group) in groups {
        group.shuffle(rng);
        let take = ((group.len() as f32 / total as f32) * target_len as f32).floor() as usize;
        let take = take.min(group.len());
        let rest = group.split_off(take);
        selected.extend(group);
        leftovers.extend(rest);
    }

    leftovers.shuffle(rng);
    for img in leftovers {
        if selected.len() >= target_len {
            break;
        }
        selected.push(img);
    }
    selected
}

fn apply_mix_strategy(
    mut images: Vec<UnifiedImage>,
    config: &MixConfig,
    rng: &mut StdRng,
) -> Vec<UnifiedImage> {
    if images.is_empty() {
        return images;
    }

    if config.strategy == "Balanced" {
        return balance_undersample(images, rng);
    }

    if config.balance_classes {
        return balance_oversample(images, rng);
    }

    if config.strategy == "Stratified" {
        let mut groups: BTreeMap<u64, Vec<UnifiedImage>> = BTreeMap::new();
        for img in images {
            groups.entry(find_primary_class(&img)).or_default().push(img);
        }
        let mut out = Vec::new();
        for (_, mut group) in groups {
            group.shuffle(rng);
            out.extend(group);
        }
        out.shuffle(rng);
        return out;
    }

    images.shrink_to_fit();
    images
}

fn balance_undersample(images: Vec<UnifiedImage>, rng: &mut StdRng) -> Vec<UnifiedImage> {
    let mut groups: BTreeMap<u64, Vec<UnifiedImage>> = BTreeMap::new();
    for img in images {
        groups.entry(find_primary_class(&img)).or_default().push(img);
    }
    if groups.len() <= 1 {
        return groups.into_values().flatten().collect();
    }
    let min_count = groups.values().map(|g| g.len()).min().unwrap_or(0);
    if min_count == 0 {
        return groups.into_values().flatten().collect();
    }
    let mut out = Vec::with_capacity(min_count * groups.len());
    for (_, mut group) in groups {
        group.shuffle(rng);
        group.truncate(min_count);
        out.extend(group);
    }
    out.shuffle(rng);
    out
}

fn balance_oversample(images: Vec<UnifiedImage>, rng: &mut StdRng) -> Vec<UnifiedImage> {
    let mut groups: BTreeMap<u64, Vec<UnifiedImage>> = BTreeMap::new();
    for img in images {
        groups.entry(find_primary_class(&img)).or_default().push(img);
    }
    if groups.len() <= 1 {
        return groups.into_values().flatten().collect();
    }
    let max_count = groups.values().map(|g| g.len()).max().unwrap_or(0);
    let mut out = Vec::new();
    for (_, mut group) in groups {
        group.shuffle(rng);
        let cap = max_count.min(group.len().saturating_mul(3));
        let base_len = group.len();
        out.extend(group.iter().cloned());
        let mut idx = 0usize;
        while base_len + idx < cap {
            out.push(group[idx % base_len].clone());
            idx += 1;
        }
    }
    out.shuffle(rng);
    out
}

fn reindex_images(images: &mut [UnifiedImage]) {
    let mut ann_id = 0u64;
    for (i, img) in images.iter_mut().enumerate() {
        img.id = i as u64;
        for ann in &mut img.annotations {
            ann.image_id = i as u64;
            ann.id = ann_id;
            ann_id += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::{BBox, UnifiedAnnotation};
    use crate::types::DetectedFormat;

    fn make_img(id: u64, cat_id: u64) -> UnifiedImage {
        UnifiedImage {
            id,
            file_name: format!("img_{}.jpg", id),
            width: 32,
            height: 32,
            annotations: vec![UnifiedAnnotation {
                id,
                image_id: id,
                category_id: cat_id,
                bbox: BBox::new(2.0, 2.0, 10.0, 10.0),
                segmentation: None,
                obb: None,
                keypoints: None,
                area: 100.0,
                iscrowd: false,
                is_draft: false,
                confidence: None,
            }],
            source_format: DetectedFormat::YOLO { classes_file: None },
            source_path: String::new(),
        }
    }

    #[test]
    fn sample_and_balance_work_deterministically() {
        let mut rng = StdRng::seed_from_u64(42);
        let imgs: Vec<UnifiedImage> = (0..10)
            .map(|i| make_img(i, if i < 8 { 0 } else { 1 }))
            .collect();

        let sub = sample_source_images(imgs.clone(), 5, "Stratified", &mut rng);
        assert_eq!(sub.len(), 5);

        let balanced_cfg = MixConfig {
            sources: Vec::new(),
            strategy: "Balanced".to_string(),
            output_format: DetectedFormat::YOLO { classes_file: None },
            balance_classes: false,
        };
        let under = apply_mix_strategy(imgs.clone(), &balanced_cfg, &mut rng);
        assert_eq!(under.len(), 4);

        let oversample_cfg = MixConfig {
            sources: Vec::new(),
            strategy: "Stratified".to_string(),
            output_format: DetectedFormat::YOLO { classes_file: None },
            balance_classes: true,
        };
        let over = apply_mix_strategy(imgs, &oversample_cfg, &mut rng);
        assert_eq!(over.len(), 14);
    }
}

use crate::formats::{coco, huggingface, label_studio, tfrecord, voc, yolo};
use crate::formats::unified::UnifiedDataset;
use crate::types::{ConvertOptions, DetectedFormat, LSExportConfig};
use crate::workspace::archive;
use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct ConvertResult {
    pub output_path: String,
    pub format: DetectedFormat,
    pub affected_files: usize,
}

fn format_slug(format: &DetectedFormat) -> &'static str {
    match format {
        DetectedFormat::YOLO { .. } => "yolo",
        DetectedFormat::COCO { .. } => "coco",
        DetectedFormat::VOC { .. } => "voc",
        DetectedFormat::LabelStudio { .. } => "labelstudio",
        DetectedFormat::TFRecord { .. } => "tfrecord",
        DetectedFormat::HuggingFace { .. } => "huggingface",
        DetectedFormat::RawImages { .. } => "raw_images",
        DetectedFormat::Mixed { .. } => "mixed",
        DetectedFormat::Unknown => "dataset",
    }
}

pub fn convert_dataset(
    dataset: UnifiedDataset,
    target_format: DetectedFormat,
    output_dir: String,
    options: ConvertOptions,
) -> Result<ConvertResult> {
    let base_output = Path::new(&output_dir);
    fs::create_dir_all(base_output)?;

    let export_zip = options.export_zip.unwrap_or(false);
    let staging_dir: PathBuf = if export_zip {
        let p = base_output.join(format!(".dm_zip_stage_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&p)?;
        p
    } else {
        base_output.to_path_buf()
    };

    let image_count = dataset.images.len();
    let ds_name = if dataset.info.name.trim().is_empty() {
        "dataset".to_string()
    } else {
        dataset
            .info
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect()
    };

    let write_res: Result<String> = (|| match &target_format {
        DetectedFormat::YOLO { .. } => {
            yolo::write_yolo_dataset(&dataset, &staging_dir, options.clone())?;
            Ok(staging_dir.to_string_lossy().to_string())
        }
        DetectedFormat::COCO { .. } => {
            coco::write_coco_dataset(&dataset, &staging_dir)?;
            Ok(staging_dir.to_string_lossy().to_string())
        }
        DetectedFormat::VOC { .. } => {
            voc::write_voc_dataset(&dataset, &staging_dir)?;
            Ok(staging_dir.to_string_lossy().to_string())
        }
        DetectedFormat::LabelStudio { .. } => {
            let ls_config = LSExportConfig {
                from_name: "label".to_string(),
                to_name: "image".to_string(),
                image_source: "local-files".to_string(),
                output_format: "Tasks".to_string(),
                output_dir: Some(staging_dir.to_string_lossy().to_string()),
            };
            label_studio::export_label_studio(dataset.clone(), ls_config)
        }
        DetectedFormat::TFRecord { .. } => {
            tfrecord::write_tfrecord(dataset.clone(), &staging_dir)?;
            Ok(staging_dir.to_string_lossy().to_string())
        }
        DetectedFormat::HuggingFace { .. } => {
            huggingface::write_huggingface_dataset(&dataset, &staging_dir)?;
            Ok(staging_dir.to_string_lossy().to_string())
        }
        _ => Err(anyhow::anyhow!("Unsupported target format")),
    })();

    let written_path = match write_res {
        Ok(p) => p,
        Err(e) => {
            if export_zip {
                let _ = fs::remove_dir_all(&staging_dir);
            }
            return Err(e);
        }
    };

    if export_zip {
        // Never overwrite an existing archive: the user's earlier export (or an unrelated
        // file) would be clobbered, and "undo" would then delete it.
        let slug = format_slug(&target_format);
        let mut zip_path = base_output.join(format!("{}_{}.zip", ds_name, slug));
        let mut counter = 1usize;
        while zip_path.exists() {
            zip_path = base_output.join(format!("{}_{}_{}.zip", ds_name, slug, counter));
            counter += 1;
        }
        let zip_res = archive::zip_directory(&staging_dir, &zip_path);
        let _ = fs::remove_dir_all(&staging_dir);
        zip_res?;
        return Ok(ConvertResult {
            output_path: zip_path.to_string_lossy().to_string(),
            format: target_format,
            affected_files: image_count,
        });
    }

    Ok(ConvertResult {
        output_path: written_path,
        format: target_format,
        affected_files: image_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::DatasetInfo;

    #[test]
    fn zip_export_never_overwrites_existing_archive() {
        let dir = std::env::temp_dir().join(format!("dm_conv_zip_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let existing = dir.join("dataset_yolo.zip");
        fs::write(&existing, b"user archive").unwrap();

        let ds = UnifiedDataset { info: DatasetInfo::default(), images: vec![], categories: vec![] };
        let opts = ConvertOptions {
            class_mapping: None,
            normalize_coordinates: None,
            output_dir: None,
            export_zip: Some(true),
        };
        let res = convert_dataset(
            ds,
            DetectedFormat::YOLO { classes_file: None },
            dir.to_string_lossy().to_string(),
            opts,
        )
        .unwrap();

        let kept = fs::read(&existing).unwrap();
        let out = PathBuf::from(&res.output_path);
        let out_exists = out.is_file();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(kept, b"user archive");
        assert_ne!(out, existing);
        assert!(out_exists);
    }
}

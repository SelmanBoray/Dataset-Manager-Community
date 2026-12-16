use crate::formats::unified::{BBox, Category, DatasetInfo, UnifiedAnnotation, UnifiedDataset, UnifiedImage};
use crate::types::DetectedFormat;
use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub fn write_tfrecord(dataset: UnifiedDataset, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let record_path = output_dir.join("dataset.tfrecord");
    let mut writer = BufWriter::new(File::create(&record_path)?);

    for image in &dataset.images {
        let example_bytes = encode_example(image, &dataset);
        write_record(&mut writer, &example_bytes)?;
    }
    writer.flush()?;

    let mut pbtxt = String::new();
    for (idx, cat) in dataset.categories.iter().enumerate() {
        pbtxt.push_str(&format!(
            "item {{\n  id: {}\n  name: '{}'\n}}\n\n",
            idx + 1,
            cat.name.replace('\'', "\\'")
        ));
    }
    fs::write(output_dir.join("label_map.pbtxt"), pbtxt)?;

    Ok(())
}

pub fn parse_tfrecord_dataset(root: &Path, record_files: &[String]) -> Result<UnifiedDataset> {
    let images_cache_dir = root.join(".tfrecord_images");
    let mut images = Vec::new();
    let mut category_map: HashMap<String, Category> = HashMap::new();
    let mut next_cat_id = 0u64;
    let mut next_ann_id = 0u64;

    for record_file in record_files {
        let file = File::open(record_file)?;
        let mut reader = BufReader::new(file);

        while let Some(record_bytes) = read_record(&mut reader)? {
            let parsed = decode_example(&record_bytes);
            let width = parsed.width.unwrap_or(640).max(1);
            let height = parsed.height.unwrap_or(480).max(1);
            let img_id = images.len() as u64;
            // `image/filename` is attacker-controlled: reduce it to a single safe component
            // so it can never be used to write outside the cache dir (path traversal).
            let file_name = crate::workspace::safe_path::sanitize_file_name(
                parsed.filename.as_deref().unwrap_or(""),
                &format!("tfrecord_{}.jpg", img_id),
            );

            let mut source_path = String::new();
            if let Some(encoded) = parsed.encoded_image {
                if !encoded.is_empty() {
                    fs::create_dir_all(&images_cache_dir)?;
                    // Prefix with the record index so duplicate names do not overwrite each other.
                    let out_img = images_cache_dir.join(format!("{:06}_{}", img_id, file_name));
                    let _ = fs::write(&out_img, &encoded);
                    source_path = out_img.to_string_lossy().to_string();
                }
            }

            let box_count = parsed
                .xmins
                .len()
                .min(parsed.xmaxs.len())
                .min(parsed.ymins.len())
                .min(parsed.ymaxs.len());

            let mut annotations = Vec::with_capacity(box_count);
            for i in 0..box_count {
                let class_name = parsed
                    .class_texts
                    .get(i)
                    .cloned()
                    .or_else(|| parsed.class_labels.get(i).map(|l| format!("class_{}", l.saturating_sub(1))))
                    .unwrap_or_else(|| "class_0".to_string());

                let category = category_map
                    .entry(class_name.clone())
                    .or_insert_with(|| {
                        let id = next_cat_id;
                        next_cat_id += 1;
                        Category {
                            id,
                            name: class_name,
                            supercategory: None,
                            color: generate_color(id as usize),
                            keypoint_names: None,
                            skeleton: None,
                        }
                    })
                    .clone();

                let xmin = parsed.xmins[i] * width as f32;
                let xmax = parsed.xmaxs[i] * width as f32;
                let ymin = parsed.ymins[i] * height as f32;
                let ymax = parsed.ymaxs[i] * height as f32;
                let bbox = BBox::from_voc(xmin, ymin, xmax, ymax);

                annotations.push(UnifiedAnnotation {
                    id: next_ann_id,
                    image_id: img_id,
                    category_id: category.id,
                    bbox,
                    segmentation: None,
                    obb: None,
                    keypoints: None,
                    area: bbox.width.max(0.0) * bbox.height.max(0.0),
                    iscrowd: false,
                    is_draft: false,
                    confidence: None,
                });
                next_ann_id += 1;
            }

            images.push(UnifiedImage {
                id: img_id,
                file_name,
                width,
                height,
                annotations,
                source_format: DetectedFormat::TFRecord {
                    record_files: record_files.to_vec(),
                },
                source_path,
            });
        }
    }

    let mut categories: Vec<Category> = category_map.into_values().collect();
    categories.sort_by_key(|c| c.id);

    Ok(UnifiedDataset {
        info: DatasetInfo::default(),
        images,
        categories,
    })
}

pub fn detect_tfrecord_format(root: &Path) -> Result<DetectedFormat> {
    let record_files: Vec<String> = fs::read_dir(root)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .map(|ext| ext == "tfrecord" || ext == "record")
                .unwrap_or(false)
        })
        .map(|e| e.path().to_string_lossy().to_string())
        .collect();

    if record_files.is_empty() {
        return Ok(DetectedFormat::Unknown);
    }

    Ok(DetectedFormat::TFRecord { record_files })
}

fn masked_crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
        }
    }
    let crc = !crc;
    crc.rotate_right(15).wrapping_add(0xa282_ead8)
}

fn write_record<W: Write>(writer: &mut W, payload: &[u8]) -> Result<()> {
    let len = payload.len() as u64;
    let len_bytes = len.to_le_bytes();
    writer.write_all(&len_bytes)?;
    writer.write_all(&masked_crc32c(&len_bytes).to_le_bytes())?;
    writer.write_all(payload)?;
    writer.write_all(&masked_crc32c(payload).to_le_bytes())?;
    Ok(())
}

/// Upper bound for a single serialized `tf.train.Example` (a few encoded images at most).
const MAX_RECORD_BYTES: u64 = 512 * 1024 * 1024;

fn read_record<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>> {
    let mut len_bytes = [0u8; 8];
    match reader.read_exact(&mut len_bytes) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let mut len_crc_bytes = [0u8; 4];
    reader.read_exact(&mut len_crc_bytes)?;
    let expected_len_crc = u32::from_le_bytes(len_crc_bytes);
    if masked_crc32c(&len_bytes) != expected_len_crc {
        return Err(anyhow!("Corrupted TFRecord length CRC"));
    }

    let len = u64::from_le_bytes(len_bytes);
    if len > MAX_RECORD_BYTES {
        return Err(anyhow!(
            "TFRecord entry too large ({} bytes, limit {})",
            len,
            MAX_RECORD_BYTES
        ));
    }
    // Read through `take` instead of pre-allocating `len` bytes, so a forged length cannot
    // allocate more memory than the file actually contains.
    let mut payload = Vec::new();
    reader.by_ref().take(len).read_to_end(&mut payload)?;
    if payload.len() as u64 != len {
        return Err(anyhow!("Truncated TFRecord entry"));
    }

    let mut data_crc_bytes = [0u8; 4];
    reader.read_exact(&mut data_crc_bytes)?;
    let expected_data_crc = u32::from_le_bytes(data_crc_bytes);
    if masked_crc32c(&payload) != expected_data_crc {
        return Err(anyhow!("Corrupted TFRecord payload CRC"));
    }

    Ok(Some(payload))
}

fn push_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        if val < 0x80 {
            buf.push(val as u8);
            break;
        } else {
            buf.push(((val & 0x7F) as u8) | 0x80);
            val >>= 7;
        }
    }
}

fn push_len_delimited(buf: &mut Vec<u8>, field_number: u32, data: &[u8]) {
    push_varint(buf, ((field_number as u64) << 3) | 2);
    push_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn encode_bytes_feature(items: &[&[u8]]) -> Vec<u8> {
    let mut bytes_list = Vec::new();
    for item in items {
        push_len_delimited(&mut bytes_list, 1, item);
    }
    let mut feature = Vec::new();
    push_len_delimited(&mut feature, 1, &bytes_list);
    feature
}

fn encode_float_feature(values: &[f32]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(values.len() * 4);
    for &v in values {
        packed.extend_from_slice(&v.to_le_bytes());
    }
    let mut float_list = Vec::new();
    push_len_delimited(&mut float_list, 1, &packed);
    let mut feature = Vec::new();
    push_len_delimited(&mut feature, 2, &float_list);
    feature
}

fn encode_int64_feature(values: &[i64]) -> Vec<u8> {
    let mut packed = Vec::new();
    for &v in values {
        push_varint(&mut packed, v as u64);
    }
    let mut int_list = Vec::new();
    push_len_delimited(&mut int_list, 1, &packed);
    let mut feature = Vec::new();
    push_len_delimited(&mut feature, 3, &int_list);
    feature
}

fn push_feature_entry(features_buf: &mut Vec<u8>, key: &str, feature_bytes: &[u8]) {
    let mut entry = Vec::new();
    push_len_delimited(&mut entry, 1, key.as_bytes());
    push_len_delimited(&mut entry, 2, feature_bytes);
    push_len_delimited(features_buf, 1, &entry);
}

fn encode_example(image: &UnifiedImage, dataset: &UnifiedDataset) -> Vec<u8> {
    let w = image.width.max(1) as f32;
    let h = image.height.max(1) as f32;

    let raw_img = Path::new(&image.source_path);
    let encoded_img = if raw_img.exists() {
        fs::read(raw_img).unwrap_or_default()
    } else {
        Vec::new()
    };
    let fmt_str = Path::new(&image.file_name)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("jpeg")
        .to_ascii_lowercase();

    let mut xmins = Vec::new();
    let mut xmaxs = Vec::new();
    let mut ymins = Vec::new();
    let mut ymaxs = Vec::new();
    let mut class_texts: Vec<String> = Vec::new();
    let mut class_labels = Vec::new();

    for ann in &image.annotations {
        if let Some(pos) = dataset.categories.iter().position(|c| c.id == ann.category_id) {
            let (xmin, ymin, xmax, ymax) = ann.bbox.to_voc();
            xmins.push((xmin / w).clamp(0.0, 1.0));
            xmaxs.push((xmax / w).clamp(0.0, 1.0));
            ymins.push((ymin / h).clamp(0.0, 1.0));
            ymaxs.push((ymax / h).clamp(0.0, 1.0));
            class_texts.push(dataset.categories[pos].name.clone());
            class_labels.push((pos + 1) as i64);
        }
    }

    let text_refs: Vec<&[u8]> = class_texts.iter().map(|s| s.as_bytes()).collect();
    let src_id = image.id.to_string();

    let mut features = Vec::new();
    push_feature_entry(&mut features, "image/height", &encode_int64_feature(&[image.height as i64]));
    push_feature_entry(&mut features, "image/width", &encode_int64_feature(&[image.width as i64]));
    push_feature_entry(&mut features, "image/filename", &encode_bytes_feature(&[image.file_name.as_bytes()]));
    push_feature_entry(&mut features, "image/source_id", &encode_bytes_feature(&[src_id.as_bytes()]));
    push_feature_entry(&mut features, "image/encoded", &encode_bytes_feature(&[&encoded_img]));
    push_feature_entry(&mut features, "image/format", &encode_bytes_feature(&[fmt_str.as_bytes()]));
    push_feature_entry(&mut features, "image/object/bbox/xmin", &encode_float_feature(&xmins));
    push_feature_entry(&mut features, "image/object/bbox/xmax", &encode_float_feature(&xmaxs));
    push_feature_entry(&mut features, "image/object/bbox/ymin", &encode_float_feature(&ymins));
    push_feature_entry(&mut features, "image/object/bbox/ymax", &encode_float_feature(&ymaxs));
    push_feature_entry(&mut features, "image/object/class/text", &encode_bytes_feature(&text_refs));
    push_feature_entry(&mut features, "image/object/class/label", &encode_int64_feature(&class_labels));

    let mut example = Vec::new();
    push_len_delimited(&mut example, 1, &features);
    example
}

#[derive(Default)]
struct ParsedExample {
    width: Option<u32>,
    height: Option<u32>,
    filename: Option<String>,
    encoded_image: Option<Vec<u8>>,
    xmins: Vec<f32>,
    xmaxs: Vec<f32>,
    ymins: Vec<f32>,
    ymaxs: Vec<f32>,
    class_texts: Vec<String>,
    class_labels: Vec<i64>,
}

fn read_varint(data: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < data.len() {
        let byte = data[*pos];
        *pos += 1;
        result |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

fn read_field<'a>(data: &'a [u8], pos: &mut usize) -> Option<(u32, u8, &'a [u8], u64)> {
    let tag = read_varint(data, pos)?;
    let field_num = (tag >> 3) as u32;
    let wire_type = (tag & 0x07) as u8;
    match wire_type {
        0 => {
            let v = read_varint(data, pos)?;
            Some((field_num, 0, &[], v))
        }
        2 => {
            let len = usize::try_from(read_varint(data, pos)?).ok()?;
            // `len` is untrusted: compare against the remaining bytes to avoid overflow.
            if len > data.len().saturating_sub(*pos) {
                return None;
            }
            let slice = &data[*pos..*pos + len];
            *pos += len;
            Some((field_num, 2, slice, 0))
        }
        5 => {
            if *pos + 4 > data.len() {
                return None;
            }
            let slice = &data[*pos..*pos + 4];
            *pos += 4;
            Some((field_num, 5, slice, 0))
        }
        1 => {
            if *pos + 8 > data.len() {
                return None;
            }
            let slice = &data[*pos..*pos + 8];
            *pos += 8;
            Some((field_num, 1, slice, 0))
        }
        _ => None,
    }
}

fn decode_bytes_list(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some((field, wt, slice, _)) = read_field(data, &mut pos) {
        if field == 1 && wt == 2 {
            out.push(slice.to_vec());
        }
    }
    out
}

fn decode_float_list(data: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some((field, wt, slice, _)) = read_field(data, &mut pos) {
        if field == 1 && wt == 2 {
            for chunk in slice.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        } else if field == 1 && wt == 5 && slice.len() == 4 {
            out.push(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]));
        }
    }
    out
}

fn decode_int64_list(data: &[u8]) -> Vec<i64> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some((field, wt, slice, val)) = read_field(data, &mut pos) {
        if field == 1 && wt == 2 {
            let mut sub = 0;
            while let Some(v) = read_varint(slice, &mut sub) {
                out.push(v as i64);
            }
        } else if field == 1 && wt == 0 {
            out.push(val as i64);
        }
    }
    out
}

fn decode_example(data: &[u8]) -> ParsedExample {
    let mut out = ParsedExample::default();
    let mut pos = 0;
    while let Some((field, wt, features_slice, _)) = read_field(data, &mut pos) {
        if field != 1 || wt != 2 {
            continue;
        }
        let mut fpos = 0;
        while let Some((efield, ewt, entry_slice, _)) = read_field(features_slice, &mut fpos) {
            if efield != 1 || ewt != 2 {
                continue;
            }
            let mut kpos = 0;
            let mut key = String::new();
            let mut feat_slice: &[u8] = &[];
            while let Some((mfield, mwt, mslice, _)) = read_field(entry_slice, &mut kpos) {
                if mfield == 1 && mwt == 2 {
                    key = String::from_utf8_lossy(mslice).to_string();
                } else if mfield == 2 && mwt == 2 {
                    feat_slice = mslice;
                }
            }
            let mut vpos = 0;
            while let Some((vfield, vwt, vslice, _)) = read_field(feat_slice, &mut vpos) {
                if vwt != 2 {
                    continue;
                }
                match (key.as_str(), vfield) {
                    ("image/width", 3) => {
                        if let Some(&v) = decode_int64_list(vslice).first() {
                            out.width = Some(v.max(0) as u32);
                        }
                    }
                    ("image/height", 3) => {
                        if let Some(&v) = decode_int64_list(vslice).first() {
                            out.height = Some(v.max(0) as u32);
                        }
                    }
                    ("image/filename", 1) => {
                        if let Some(b) = decode_bytes_list(vslice).into_iter().next() {
                            out.filename = Some(String::from_utf8_lossy(&b).to_string());
                        }
                    }
                    ("image/encoded", 1) => {
                        if let Some(b) = decode_bytes_list(vslice).into_iter().next() {
                            out.encoded_image = Some(b);
                        }
                    }
                    ("image/object/bbox/xmin", 2) => out.xmins = decode_float_list(vslice),
                    ("image/object/bbox/xmax", 2) => out.xmaxs = decode_float_list(vslice),
                    ("image/object/bbox/ymin", 2) => out.ymins = decode_float_list(vslice),
                    ("image/object/bbox/ymax", 2) => out.ymaxs = decode_float_list(vslice),
                    ("image/object/class/text", 1) => {
                        out.class_texts = decode_bytes_list(vslice)
                            .into_iter()
                            .map(|b| String::from_utf8_lossy(&b).to_string())
                            .collect();
                    }
                    ("image/object/class/label", 3) => out.class_labels = decode_int64_list(vslice),
                    _ => {}
                }
            }
        }
    }
    out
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

    #[test]
    fn tfrecord_roundtrip_writes_and_reads_examples() {
        let dir = std::env::temp_dir().join(format!("dm_tfrec_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let img_path = dir.join("sample.jpg");
        let img = image::RgbImage::from_pixel(50, 40, image::Rgb([90, 80, 70]));
        img.save(&img_path).unwrap();

        let ds = UnifiedDataset {
            info: DatasetInfo::default(),
            images: vec![UnifiedImage {
                id: 0,
                file_name: "sample.jpg".to_string(),
                width: 50,
                height: 40,
                annotations: vec![UnifiedAnnotation {
                    id: 0,
                    image_id: 0,
                    category_id: 7,
                    bbox: BBox::new(5.0, 4.0, 20.0, 16.0),
                    segmentation: None,
                    obb: None,
                    keypoints: None,
                    area: 320.0,
                    iscrowd: false,
                    is_draft: false,
                    confidence: None,
                }],
                source_format: DetectedFormat::YOLO { classes_file: None },
                source_path: img_path.to_string_lossy().to_string(),
            }],
            categories: vec![Category {
                id: 7,
                name: "bicycle".to_string(),
                supercategory: None,
                color: "#3B82F6".to_string(),
                keypoint_names: None,
                skeleton: None,
            }],
        };

        let out_dir = dir.join("tfout");
        write_tfrecord(ds, &out_dir).unwrap();
        let rec_file = out_dir.join("dataset.tfrecord");
        assert!(rec_file.exists());
        assert!(out_dir.join("label_map.pbtxt").exists());

        let parsed = parse_tfrecord_dataset(&out_dir, &[rec_file.to_string_lossy().to_string()]).unwrap();
        assert_eq!(parsed.images.len(), 1);
        assert_eq!(parsed.categories.len(), 1);
        assert_eq!(parsed.categories[0].name, "bicycle");
        assert_eq!(parsed.images[0].annotations.len(), 1);
        assert!((parsed.images[0].annotations[0].bbox.x - 5.0).abs() < 1e-3);
        assert!((parsed.images[0].annotations[0].bbox.width - 20.0).abs() < 1e-3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tfrecord_filename_cannot_escape_cache_dir() {
        let dir = std::env::temp_dir().join(format!("dm_tfrec_trav_{}", uuid::Uuid::new_v4()));
        let sandbox = dir.join("sandbox");
        fs::create_dir_all(&sandbox).unwrap();
        let img_path = dir.join("sample.jpg");
        image::RgbImage::from_pixel(8, 8, image::Rgb([1, 2, 3])).save(&img_path).unwrap();

        let names = ["../../escaped.jpg", "..\\..\\escaped2.jpg", "same.jpg", "same.jpg"];
        let images = names
            .iter()
            .enumerate()
            .map(|(i, name)| UnifiedImage {
                id: i as u64,
                file_name: name.to_string(),
                width: 8,
                height: 8,
                annotations: vec![],
                source_format: DetectedFormat::Unknown,
                source_path: img_path.to_string_lossy().to_string(),
            })
            .collect();
        let ds = UnifiedDataset { info: DatasetInfo::default(), images, categories: vec![] };
        write_tfrecord(ds, &sandbox).unwrap();
        let rec = sandbox.join("dataset.tfrecord");
        let parsed = parse_tfrecord_dataset(&sandbox, &[rec.to_string_lossy().to_string()]).unwrap();
        assert_eq!(parsed.images.len(), 4);

        assert!(!dir.join("escaped.jpg").exists());
        assert!(!dir.join("escaped2.jpg").exists());
        let cache = sandbox.join(".tfrecord_images");
        let mut seen = std::collections::HashSet::new();
        for img in &parsed.images {
            let p = Path::new(&img.source_path);
            assert_eq!(p.parent(), Some(cache.as_path()), "{}", img.source_path);
            assert!(!img.file_name.contains('/') && !img.file_name.contains('\\'));
            assert!(seen.insert(img.source_path.clone()), "duplicate names must not collide");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tfrecord_forged_length_is_rejected_without_allocation() {
        let len_bytes = u64::MAX.to_le_bytes();
        let mut buf = Vec::new();
        buf.extend_from_slice(&len_bytes);
        buf.extend_from_slice(&masked_crc32c(&len_bytes).to_le_bytes());
        buf.extend_from_slice(&[0u8; 16]);
        assert!(read_record(&mut std::io::Cursor::new(buf)).is_err());

        let len_bytes = 1000u64.to_le_bytes();
        let mut buf = Vec::new();
        buf.extend_from_slice(&len_bytes);
        buf.extend_from_slice(&masked_crc32c(&len_bytes).to_le_bytes());
        buf.extend_from_slice(&[0u8; 10]);
        assert!(read_record(&mut std::io::Cursor::new(buf)).is_err());
    }

    #[test]
    fn protobuf_length_overflow_does_not_panic() {
        // field 1, wire type 2, length = u64::MAX (10-byte varint), then a few bytes
        let mut data = vec![0x0A];
        data.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]);
        data.extend_from_slice(&[1, 2, 3]);
        let mut pos = 0;
        assert!(read_field(&data, &mut pos).is_none());
        let _ = decode_example(&data);
        let _ = decode_bytes_list(&data);
    }
}

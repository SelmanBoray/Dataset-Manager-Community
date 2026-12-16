use crate::formats::unified::{
    infer_kpt_shape, infer_task_type, polygon_area, BBox, Category, DatasetInfo, Keypoint,
    UnifiedAnnotation, UnifiedDataset, UnifiedImage,
};
use crate::types::DetectedFormat;
use anyhow::{anyhow, Context, Result};
use arrow_array::builder::{
    BinaryBuilder, Float32Builder, Int64Builder, ListBuilder, StringBuilder, StructBuilder,
    UInt32Builder, UInt64Builder,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeListArray, LargeStringArray, ListArray, RecordBatch, StringArray,
    StructArray, UInt32Array, UInt64Array,
};
use arrow_ipc::reader::{FileReader as ArrowFileReader, StreamReader as ArrowStreamReader};
use arrow_schema::{DataType, Field, Fields, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const COLORS: &[&str] = &[
    "#3B82F6", "#EF4444", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4", "#84CC16",
    "#F97316", "#6366F1",
];

fn generate_color(index: usize) -> String {
    COLORS[index % COLORS.len()].to_string()
}

fn load_hf_class_names(root: &Path) -> Vec<String> {
    let candidates = [
        root.join("dataset_info.json"),
        root.parent().map(|p| p.join("dataset_info.json")).unwrap_or_default(),
    ];
    for path in candidates {
        if !path.is_file() { continue; }
        let Ok(content) = fs::read_to_string(&path) else { continue; };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) else { continue; };
        if let Some(names) = find_names_in_json(&val) {
            if !names.is_empty() { return names; }
        }
    }
    Vec::new()
}

fn find_names_in_json(val: &serde_json::Value) -> Option<Vec<String>> {
    let features = val.get("features")?;
    let paths: &[&[&str]] = &[
        &["objects", "feature", "category", "names"],
        &["objects", "feature", "category_id", "names"],
        &["objects", "feature", "label", "names"],
        &["objects", "category", "feature", "names"],
        &["objects", "category_id", "feature", "names"],
        &["objects", "categories", "feature", "names"],
        &["annotations", "feature", "category", "names"],
        &["annotations", "feature", "category_id", "names"],
        &["label", "names"],
        &["labels", "feature", "names"],
    ];
    for path in paths {
        let mut cur = features;
        let mut ok = true;
        for key in *path {
            if let Some(next) = cur.get(*key) { cur = next; } else { ok = false; break; }
        }
        if ok {
            if let Some(arr) = cur.as_array() {
                let names: Vec<String> = arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect();
                if !names.is_empty() { return Some(names); }
            }
        }
    }
    None
}

fn read_record_batches(file_path: &Path) -> Result<Vec<RecordBatch>> {
    let ext = file_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "parquet" {
        let file = File::open(file_path).with_context(|| format!("Failed to open parquet: {}", file_path.display()))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let reader = builder.build()?;
        let mut batches = Vec::new();
        for batch in reader { batches.push(batch?); }
        return Ok(batches);
    }
    if ext == "arrow" {
        let file = File::open(file_path)?;
        if let Ok(reader) = ArrowStreamReader::try_new(file, None) {
            let mut batches = Vec::new();
            for batch in reader { batches.push(batch?); }
            return Ok(batches);
        }
        let file = File::open(file_path)?;
        let reader = ArrowFileReader::try_new(file, None)?;
        let mut batches = Vec::new();
        for batch in reader { batches.push(batch?); }
        return Ok(batches);
    }
    Err(anyhow!("Unsupported Hugging Face data file: {}", file_path.display()))
}

fn get_string_value(arr: &dyn Array, row: usize) -> Option<String> {
    if arr.is_null(row) { return None; }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() { return Some(a.value(row).to_string()); }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() { return Some(a.value(row).to_string()); }
    None
}

fn get_binary_value(arr: &dyn Array, row: usize) -> Option<Vec<u8>> {
    if arr.is_null(row) { return None; }
    if let Some(a) = arr.as_any().downcast_ref::<BinaryArray>() { return Some(a.value(row).to_vec()); }
    if let Some(a) = arr.as_any().downcast_ref::<LargeBinaryArray>() { return Some(a.value(row).to_vec()); }
    None
}

fn get_u32_value(arr: &dyn Array, row: usize) -> Option<u32> {
    if arr.is_null(row) { return None; }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() { return Some(a.value(row)); }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() { return Some(a.value(row) as u32); }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() { return u32::try_from(a.value(row)).ok(); }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() { return u32::try_from(a.value(row)).ok(); }
    None
}

fn get_f32_value(arr: &dyn Array, row: usize) -> Option<f32> {
    if arr.is_null(row) { return None; }
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() { return Some(a.value(row)); }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() { return Some(a.value(row) as f32); }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() { return Some(a.value(row) as f32); }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() { return Some(a.value(row) as f32); }
    None
}

fn get_i64_value(arr: &dyn Array, row: usize) -> Option<i64> {
    if arr.is_null(row) { return None; }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() { return Some(a.value(row)); }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() { return Some(a.value(row) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() { return Some(a.value(row) as i64); }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() { return Some(a.value(row) as i64); }
    None
}

fn get_list_slice(arr: &dyn Array, row: usize) -> Option<ArrayRef> {
    if arr.is_null(row) { return None; }
    if let Some(list) = arr.as_any().downcast_ref::<ListArray>() { return Some(list.value(row)); }
    if let Some(list) = arr.as_any().downcast_ref::<LargeListArray>() { return Some(list.value(row)); }
    None
}

fn extract_f32_vec(arr: &dyn Array) -> Vec<f32> {
    (0..arr.len()).filter_map(|i| get_f32_value(arr, i)).collect()
}

fn extract_nested_f32_vecs(arr: &dyn Array) -> Vec<Vec<f32>> {
    (0..arr.len()).map(|i| get_list_slice(arr, i).map(|inner| extract_f32_vec(inner.as_ref())).unwrap_or_default()).collect()
}

fn extract_triple_f32_vecs(arr: &dyn Array) -> Vec<Vec<Vec<f32>>> {
    (0..arr.len()).map(|i| get_list_slice(arr, i).map(|inner| extract_nested_f32_vecs(inner.as_ref())).unwrap_or_default()).collect()
}

fn extract_categories(arr: &dyn Array, hf_names: &[String]) -> Vec<(u64, String)> {
    let mut out = Vec::with_capacity(arr.len());
    for i in 0..arr.len() {
        if let Some(idx) = get_i64_value(arr, i) {
            let id = idx.max(0) as u64;
            let name = hf_names.get(id as usize).cloned().unwrap_or_else(|| format!("class_{}", id));
            out.push((id, name));
        } else if let Some(s) = get_string_value(arr, i) {
            out.push((u64::MAX, s));
        } else {
            out.push((0, "class_0".to_string()));
        }
    }
    out
}

fn guess_image_ext(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) { "png" }
    else if bytes.starts_with(b"RIFF") && bytes.len() > 12 && &bytes[8..12] == b"WEBP" { "webp" }
    else if bytes.starts_with(b"GIF") { "gif" }
    else if bytes.starts_with(b"BM") { "bmp" }
    else { "jpg" }
}

fn find_col<'a>(batch: &'a RecordBatch, names: &[&str]) -> Option<&'a ArrayRef> {
    let schema = batch.schema();
    for &name in names {
        if let Ok(idx) = schema.index_of(name) { return Some(batch.column(idx)); }
    }
    None
}

fn find_struct_field<'a>(st: &'a StructArray, names: &[&str]) -> Option<&'a ArrayRef> {
    for &name in names {
        if let Some(col) = st.column_by_name(name) { return Some(col); }
    }
    None
}

pub fn parse_huggingface_dataset(root: &Path, files: &[String]) -> Result<UnifiedDataset> {
    let cache_dir = root.join(".hf_images");
    let hf_names = load_hf_class_names(root);
    let mut images = Vec::new();
    let mut category_by_name: HashMap<String, Category> = HashMap::new();
    let mut next_cat_id = 0u64;

    for (idx, name) in hf_names.iter().enumerate() {
        category_by_name.entry(name.clone()).or_insert_with(|| Category {
            id: idx as u64,
            name: name.clone(),
            supercategory: None,
            color: generate_color(idx),
            keypoint_names: None,
            skeleton: None,
        });
        next_cat_id = next_cat_id.max(idx as u64 + 1);
    }

    let mut next_ann_id = 0u64;

    for file_str in files {
        let file_path = PathBuf::from(file_str);
        let batches = read_record_batches(&file_path)?;

        for batch in batches {
            let num_rows = batch.num_rows();
            let image_col = find_col(&batch, &["image", "img"]);
            let width_col = find_col(&batch, &["width"]);
            let height_col = find_col(&batch, &["height"]);
            let fname_col = find_col(&batch, &["file_name", "filename", "image_name"]);
            let objects_col = find_col(&batch, &["objects", "annotations"]);
            let flat_bbox_col = find_col(&batch, &["bbox", "bboxes", "boxes"]);
            let flat_cat_col = find_col(&batch, &["category", "categories", "category_id", "label", "labels"]);

            for row in 0..num_rows {
                let img_id = images.len() as u64;
                let mut embedded_bytes: Option<Vec<u8>> = None;
                let mut rel_path: Option<String> = None;

                if let Some(col) = image_col {
                    if let Some(st) = col.as_any().downcast_ref::<StructArray>() {
                        if !st.is_null(row) {
                            if let Some(b_col) = st.column_by_name("bytes") {
                                embedded_bytes = get_binary_value(b_col.as_ref(), row);
                            }
                            if let Some(p_col) = st.column_by_name("path") {
                                rel_path = get_string_value(p_col.as_ref(), row);
                            }
                        }
                    } else if let Some(bytes) = get_binary_value(col.as_ref(), row) {
                        embedded_bytes = Some(bytes);
                    } else if let Some(p) = get_string_value(col.as_ref(), row) {
                        rel_path = Some(p);
                    }
                }

                let explicit_fname = fname_col.and_then(|c| get_string_value(c.as_ref(), row));
                let fallback_name = format!("hf_{:06}.{}", img_id, embedded_bytes.as_deref().map(guess_image_ext).unwrap_or("jpg"));
                // File names come from untrusted parquet/arrow columns: keep a single safe
                // component so the cache write below cannot traverse out of `.hf_images`.
                let mut file_name = crate::workspace::safe_path::sanitize_file_name(
                    explicit_fname
                        .or_else(|| rel_path.clone())
                        .unwrap_or_default()
                        .as_str(),
                    &fallback_name,
                );

                let mut source_path = String::new();
                let mut dims_from_bytes: Option<(u32, u32)> = None;

                if let Some(bytes) = embedded_bytes {
                    if !bytes.is_empty() {
                        if let Ok(reader) = image::io::Reader::new(std::io::Cursor::new(&bytes)).with_guessed_format() {
                            if let Ok(d) = reader.into_dimensions() { dims_from_bytes = Some(d); }
                        }
                        fs::create_dir_all(&cache_dir)?;
                        let out_img = cache_dir.join(format!("{:06}_{}", img_id, file_name));
                        if !out_img.exists() { let _ = fs::write(&out_img, &bytes); }
                        source_path = out_img.to_string_lossy().to_string();
                    }
                } else if let Some(p) = rel_path {
                    let direct = PathBuf::from(&p);
                    let candidate = if direct.is_file() { direct } else { root.join(&p) };
                    if candidate.is_file() {
                        if let Ok(reader) = image::io::Reader::open(&candidate).and_then(|r| r.with_guessed_format()) {
                            if let Ok(d) = reader.into_dimensions() { dims_from_bytes = Some(d); }
                        }
                        source_path = candidate.to_string_lossy().to_string();
                    }
                }

                if Path::new(&file_name).extension().is_none() { file_name.push_str(".jpg"); }

                let width = width_col.and_then(|c| get_u32_value(c.as_ref(), row)).filter(|&w| w > 0)
                    .or_else(|| dims_from_bytes.map(|(w, _)| w)).unwrap_or(640);
                let height = height_col.and_then(|c| get_u32_value(c.as_ref(), row)).filter(|&h| h > 0)
                    .or_else(|| dims_from_bytes.map(|(_, h)| h)).unwrap_or(480);

                let mut bboxes: Vec<Vec<f32>> = Vec::new();
                let mut cats: Vec<(u64, String)> = Vec::new();
                let mut areas: Vec<f32> = Vec::new();
                let mut segs: Vec<Vec<Vec<f32>>> = Vec::new();
                let mut obbs: Vec<Vec<f32>> = Vec::new();
                let mut kpts_list: Vec<Vec<f32>> = Vec::new();

                if let Some(col) = objects_col {
                    if let Some(st) = col.as_any().downcast_ref::<StructArray>() {
                        if !st.is_null(row) {
                            if let Some(c) = find_struct_field(st, &["bbox", "bboxes", "boxes"]).and_then(|c| get_list_slice(c.as_ref(), row)) {
                                bboxes = extract_nested_f32_vecs(c.as_ref());
                            }
                            if let Some(c) = find_struct_field(st, &["category", "categories", "category_id", "label", "labels"]).and_then(|c| get_list_slice(c.as_ref(), row)) {
                                cats = extract_categories(c.as_ref(), &hf_names);
                            }
                            if let Some(c) = find_struct_field(st, &["area", "areas"]).and_then(|c| get_list_slice(c.as_ref(), row)) {
                                areas = extract_f32_vec(c.as_ref());
                            }
                            if let Some(c) = find_struct_field(st, &["segmentation", "polygons"]).and_then(|c| get_list_slice(c.as_ref(), row)) {
                                segs = extract_triple_f32_vecs(c.as_ref());
                            }
                            if let Some(c) = find_struct_field(st, &["obb"]).and_then(|c| get_list_slice(c.as_ref(), row)) {
                                obbs = extract_nested_f32_vecs(c.as_ref());
                            }
                            if let Some(c) = find_struct_field(st, &["keypoints"]).and_then(|c| get_list_slice(c.as_ref(), row)) {
                                kpts_list = extract_nested_f32_vecs(c.as_ref());
                            }
                        }
                    }
                } else {
                    if let Some(c) = flat_bbox_col.and_then(|c| get_list_slice(c.as_ref(), row)) {
                        bboxes = extract_nested_f32_vecs(c.as_ref());
                    }
                    if let Some(c) = flat_cat_col.and_then(|c| get_list_slice(c.as_ref(), row)) {
                        cats = extract_categories(c.as_ref(), &hf_names);
                    }
                }

                let obj_count = bboxes.len().max(obbs.len()).max(segs.len());
                let mut annotations = Vec::with_capacity(obj_count);

                for i in 0..obj_count {
                    let (raw_id, cat_name) = cats.get(i).cloned().unwrap_or_else(|| (0, "class_0".to_string()));
                    let cat_id = if let Some(existing) = category_by_name.get(&cat_name) {
                        existing.id
                    } else {
                        let assigned = if raw_id != u64::MAX && !category_by_name.values().any(|c| c.id == raw_id) {
                            raw_id
                        } else {
                            let id = next_cat_id;
                            next_cat_id += 1;
                            id
                        };
                        next_cat_id = next_cat_id.max(assigned + 1);
                        category_by_name.insert(cat_name.clone(), Category {
                            id: assigned, name: cat_name, supercategory: None,
                            color: generate_color(assigned as usize), keypoint_names: None, skeleton: None,
                        });
                        assigned
                    };

                    let seg = segs.get(i).cloned()
                        .map(|polys| polys.into_iter().filter(|p| p.len() >= 6).collect::<Vec<_>>())
                        .filter(|polys| !polys.is_empty());

                    let obb = obbs.get(i).and_then(|v| if v.len() == 8 {
                        Some([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]])
                    } else { None });

                    let keypoints = kpts_list.get(i).and_then(|v| {
                        if v.len() >= 3 && v.len() % 3 == 0 {
                            let kps: Vec<Keypoint> = v.chunks_exact(3).map(|c| Keypoint {
                                x: c[0], y: c[1], visibility: c[2].round().clamp(0.0, 2.0) as u8,
                            }).collect();
                            if kps.is_empty() { None } else { Some(kps) }
                        } else { None }
                    });

                    let bbox = if let Some(b) = bboxes.get(i).filter(|b| b.len() >= 4) {
                        let max_c = b[0].abs().max(b[1].abs()).max(b[2].abs()).max(b[3].abs());
                        if max_c <= 1.01 && width > 2 && height > 2 {
                            BBox::new(b[0] * width as f32, b[1] * height as f32, b[2] * width as f32, b[3] * height as f32)
                        } else {
                            BBox::new(b[0], b[1], b[2], b[3])
                        }
                    } else if let Some(o) = obb {
                        BBox::from_points(&[(o[0], o[1]), (o[2], o[3]), (o[4], o[5]), (o[6], o[7])])
                    } else if let Some(polys) = &seg {
                        let pts: Vec<(f32, f32)> = polys.iter().flat_map(|p| p.chunks_exact(2).map(|c| (c[0], c[1]))).collect();
                        BBox::from_points(&pts)
                    } else {
                        BBox::new(0.0, 0.0, 0.0, 0.0)
                    };

                    let area = areas.get(i).copied().filter(|&a| a > 0.0).unwrap_or_else(|| {
                        if let Some(polys) = &seg { polys.iter().map(|p| polygon_area(p)).sum() }
                        else if let Some(o) = &obb { polygon_area(o) }
                        else { (bbox.width * bbox.height).max(0.0) }
                    });

                    annotations.push(UnifiedAnnotation {
                        id: next_ann_id, image_id: img_id, category_id: cat_id,
                        bbox, segmentation: seg, obb, keypoints, area, iscrowd: false,
                        is_draft: false, confidence: None,
                    });
                    next_ann_id += 1;
                }

                images.push(UnifiedImage {
                    id: img_id, file_name, width, height, annotations,
                    source_format: DetectedFormat::HuggingFace { files: files.to_vec() },
                    source_path,
                });
            }
        }
    }

    let mut categories: Vec<Category> = category_by_name.into_values().collect();
    categories.sort_by_key(|c| c.id);
    let task_type = infer_task_type(&images);
    let kpt_shape = infer_kpt_shape(&images);

    Ok(UnifiedDataset {
        info: DatasetInfo { task_type, kpt_shape, ..DatasetInfo::default() },
        images,
        categories,
    })
}

pub fn write_huggingface_dataset(dataset: &UnifiedDataset, output_dir: &Path) -> Result<()> {
    let data_dir = output_dir.join("data");
    fs::create_dir_all(&data_dir)?;

    let cat_id_to_idx: HashMap<u64, i64> = dataset
        .categories
        .iter()
        .enumerate()
        .map(|(idx, c)| (c.id, idx as i64))
        .collect();

    let mut image_id_builder = UInt64Builder::new();
    let mut width_builder = UInt32Builder::new();
    let mut height_builder = UInt32Builder::new();

    let image_fields = Fields::from(vec![
        Field::new("bytes", DataType::Binary, true),
        Field::new("path", DataType::Utf8, true),
    ]);
    let mut image_struct_builder = StructBuilder::new(
        image_fields.clone(),
        vec![Box::new(BinaryBuilder::new()), Box::new(StringBuilder::new())],
    );

    let objects_fields = Fields::from(vec![
        Field::new("id", DataType::List(Arc::new(Field::new("item", DataType::UInt64, true))), true),
        Field::new("area", DataType::List(Arc::new(Field::new("item", DataType::Float32, true))), true),
        Field::new("bbox", DataType::List(Arc::new(Field::new("item", DataType::List(Arc::new(Field::new("item", DataType::Float32, true))), true))), true),
        Field::new("category", DataType::List(Arc::new(Field::new("item", DataType::Int64, true))), true),
        Field::new("segmentation", DataType::List(Arc::new(Field::new("item", DataType::List(Arc::new(Field::new("item", DataType::List(Arc::new(Field::new("item", DataType::Float32, true))), true))), true))), true),
        Field::new("obb", DataType::List(Arc::new(Field::new("item", DataType::List(Arc::new(Field::new("item", DataType::Float32, true))), true))), true),
        Field::new("keypoints", DataType::List(Arc::new(Field::new("item", DataType::List(Arc::new(Field::new("item", DataType::Float32, true))), true))), true),
    ]);

    let mut objects_struct_builder = StructBuilder::new(
        objects_fields.clone(),
        vec![
            Box::new(ListBuilder::new(UInt64Builder::new())),
            Box::new(ListBuilder::new(Float32Builder::new())),
            Box::new(ListBuilder::new(ListBuilder::new(Float32Builder::new()))),
            Box::new(ListBuilder::new(Int64Builder::new())),
            Box::new(ListBuilder::new(ListBuilder::new(ListBuilder::new(Float32Builder::new())))),
            Box::new(ListBuilder::new(ListBuilder::new(Float32Builder::new()))),
            Box::new(ListBuilder::new(ListBuilder::new(Float32Builder::new()))),
        ],
    );

    for img in &dataset.images {
        image_id_builder.append_value(img.id);
        width_builder.append_value(img.width);
        height_builder.append_value(img.height);

        let clean_path = img.source_path.strip_prefix("file://").unwrap_or(&img.source_path);
        let raw_bytes = fs::read(clean_path).ok();
        {
            let b_builder = image_struct_builder.field_builder::<BinaryBuilder>(0).unwrap();
            if let Some(b) = raw_bytes { b_builder.append_value(b); } else { b_builder.append_null(); }
        }
        {
            let p_builder = image_struct_builder.field_builder::<StringBuilder>(1).unwrap();
            p_builder.append_value(&img.file_name);
        }
        image_struct_builder.append(true);

        {
            let ids = objects_struct_builder.field_builder::<ListBuilder<UInt64Builder>>(0).unwrap();
            for ann in &img.annotations { ids.values().append_value(ann.id); }
            ids.append(true);
        }
        {
            let areas = objects_struct_builder.field_builder::<ListBuilder<Float32Builder>>(1).unwrap();
            for ann in &img.annotations { areas.values().append_value(ann.area); }
            areas.append(true);
        }
        {
            let bboxes = objects_struct_builder.field_builder::<ListBuilder<ListBuilder<Float32Builder>>>(2).unwrap();
            for ann in &img.annotations {
                let inner = bboxes.values();
                inner.values().append_value(ann.bbox.x);
                inner.values().append_value(ann.bbox.y);
                inner.values().append_value(ann.bbox.width);
                inner.values().append_value(ann.bbox.height);
                inner.append(true);
            }
            bboxes.append(true);
        }
        {
            let cats = objects_struct_builder.field_builder::<ListBuilder<Int64Builder>>(3).unwrap();
            for ann in &img.annotations {
                let idx = cat_id_to_idx.get(&ann.category_id).copied().unwrap_or(ann.category_id as i64);
                cats.values().append_value(idx);
            }
            cats.append(true);
        }
        {
            let segs = objects_struct_builder.field_builder::<ListBuilder<ListBuilder<ListBuilder<Float32Builder>>>>(4).unwrap();
            for ann in &img.annotations {
                let polys_builder = segs.values();
                if let Some(polys) = &ann.segmentation {
                    for poly in polys {
                        let pts = polys_builder.values();
                        for &coord in poly { pts.values().append_value(coord); }
                        pts.append(true);
                    }
                }
                polys_builder.append(true);
            }
            segs.append(true);
        }
        {
            let obbs = objects_struct_builder.field_builder::<ListBuilder<ListBuilder<Float32Builder>>>(5).unwrap();
            for ann in &img.annotations {
                let inner = obbs.values();
                if let Some(o) = &ann.obb {
                    for &coord in o { inner.values().append_value(coord); }
                }
                inner.append(true);
            }
            obbs.append(true);
        }
        {
            let kpts = objects_struct_builder.field_builder::<ListBuilder<ListBuilder<Float32Builder>>>(6).unwrap();
            for ann in &img.annotations {
                let inner = kpts.values();
                if let Some(klist) = &ann.keypoints {
                    for kp in klist {
                        inner.values().append_value(kp.x);
                        inner.values().append_value(kp.y);
                        inner.values().append_value(kp.visibility as f32);
                    }
                }
                inner.append(true);
            }
            kpts.append(true);
        }

        objects_struct_builder.append(true);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("image_id", DataType::UInt64, false),
        Field::new("image", DataType::Struct(image_fields), false),
        Field::new("width", DataType::UInt32, false),
        Field::new("height", DataType::UInt32, false),
        Field::new("objects", DataType::Struct(objects_fields), false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(image_id_builder.finish()),
            Arc::new(image_struct_builder.finish()),
            Arc::new(width_builder.finish()),
            Arc::new(height_builder.finish()),
            Arc::new(objects_struct_builder.finish()),
        ],
    )?;

    let parquet_path = data_dir.join("train-00000-of-00001.parquet");
    let file = File::create(&parquet_path)?;
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;

    let class_names: Vec<String> = dataset.categories.iter().map(|c| c.name.clone()).collect();
    let task_type = infer_task_type(&dataset.images);
    let kpt_shape = dataset.info.kpt_shape.or_else(|| infer_kpt_shape(&dataset.images));

    let dataset_info = serde_json::json!({
        "dataset_name": dataset.info.name,
        "task_type": task_type,
        "kpt_shape": kpt_shape,
        "features": {
            "image_id": { "dtype": "uint64", "_type": "Value" },
            "image": { "_type": "Image" },
            "width": { "dtype": "uint32", "_type": "Value" },
            "height": { "dtype": "uint32", "_type": "Value" },
            "objects": {
                "feature": {
                    "id": { "dtype": "uint64", "_type": "Value" },
                    "area": { "dtype": "float32", "_type": "Value" },
                    "bbox": { "feature": { "dtype": "float32", "_type": "Value" }, "length": 4, "_type": "Sequence" },
                    "category": { "names": class_names, "_type": "ClassLabel" }
                },
                "_type": "Sequence"
            }
        }
    });
    fs::write(output_dir.join("dataset_info.json"), serde_json::to_string_pretty(&dataset_info)?)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::unified::TaskType;
    use arrow_ipc::writer::StreamWriter;

    #[test]
    fn huggingface_parquet_and_arrow_roundtrip_preserves_seg_obb_pose() {
        let dir = std::env::temp_dir().join(format!("dm_hf_rt_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        let img_path = dir.join("sample.jpg");
        let img = image::RgbImage::from_pixel(100, 80, image::Rgb([30, 60, 90]));
        img.save(&img_path).unwrap();

        let ds = UnifiedDataset {
            info: DatasetInfo {
                name: "hf_test".to_string(),
                path: dir.to_string_lossy().to_string(),
                total_images: 1,
                total_annotations: 2,
                class_distribution: HashMap::new(),
                task_type: TaskType::Mixed,
                kpt_shape: Some([2, 3]),
            },
            images: vec![UnifiedImage {
                id: 0,
                file_name: "sample.jpg".to_string(),
                width: 100,
                height: 80,
                annotations: vec![
                    UnifiedAnnotation {
                        id: 0, image_id: 0, category_id: 0,
                        bbox: BBox::new(10.0, 10.0, 40.0, 30.0),
                        segmentation: Some(vec![vec![10.0, 10.0, 50.0, 10.0, 50.0, 40.0, 10.0, 40.0]]),
                        obb: None, keypoints: None, area: 1200.0, iscrowd: false,
                        is_draft: false, confidence: None,
                    },
                    UnifiedAnnotation {
                        id: 1, image_id: 0, category_id: 1,
                        bbox: BBox::new(20.0, 20.0, 30.0, 30.0),
                        segmentation: None,
                        obb: Some([20.0, 20.0, 50.0, 20.0, 50.0, 50.0, 20.0, 50.0]),
                        keypoints: Some(vec![
                            Keypoint { x: 25.0, y: 25.0, visibility: 2 },
                            Keypoint { x: 45.0, y: 45.0, visibility: 1 },
                        ]),
                        area: 900.0, iscrowd: false,
                        is_draft: false, confidence: None,
                    },
                ],
                source_format: DetectedFormat::Unknown,
                source_path: img_path.to_string_lossy().to_string(),
            }],
            categories: vec![
                Category { id: 0, name: "car".to_string(), supercategory: None, color: "#3B82F6".to_string(), keypoint_names: None, skeleton: None },
                Category { id: 1, name: "person".to_string(), supercategory: None, color: "#EF4444".to_string(), keypoint_names: None, skeleton: None },
            ],
        };

        let out = dir.join("hf_out");
        write_huggingface_dataset(&ds, &out).unwrap();
        let pq = out.join("data").join("train-00000-of-00001.parquet");
        assert!(pq.exists());
        assert!(out.join("dataset_info.json").exists());

        let parsed = parse_huggingface_dataset(&out, &[pq.to_string_lossy().to_string()]).unwrap();
        assert_eq!(parsed.images.len(), 1);
        assert_eq!(parsed.categories.len(), 2);
        assert_eq!(parsed.categories[0].name, "car");
        assert_eq!(parsed.categories[1].name, "person");
        assert_eq!(parsed.images[0].annotations.len(), 2);
        assert!(parsed.images[0].annotations[0].segmentation.is_some());
        assert!(parsed.images[0].annotations[1].obb.is_some());
        assert_eq!(parsed.images[0].annotations[1].keypoints.as_ref().unwrap().len(), 2);

        let batches = read_record_batches(&pq).unwrap();
        let arrow_path = out.join("train.arrow");
        {
            let f = File::create(&arrow_path).unwrap();
            let mut sw = StreamWriter::try_new(f, &batches[0].schema()).unwrap();
            for b in &batches { sw.write(b).unwrap(); }
            sw.finish().unwrap();
        }
        let parsed_arrow = parse_huggingface_dataset(&out, &[arrow_path.to_string_lossy().to_string()]).unwrap();
        assert_eq!(parsed_arrow.images.len(), 1);
        assert_eq!(parsed_arrow.images[0].annotations.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }
}

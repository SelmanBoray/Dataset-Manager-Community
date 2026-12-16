//! End-to-end usage flows on a small synthetic dataset: scan -> convert to every
//! format -> rescan, and split / mix / augment / organize. These drive the same
//! library functions the Tauri commands call, so a failure here is a bug the
//! user would hit in the app.

use dataset_manager_lib::converter::pipeline::convert_dataset;
use dataset_manager_lib::formats::unified::UnifiedDataset;
use dataset_manager_lib::types::{ConvertOptions, DetectedFormat};
use dataset_manager_lib::workspace::scanner::scan_workspace;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("dm_usage_{}_{}", name, uuid::Uuid::new_v4()));
    fs::create_dir_all(&p).unwrap();
    p
}

fn write_png(path: &Path, w: u32, h: u32, seed: u32) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            ((x * 7 + seed * 31) % 256) as u8,
            ((y * 11 + seed * 17) % 256) as u8,
            (((x ^ y) * 13 + seed) % 256) as u8,
        ])
    });
    img.save(path).unwrap();
}

/// YOLO dataset with: two splits, a duplicate file name across splits, an
/// empty label file, an image without a label file, a non-ASCII name with a
/// space, and a folder name with a space.
fn build_yolo(root: &Path) {
    fs::write(
        root.join("data.yaml"),
        "train: images/train\nval: images/val\nnc: 3\nnames: ['cat', 'dog', 'bird']\n",
    )
    .unwrap();
    let mk = |split: &str, stem: &str, w: u32, h: u32, seed: u32, label: Option<&str>| {
        write_png(&root.join(format!("images/{split}/{stem}.png")), w, h, seed);
        if let Some(l) = label {
            let lp = root.join(format!("labels/{split}/{stem}.txt"));
            fs::create_dir_all(lp.parent().unwrap()).unwrap();
            fs::write(lp, l).unwrap();
        }
    };
    // 64x48: cat box px (8,8,32,16) ; dog box px (40,24,16,16)
    mk("train", "img1", 64, 48, 1, Some("0 0.375 0.333333 0.5 0.333333\n1 0.75 0.666667 0.25 0.333333\n"));
    // 100x50: bird px (10,5,20,10)
    mk("train", "img2", 100, 50, 2, Some("2 0.2 0.2 0.2 0.2\n"));
    mk("train", "empty", 32, 32, 3, Some(""));
    mk("train", "nolabel", 40, 40, 4, None);
    // same name as train/img1 but a different image
    mk("val", "img1", 80, 60, 5, Some("1 0.5 0.5 0.25 0.5\n"));
    mk("val", "görüntü 5", 50, 40, 6, Some("0 0.5 0.5 0.4 0.5\n"));
}

type Canon = BTreeMap<(u32, u32), Vec<(String, i32, i32, i32, i32)>>;

/// Size-keyed canonical form: image size -> sorted (class, x, y, w, h) in
/// pixels rounded to integers. All synthetic images have distinct sizes.
fn canon(ds: &UnifiedDataset) -> Canon {
    let names: BTreeMap<u64, String> = ds.categories.iter().map(|c| (c.id, c.name.clone())).collect();
    let mut out = Canon::new();
    for img in &ds.images {
        let mut boxes: Vec<_> = img
            .annotations
            .iter()
            .map(|a| {
                (
                    names.get(&a.category_id).cloned().unwrap_or_else(|| format!("?{}", a.category_id)),
                    a.bbox.x.round() as i32,
                    a.bbox.y.round() as i32,
                    a.bbox.width.round() as i32,
                    a.bbox.height.round() as i32,
                )
            })
            .collect();
        boxes.sort();
        assert!(
            out.insert((img.width, img.height), boxes).is_none(),
            "two images with size {}x{} in {}",
            img.width,
            img.height,
            ds.info.path
        );
    }
    out
}

fn targets() -> Vec<(&'static str, DetectedFormat)> {
    vec![
        ("yolo", DetectedFormat::YOLO { classes_file: None }),
        ("coco", DetectedFormat::COCO { annotation_file: String::new() }),
        ("voc", DetectedFormat::VOC { annotations_dir: String::new() }),
        ("labelstudio", DetectedFormat::LabelStudio { json_file: String::new() }),
        ("tfrecord", DetectedFormat::TFRecord { record_files: vec![] }),
        ("huggingface", DetectedFormat::HuggingFace { files: vec![] }),
    ]
}

fn convert_and_rescan(src: UnifiedDataset, fmt: DetectedFormat, out: &Path) -> UnifiedDataset {
    let res = convert_dataset(
        src,
        fmt,
        out.to_string_lossy().to_string(),
        ConvertOptions { class_mapping: None, normalize_coordinates: None, output_dir: None, export_zip: None },
    )
    .expect("convert");
    scan_workspace(Path::new(&res.output_path), None).expect("rescan converted output")
}

#[test]
fn round_trip_every_format_preserves_images_boxes_and_classes() {
    let root = scratch("src ds");
    build_yolo(&root);
    let ds = scan_workspace(&root, None).expect("scan yolo");
    let listed: Vec<_> = ds.images.iter().map(|i| (i.file_name.clone(), i.source_path.clone(), i.width)).collect();
    assert_eq!(ds.images.len(), 6, "all images incl. empty/unlabelled must be listed once: {listed:#?} fmt={:?}", ds.images[0].source_format);
    let expected = canon(&ds);
    assert_eq!(expected[&(64, 48)], vec![("cat".into(), 8, 8, 32, 16), ("dog".into(), 40, 24, 16, 16)]);
    assert_eq!(expected[&(100, 50)], vec![("bird".into(), 10, 5, 20, 10)]);

    let mut failures = Vec::new();
    for (slug, fmt) in targets() {
        let out = root.parent().unwrap().join(format!("{}_{}", root.file_name().unwrap().to_string_lossy(), slug));
        let got = convert_and_rescan(ds.clone(), fmt, &out);
        let got_c = canon(&got);
        if got_c != expected {
            failures.push(format!("{slug}: expected {expected:?}\n got {got_c:?}"));
        }
        // and back to YOLO
        let back = convert_and_rescan(got, DetectedFormat::YOLO { classes_file: None }, &out.join("back"));
        let back_c = canon(&back);
        if back_c != expected {
            failures.push(format!("{slug}->yolo: expected {expected:?}\n got {back_c:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn source_ds(tag: &str) -> UnifiedDataset {
    let root = scratch(tag);
    build_yolo(&root);
    scan_workspace(&root, None).expect("scan yolo")
}

#[test]
fn split_keeps_every_image_once_and_is_deterministic() {
    use dataset_manager_lib::splitter::splitter::split_dataset_to_dir;
    use dataset_manager_lib::types::{SplitConfig, SplitRatios};
    let ds = source_ds("split");
    let n = ds.images.len();
    for strategy in ["Random", "Stratified", "BySource"] {
        let cfg = SplitConfig {
            ratios: SplitRatios { train: 0.5, val: 0.25, test: 0.25 },
            strategy: strategy.to_string(),
            output_formats: vec![DetectedFormat::YOLO { classes_file: None }],
            seed: 11,
            similarity_aware: false,
            similarity_hamming: None,
        };
        let out1 = scratch(&format!("split_out_{strategy}"));
        let out2 = scratch(&format!("split_out2_{strategy}"));
        let r1 = split_dataset_to_dir(ds.clone(), cfg.clone(), &out1).expect("split");
        let i = &r1.split_info;
        assert_eq!(i.train_count + i.val_count + i.test_count, n, "{strategy}: images lost or duplicated");
        // Tie-breaking once depended on HashMap order, so repeat a few times.
        for _ in 0..6 {
            let r2 = split_dataset_to_dir(ds.clone(), cfg.clone(), &out2).expect("split");
            assert_eq!(i.train_images, r2.split_info.train_images, "{strategy}: same seed, different split");
            assert_eq!(i.val_images, r2.split_info.val_images);
            let _ = fs::remove_dir_all(&out2);
        }
        let rescanned = scan_workspace(Path::new(&r1.output_path), None).expect("rescan split");
        assert_eq!(canon(&rescanned), canon(&ds), "{strategy}: split output differs from source");
    }
}

#[test]
fn mixing_two_sources_remaps_classes_by_name() {
    use dataset_manager_lib::mixer::mixer::mix_datasets_to_dir;
    use dataset_manager_lib::types::{MixConfig, MixSource};
    let a = scratch("mix_a");
    build_yolo(&a);
    // Second source: same class names in a different order plus a new class.
    let b = scratch("mix_b");
    fs::write(b.join("data.yaml"), "train: images/train\nnames: ['bird', 'fox', 'cat']\n").unwrap();
    write_png(&b.join("images/train/b1.png"), 90, 30, 9);
    fs::create_dir_all(b.join("labels/train")).unwrap();
    // bird px (9,3,18,6), fox px (45,15,9,6), cat px (0,0,9,3)
    fs::write(b.join("labels/train/b1.txt"), "0 0.2 0.2 0.2 0.2\n1 0.55 0.6 0.1 0.2\n2 0.05 0.05 0.1 0.1\n").unwrap();
    let sources = vec![
        MixSource { path: a.to_string_lossy().to_string(), weight: 1.0, max_samples: None },
        MixSource { path: b.to_string_lossy().to_string(), weight: 1.0, max_samples: None },
    ];
    let cfg = MixConfig {
        sources: sources.clone(),
        strategy: "Concatenate".to_string(),
        output_format: DetectedFormat::YOLO { classes_file: None },
        balance_classes: false,
    };
    let out = scratch("mix_out");
    let res = mix_datasets_to_dir(sources, cfg, &out, Some(3)).expect("mix");
    let mixed = scan_workspace(Path::new(&res.output_path), None).expect("rescan mix");
    let c = canon(&mixed);
    let mut expected = canon(&scan_workspace(&a, None).unwrap());
    expected.insert(
        (90, 30),
        vec![("bird".into(), 9, 3, 18, 6), ("cat".into(), 0, 0, 9, 3), ("fox".into(), 45, 15, 9, 6)],
    );
    assert_eq!(c, expected);
}

#[test]
fn horizontal_flip_mirrors_boxes() {
    use dataset_manager_lib::augment::pipeline::run_augmentation;
    use dataset_manager_lib::types::{AugmentOp, AugmentPipeline};
    let ds = source_ds("aug");
    let mut params = std::collections::HashMap::new();
    params.insert("horizontal".to_string(), serde_json::json!(true));
    params.insert("vertical".to_string(), serde_json::json!(false));
    let pipeline = AugmentPipeline {
        operations: vec![AugmentOp { op_type: "Flip".into(), params, probability: 1.0 }],
        seed: Some(1),
    };
    let out = scratch("aug_out");
    let res = run_augmentation(ds.clone(), pipeline, out.to_string_lossy().to_string()).expect("augment");
    let aug = scan_workspace(Path::new(&res.output_path), None).expect("rescan augment");
    let src = canon(&ds);
    // Every source image must appear flipped: x' = W - x - w.
    let mut flipped = Canon::new();
    for ((w, h), boxes) in &src {
        let mut b: Vec<_> = boxes.iter().map(|(c, x, y, bw, bh)| (c.clone(), *w as i32 - x - bw, *y, *bw, *bh)).collect();
        b.sort();
        flipped.insert((*w, *h), b);
    }
    let got = canon_multi(&aug);
    for (size, boxes) in &flipped {
        let variants = got.get(size).unwrap_or_else(|| panic!("no augmented image of size {size:?}"));
        assert!(variants.contains(boxes), "size {size:?}: expected flipped {boxes:?} in {variants:?}");
    }
}

/// Like `canon` but allows several images per size (augment output may keep originals).
fn canon_multi(ds: &UnifiedDataset) -> BTreeMap<(u32, u32), Vec<Vec<(String, i32, i32, i32, i32)>>> {
    let names: BTreeMap<u64, String> = ds.categories.iter().map(|c| (c.id, c.name.clone())).collect();
    let mut out: BTreeMap<(u32, u32), Vec<Vec<_>>> = BTreeMap::new();
    for img in &ds.images {
        let mut b: Vec<_> = img
            .annotations
            .iter()
            .map(|a| {
                (
                    names.get(&a.category_id).cloned().unwrap_or_default(),
                    a.bbox.x.round() as i32,
                    a.bbox.y.round() as i32,
                    a.bbox.width.round() as i32,
                    a.bbox.height.round() as i32,
                )
            })
            .collect();
        b.sort();
        out.entry((img.width, img.height)).or_default().push(b);
    }
    out
}

#[test]
fn organize_with_colliding_names_keeps_every_image() {
    use dataset_manager_lib::organizer::renamer::organize_dataset_to_dir;
    use dataset_manager_lib::types::OrganizeConfig;
    let ds = source_ds("org");
    for template in ["{original}", "{class}"] {
        let out = scratch("org_out");
        let cfg = OrganizeConfig {
            naming_template: template.to_string(),
            create_class_folders: false,
            conflict_strategy: "AutoRename".to_string(),
            dry_run: false,
        };
        let res = organize_dataset_to_dir(ds.clone(), cfg, &out).expect("organize");
        assert_eq!(res.affected_files, ds.images.len(), "{template}: {} skipped", res.skipped_files);
        let again = scan_workspace(Path::new(&res.output_path), None).expect("rescan organize");
        assert_eq!(canon(&again), canon(&ds), "{template}: organized output differs");
    }
}

/// COCO with 1-based, non-contiguous category ids, images in a subfolder and
/// an image without annotations.
fn build_coco(root: &Path) {
    write_png(&root.join("imgs/a b.png"), 60, 40, 21);
    write_png(&root.join("imgs/c.png"), 30, 70, 22);
    write_png(&root.join("imgs/none.png"), 20, 10, 23);
    let json = serde_json::json!({
        "images": [
            {"id": 1, "file_name": "imgs/a b.png", "width": 60, "height": 40},
            {"id": 2, "file_name": "imgs/c.png", "width": 30, "height": 70},
            {"id": 3, "file_name": "imgs/none.png", "width": 20, "height": 10}
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5, "bbox": [6, 4, 12, 8], "area": 96, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 9, "bbox": [30, 20, 30, 20], "area": 600, "iscrowd": 0},
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [0, 0, 15, 35], "area": 525, "iscrowd": 0}
        ],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 5, "name": "car"},
            {"id": 9, "name": "traffic light"}
        ]
    });
    fs::write(root.join("annotations.json"), serde_json::to_string_pretty(&json).unwrap()).unwrap();
}

#[test]
fn coco_with_sparse_one_based_ids_round_trips_through_every_format() {
    let root = scratch("coco src");
    build_coco(&root);
    let ds = scan_workspace(&root, None).expect("scan coco");
    let expected = canon(&ds);
    assert_eq!(ds.images.len(), 3);
    assert_eq!(
        expected[&(60, 40)],
        vec![("car".into(), 6, 4, 12, 8), ("traffic light".into(), 30, 20, 30, 20)]
    );
    let mut failures = Vec::new();
    for (slug, fmt) in targets() {
        let out = scratch(&format!("coco_{slug}"));
        let got = convert_and_rescan(ds.clone(), fmt, &out);
        let got_c = canon(&got);
        if got_c != expected {
            failures.push(format!("{slug}: expected {expected:?}\n got {got_c:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn rotation_keeps_boxes_inside_the_image() {
    use dataset_manager_lib::augment::pipeline::run_augmentation;
    use dataset_manager_lib::types::{AugmentOp, AugmentPipeline};
    let ds = source_ds("rot");
    let mut params = std::collections::HashMap::new();
    params.insert("degrees".to_string(), serde_json::json!(45));
    let pipeline = AugmentPipeline {
        operations: vec![AugmentOp { op_type: "Rotate".into(), params, probability: 1.0 }],
        seed: Some(5),
    };
    let out = scratch("rot_out");
    let res = run_augmentation(ds.clone(), pipeline, out.to_string_lossy().to_string()).expect("augment");
    let aug = scan_workspace(Path::new(&res.output_path), None).expect("rescan");
    assert!(aug.images.len() >= ds.images.len());
    for img in &aug.images {
        for a in &img.annotations {
            let b = a.bbox;
            assert!(
                b.x >= -0.5 && b.y >= -0.5 && b.x + b.width <= img.width as f32 + 0.5 && b.y + b.height <= img.height as f32 + 0.5,
                "{}: box {:?} outside {}x{}",
                img.file_name, b, img.width, img.height
            );
            assert!(b.width > 0.0 && b.height > 0.0, "{}: degenerate box {:?}", img.file_name, b);
        }
    }
}

# Dataset Manager — Community Edition

A fast, offline-first desktop application built with **Tauri v2**, **Rust**, and **React + TypeScript** for inspecting, cleaning, converting, organizing, mixing, augmenting, and splitting computer vision datasets.

## Supported Formats

| Format | Read | Write | Notes |
|--------|:----:|:-----:|-------|
| **YOLO** | ✅ | ✅ | Detection, Segmentation, OBB, Pose (`images/` + `labels/*.txt`, `classes.txt` / `data.yaml`, Roboflow/Ultralytics ZIP) |
| **COCO** | ✅ | ✅ | `annotations.json` / `instances.json` + `images/` |
| **Pascal VOC** | ✅ | ✅ | `Annotations/*.xml` + `JPEGImages/` |
| **Label Studio** | ✅ | ✅ | Tasks JSON export & import |
| **TFRecord** | ✅ | ✅ | Binary `tf.train.Example` (`*.tfrecord` + `label_map.pbtxt`) |
| **Hugging Face** | ✅ | ✅ | Parquet / Arrow (`*.parquet`, `*.arrow`, `dataset_info.json`) |

Also supports opening raw unlabeled image folders (`RawImages`) and `.zip` dataset archives directly.

## Core Features

- **Dashboard, Health & Quality Check**
  - Dataset metrics, sortable class distribution table, `data.yaml` / `classes.txt` label loader, and bounding box analytics (COCO size distribution, aspect ratios, spatial heatmap).
  - **Dataset Health Check**: Detects missing files, empty images, out-of-bounds or degenerate bounding boxes, exact duplicate files, and class imbalance with an overall health score.
  - **Visual Quality Analysis**: Perceptual near-duplicate clustering (dHash + local patch verification) and bbox-aware Laplacian blur detection with side-by-side comparison, blurry image review, and safe batch cleanup.
- **Explorer**
  - Fast cached thumbnail grid (`rayon` parallel generation), filename search, class/unlabeled/draft filtering, density controls (`S` / `M` / `L`), and SVG overlays for BBox, Segmentation, OBB, and Pose skeletons.
  - Interactive detail viewer with zoom/pan, bounding box move/resize, class editing, undo (`Ctrl+Z`), YOLO `.txt` disk sync, and batch deletion.
- **Converter**
  - Convert datasets between YOLO, COCO, Pascal VOC, Label Studio, TFRecord, and Hugging Face Parquet, with optional ZIP archive export.
- **Organizer**
  - Template-based batch renaming (`{class}`, `{index:06d}`, `{hash}`, `{date}`, `{original}`, `{ext}`), live rename preview, conflict resolution (`Skip`, `Overwrite`, `AutoRename`), dry-run mode, and optional class subfolders.
- **Mixer**
  - Combine multiple datasets with `Concatenate`, `Stratified`, or `Balanced` strategies, per-source weights/sample limits, and unified class mapping.
- **Augment**
  - Composable augmentation pipeline (`Flip`, `Rotate`, `Brightness`, `Contrast`, `Gaussian Noise`, `Gaussian Blur`) with geometry-aware label transforms, deterministic seeds, and live preview.
- **Splitter**
  - `Random`, `Stratified`, and `BySource` train/val/test splitting with optional **Similarity-Aware Data Leakage Protection** (dHash clustering) and multi-format export.
- **Desktop Shell & Auto-Updater**
  - Built on **Tauri v2** with `tauri-plugin-dialog`, `tauri-plugin-updater`, and `tauri-plugin-process` (in-app update check, download progress, and relaunch in Settings), light/dark/system themes, drag-and-drop workspace loading, operation history with undo, and 4 languages (`en`, `tr`, `zh`, `hi`).

## Development & Verification

### Prerequisites
- **Node.js** 18+
- **Rust** 1.75+ (via [rustup.rs](https://rustup.rs/))

### Commands

```bash
# Install frontend dependencies
npm install

# Type-check & build frontend
npx tsc --noEmit
npm run build

# Run Rust backend tests
cargo test --manifest-path src-tauri/Cargo.toml

# Run desktop app in development
npm run tauri:dev

# Build production desktop bundle
npm run tauri:build
```

## Project Structure

```text
src/
├── components/         # Sidebar, TopBar, StatusBar, ContextMenu, quality & analytics modals
├── hooks/              # Theme, Workspace, Dataset, OperationStatus, ShellHeader contexts
├── i18n/               # Translations (en, tr, zh, hi)
├── pages/              # Home, Dashboard, Explorer, Converter, Organizer, Mixer, Augment, Splitter, Settings
├── types/              # TypeScript interfaces synced with Rust types
└── utils/              # Settings & naming template helpers

src-tauri/
├── capabilities/       # Tauri v2 capability permissions
├── src/
│   ├── augment/        # Geometry-aware image & label augmentation
│   ├── converter/      # Format conversion pipeline + ZIP packaging
│   ├── formats/        # YOLO, COCO, VOC, Label Studio, TFRecord, Hugging Face parsers/writers
│   ├── mixer/          # Multi-dataset mixing & balancing
│   ├── organizer/      # Template renaming & directory structuring
│   ├── splitter/       # Train/val/test splitting & dHash leakage prevention
│   ├── workspace/      # Archive extraction, format detection, parallel scanning
│   ├── commands.rs     # Tauri IPC commands & health/quality engine
│   ├── quality.rs      # dHash perceptual similarity & Laplacian blur scoring
│   ├── types.rs        # Shared IPC structs
│   ├── lib.rs          # dataset_manager_lib crate root
│   └── main.rs         # Tauri v2 application entry point
├── Cargo.toml
└── tauri.conf.json
```

## License

MIT / Apache-2.0

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use dataset_manager_lib::commands;

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .invoke_handler(tauri::generate_handler![
            commands::pick_workspace,
            commands::detect_workspace_format,
            commands::prepare_workspace,
            commands::scan_workspace,
            commands::convert_format,
            commands::export_label_studio,
            commands::organize_files,
            commands::mix_datasets,
            commands::preview_augmentation,
            commands::run_augmentation,
            commands::split_dataset,
            commands::get_operation_history,
            commands::undo_last_operation,
            commands::generate_thumbnail,
            commands::generate_thumbnails_batch,
            commands::cancel_scan,
            commands::check_dataset_health,
            commands::analyze_dataset_quality,
            commands::delete_dataset_image,
            commands::delete_dataset_images,
            commands::update_image_annotations,
            commands::approve_image_drafts,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
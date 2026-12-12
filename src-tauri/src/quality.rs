use crate::formats::unified::BBox;
use anyhow::{Context, Result};
use image::imageops::{resize, FilterType};
use image::{DynamicImage, GrayImage, RgbImage};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

const MAX_SHARPNESS_DIM: u32 = 512;
const MIN_LUMA_STD: f64 = 6.0;
const THUMB_DIM: u32 = 24;
const THUMB_BYTES: usize = (THUMB_DIM as usize) * (THUMB_DIM as usize) * 3;
const PATCH_GRID: usize = 6;
const PATCH_DIM: usize = 4;

/// Compact visual signature combining a 64-bit structural dHash, luma standard deviation,
/// and a 24x24 RGB thumbnail for 2-stage local-patch duplicate verification.
#[derive(Debug, Clone, Default)]
pub struct VisualSignature {
    pub dhash: u64,
    pub luma_std: f64,
    /// 24x24 RGB thumbnail (24 * 24 * 3 = 1728 bytes) for local-patch verification.
    pub thumb_rgb: Vec<u8>,
}

fn to_rgb_cow(img: &DynamicImage) -> Cow<'_, RgbImage> {
    match img.as_rgb8() {
        Some(rgb) => Cow::Borrowed(rgb),
        None => Cow::Owned(img.to_rgb8()),
    }
}

fn compute_thumb_rgb(img: &DynamicImage) -> Vec<u8> {
    let rgb = to_rgb_cow(img);
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    resize(&*rgb, THUMB_DIM, THUMB_DIM, FilterType::Triangle).into_raw()
}

/// Returns `true` when `b` has finite coordinates and is at least `4x4` pixels.
pub fn is_valid_sharpness_bbox(b: &BBox) -> bool {
    b.x.is_finite()
        && b.y.is_finite()
        && b.width.is_finite()
        && b.height.is_finite()
        && b.width >= 4.0
        && b.height >= 4.0
}

fn to_luma_cow(img: &DynamicImage) -> Cow<'_, GrayImage> {
    match img.as_luma8() {
        Some(luma) => Cow::Borrowed(luma),
        None => Cow::Owned(img.to_luma8()),
    }
}

/// Strips `file:///` (preserving Windows drive letters like `C:/`) or `file://` URI prefixes
/// and returns a filesystem `PathBuf`.
pub fn clean_source_path(source_path: &str) -> PathBuf {
    let stripped = if let Some(rest) = source_path.strip_prefix("file:///") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            rest
        } else {
            source_path.strip_prefix("file://").unwrap_or(source_path)
        }
    } else {
        source_path.strip_prefix("file://").unwrap_or(source_path)
    };
    PathBuf::from(stripped)
}

/// Computes a bokeh-protected Laplacian variance sharpness score from an in-memory image.
///
/// Downscales images larger than 512px on their longest side, applies a 3x3 Gaussian pre-smooth,
/// and returns the maximum Laplacian variance across valid bounding boxes (or the full image if
/// no valid bounding box yields a region variance).
pub fn compute_sharpness_from_image(img: &DynamicImage, bboxes: &[BBox]) -> f64 {
    let luma = to_luma_cow(img);
    compute_sharpness_from_luma(&luma, bboxes)
}

fn compute_sharpness_from_luma(luma: &GrayImage, bboxes: &[BBox]) -> f64 {
    let (orig_w, orig_h) = luma.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return 0.0;
    }

    let working: Cow<'_, GrayImage> = if orig_w.max(orig_h) > MAX_SHARPNESS_DIM {
        let scale = MAX_SHARPNESS_DIM as f64 / orig_w.max(orig_h) as f64;
        let target_w = ((orig_w as f64 * scale).round() as u32).clamp(1, MAX_SHARPNESS_DIM);
        let target_h = ((orig_h as f64 * scale).round() as u32).clamp(1, MAX_SHARPNESS_DIM);
        Cow::Owned(resize(luma, target_w, target_h, FilterType::Triangle))
    } else {
        Cow::Borrowed(luma)
    };

    let (new_w, new_h) = working.dimensions();
    if new_w < 3 || new_h < 3 {
        return 0.0;
    }

    let scale_x = new_w as f64 / orig_w as f64;
    let scale_y = new_h as f64 / orig_h as f64;
    let smoothed = gaussian_smooth_3x3(working.as_raw(), new_w, new_h);

    let max_bbox_var = bboxes
        .iter()
        .filter(|b| is_valid_sharpness_bbox(b))
        .filter_map(|b| {
            let bx0 = (b.x as f64 * scale_x).floor().clamp(0.0, new_w as f64) as u32;
            let by0 = (b.y as f64 * scale_y).floor().clamp(0.0, new_h as f64) as u32;
            let bx1 = ((b.x as f64 + b.width as f64) * scale_x)
                .ceil()
                .clamp(0.0, new_w as f64) as u32;
            let by1 = ((b.y as f64 + b.height as f64) * scale_y)
                .ceil()
                .clamp(0.0, new_h as f64) as u32;
            region_laplacian_variance(&smoothed, new_w, new_h, bx0, by0, bx1, by1)
        })
        .fold(None, |acc: Option<f64>, v| {
            Some(acc.map_or(v, |cur| cur.max(v)))
        });

    max_bbox_var.unwrap_or_else(|| {
        region_laplacian_variance(&smoothed, new_w, new_h, 0, 0, new_w, new_h).unwrap_or(0.0)
    })
}

/// Opens an image from disk and computes its bokeh-protected sharpness score.
pub fn compute_sharpness_score(path: &Path, bboxes: &[BBox]) -> Result<f64> {
    let img = image::open(path)
        .with_context(|| format!("Failed to open image for sharpness: {}", path.display()))?;
    Ok(compute_sharpness_from_image(&img, bboxes))
}

/// Computes a 64-bit horizontal difference hash (`dHash`) and 9x8 luma population
/// standard deviation from an in-memory image.
pub fn compute_dhash_from_image(img: &DynamicImage) -> (u64, f64) {
    let luma = to_luma_cow(img);
    compute_dhash_from_luma(&luma)
}

fn compute_dhash_from_luma(luma: &GrayImage) -> (u64, f64) {
    let (w, h) = luma.dimensions();
    if w == 0 || h == 0 {
        return (0, 0.0);
    }

    let small = resize(luma, 9, 8, FilterType::Triangle);
    let raw = small.as_raw();

    let sum: f64 = raw.iter().map(|&p| p as f64).sum();
    let mean = sum / 72.0;
    let var: f64 = raw
        .iter()
        .map(|&p| {
            let d = p as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / 72.0;
    let luma_std = var.sqrt();

    let mut hash = 0u64;
    for y in 0..8usize {
        let row = y * 9;
        for x in 0..8usize {
            if raw[row + x] > raw[row + x + 1] {
                hash |= 1u64 << (y * 8 + x);
            }
        }
    }

    (hash, luma_std)
}

/// Opens an image from disk and computes its `(dhash, luma_std)` tuple.
pub fn compute_dhash(path: &Path) -> Result<(u64, f64)> {
    let img = image::open(path)
        .with_context(|| format!("Failed to open image for dHash: {}", path.display()))?;
    Ok(compute_dhash_from_image(&img))
}

/// Computes a `VisualSignature` (64-bit dHash, 9x8 luma std, and 24x24 RGB thumbnail)
/// from an in-memory image.
pub fn compute_visual_signature_from_image(img: &DynamicImage) -> VisualSignature {
    let luma = to_luma_cow(img);
    let (dhash, luma_std) = compute_dhash_from_luma(&luma);
    let thumb_rgb = compute_thumb_rgb(img);
    VisualSignature {
        dhash,
        luma_std,
        thumb_rgb,
    }
}

/// Opens an image from disk and computes its `VisualSignature`.
pub fn compute_visual_signature(path: &Path) -> Result<VisualSignature> {
    let img = image::open(path)
        .with_context(|| format!("Failed to open image for visual signature: {}", path.display()))?;
    Ok(compute_visual_signature_from_image(&img))
}

/// Opens an image once and returns `(VisualSignature, sharpness_score)`.
pub fn analyze_image_quality(path: &Path, bboxes: &[BBox]) -> Result<(VisualSignature, f64)> {
    let img = image::open(path)
        .with_context(|| format!("Failed to open image for quality analysis: {}", path.display()))?;
    let luma = to_luma_cow(&img);
    let (dhash, luma_std) = compute_dhash_from_luma(&luma);
    let thumb_rgb = compute_thumb_rgb(&img);
    let sharpness = compute_sharpness_from_luma(&luma, bboxes);
    Ok((
        VisualSignature {
            dhash,
            luma_std,
            thumb_rgb,
        },
        sharpness,
    ))
}

/// Performs 2-stage visual similarity verification:
/// - Stage 1 (O(1)): rejects pairs with dHash Hamming distance > `max_hamming`.
/// - Stage 2 (24x24 RGB Global + 6x6 Local-Patch Diff): divides the 24x24 RGB thumbnails into
///   36 non-overlapping 4x4 blocks, computes per-block MAE, global MAE, and 2nd highest block MAE
///   (`top2_block_mae`), rejecting pairs that exceed scaled thresholds.
///
/// Returns `Some(similarity_pct)` in `[0.0, 100.0]` when both stages pass, or `None` otherwise.
pub fn verify_visual_similarity(
    a: &VisualSignature,
    b: &VisualSignature,
    max_hamming: u32,
) -> Option<f32> {
    if (a.dhash ^ b.dhash).count_ones() > max_hamming {
        return None;
    }
    if a.thumb_rgb.len() != THUMB_BYTES || b.thumb_rgb.len() != THUMB_BYTES {
        return None;
    }

    let mut total_block_mae = 0.0_f32;
    let mut max1 = 0.0_f32;
    let mut max2 = 0.0_f32;
    let stride = THUMB_DIM as usize;
    let block_channels = (PATCH_DIM * PATCH_DIM * 3) as f32;

    for by in 0..PATCH_GRID {
        for bx in 0..PATCH_GRID {
            let mut sum: u32 = 0;
            for dy in 0..PATCH_DIM {
                let y = by * PATCH_DIM + dy;
                let row_offset = (y * stride + bx * PATCH_DIM) * 3;
                for dx in 0..PATCH_DIM {
                    let idx = row_offset + dx * 3;
                    sum += (a.thumb_rgb[idx] as i32 - b.thumb_rgb[idx] as i32).unsigned_abs();
                    sum += (a.thumb_rgb[idx + 1] as i32 - b.thumb_rgb[idx + 1] as i32)
                        .unsigned_abs();
                    sum += (a.thumb_rgb[idx + 2] as i32 - b.thumb_rgb[idx + 2] as i32)
                        .unsigned_abs();
                }
            }
            let block_mae = sum as f32 / block_channels;
            total_block_mae += block_mae;
            if block_mae >= max1 {
                max2 = max1;
                max1 = block_mae;
            } else if block_mae > max2 {
                max2 = block_mae;
            }
        }
    }

    let num_blocks = (PATCH_GRID * PATCH_GRID) as f32;
    let global_mae = total_block_mae / num_blocks;
    let top2_block_mae = max2;

    let max_global_mae = 5.0 + (max_hamming as f32) * 0.9;
    let max_local_mae = 10.0 + (max_hamming as f32) * 1.8;
    if global_mae > max_global_mae || top2_block_mae > max_local_mae {
        return None;
    }

    let sim =
        (100.0 * (1.0 - (0.45 * global_mae + 0.55 * top2_block_mae) / 255.0)).clamp(0.0, 100.0);
    Some(sim)
}

/// Groups near-duplicate images using non-chaining leader clustering with 2-stage verification.
///
/// Entries with `luma_std < 6.0` (flat/featureless images) are skipped. Each candidate is compared
/// against existing cluster leaders using `verify_visual_similarity`, joining the leader with the
/// highest similarity score whose cluster size is `< max_cluster_size`. Only clusters with at least
/// 2 members are returned as `(indices, avg_similarity_pct)`.
pub fn cluster_near_duplicates_verified(
    sigs: &[VisualSignature],
    max_hamming: u32,
    max_cluster_size: usize,
) -> Vec<(Vec<usize>, f32)> {
    let cap = max_cluster_size.max(1);
    let mut leaders: Vec<(usize, Vec<usize>, f32)> = Vec::new();

    for (idx, sig) in sigs.iter().enumerate() {
        if !(sig.luma_std >= MIN_LUMA_STD) {
            continue;
        }

        let best_leader = leaders
            .iter()
            .enumerate()
            .filter(|(_, (_, members, _))| members.len() < cap)
            .filter_map(|(leader_pos, (leader_sig_idx, _, _))| {
                verify_visual_similarity(sig, &sigs[*leader_sig_idx], max_hamming)
                    .map(|sim| (leader_pos, sim))
            })
            .max_by(|&(pos_a, sim_a), &(pos_b, sim_b)| {
                sim_a.total_cmp(&sim_b).then_with(|| pos_b.cmp(&pos_a))
            });

        if let Some((leader_pos, sim)) = best_leader {
            leaders[leader_pos].1.push(idx);
            leaders[leader_pos].2 += sim;
        } else {
            leaders.push((idx, vec![idx], 0.0));
        }
    }

    leaders
        .into_iter()
        .filter(|(_, members, _)| members.len() >= 2)
        .map(|(_, members, sim_sum)| {
            let avg_sim = sim_sum / (members.len() - 1) as f32;
            (members, avg_sim)
        })
        .collect()
}

/// Groups near-duplicate images using non-chaining leader clustering over `(dhash, luma_std)` pairs.
///
/// Entries with `luma_std < 6.0` (flat/featureless images) are skipped, and only clusters
/// containing at least 2 indices are returned.
pub fn cluster_near_duplicates(
    hashes: &[(u64, f64)],
    max_hamming: u32,
    max_cluster_size: usize,
) -> Vec<Vec<usize>> {
    let cap = max_cluster_size.max(1);
    let mut leaders: Vec<(u64, Vec<usize>)> = Vec::new();

    for (idx, &(h, luma_std)) in hashes.iter().enumerate() {
        if !(luma_std >= MIN_LUMA_STD) {
            continue;
        }

        let best_leader = leaders
            .iter()
            .enumerate()
            .filter(|(_, (_, members))| members.len() < cap)
            .filter_map(|(leader_idx, (leader_h, _))| {
                let dist = (h ^ *leader_h).count_ones();
                (dist <= max_hamming).then_some((leader_idx, dist))
            })
            .min_by_key(|&(_, dist)| dist);

        if let Some((leader_idx, _)) = best_leader {
            leaders[leader_idx].1.push(idx);
        } else {
            leaders.push((h, vec![idx]));
        }
    }

    leaders
        .into_iter()
        .map(|(_, members)| members)
        .filter(|members| members.len() >= 2)
        .collect()
}

fn gaussian_smooth_3x3(raw: &[u8], w: u32, h: u32) -> Vec<f32> {
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0 || hu == 0 {
        return Vec::new();
    }
    assert!(raw.len() >= wu * hu);

    const INV_16: f32 = 1.0 / 16.0;
    let mut smoothed = vec![0.0_f32; wu * hu];

    let smooth_border_pixel = |x: usize, y: usize| -> f32 {
        let ym1 = y.saturating_sub(1) * wu;
        let y0 = y * wu;
        let yp1 = (y + 1).min(hu - 1) * wu;
        let xm1 = x.saturating_sub(1);
        let xp1 = (x + 1).min(wu - 1);

        let sum = raw[ym1 + xm1] as u32
            + 2 * raw[ym1 + x] as u32
            + raw[ym1 + xp1] as u32
            + 2 * raw[y0 + xm1] as u32
            + 4 * raw[y0 + x] as u32
            + 2 * raw[y0 + xp1] as u32
            + raw[yp1 + xm1] as u32
            + 2 * raw[yp1 + x] as u32
            + raw[yp1 + xp1] as u32;
        sum as f32 * INV_16
    };

    for x in 0..wu {
        smoothed[x] = smooth_border_pixel(x, 0);
    }

    if hu > 2 {
        for y in 1..(hu - 1) {
            let r0 = &raw[(y - 1) * wu..y * wu];
            let r1 = &raw[y * wu..(y + 1) * wu];
            let r2 = &raw[(y + 1) * wu..(y + 2) * wu];
            let out = &mut smoothed[y * wu..(y + 1) * wu];

            out[0] = smooth_border_pixel(0, y);
            if wu > 2 {
                for x in 1..(wu - 1) {
                    let sum = r0[x - 1] as u32
                        + 2 * r0[x] as u32
                        + r0[x + 1] as u32
                        + 2 * r1[x - 1] as u32
                        + 4 * r1[x] as u32
                        + 2 * r1[x + 1] as u32
                        + r2[x - 1] as u32
                        + 2 * r2[x] as u32
                        + r2[x + 1] as u32;
                    out[x] = sum as f32 * INV_16;
                }
            }
            if wu > 1 {
                out[wu - 1] = smooth_border_pixel(wu - 1, y);
            }
        }
    }

    if hu > 1 {
        let y = hu - 1;
        let row_off = y * wu;
        for x in 0..wu {
            smoothed[row_off + x] = smooth_border_pixel(x, y);
        }
    }

    smoothed
}

fn region_laplacian_variance(
    smoothed: &[f32],
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> Option<f64> {
    if w < 3 || h < 3 {
        return None;
    }
    let x_start = x0.max(1);
    let x_end = x1.min(w - 1);
    let y_start = y0.max(1);
    let y_end = y1.min(h - 1);
    if x_end <= x_start || y_end <= y_start {
        return None;
    }

    let wu = w as usize;
    let xs = x_start as usize;
    let xe = x_end as usize;
    let mut count: usize = 0;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;

    for y in y_start as usize..y_end as usize {
        let prev = &smoothed[(y - 1) * wu..y * wu];
        let curr = &smoothed[y * wu..(y + 1) * wu];
        let next = &smoothed[(y + 1) * wu..(y + 2) * wu];
        for x in xs..xe {
            let c = curr[x];
            let t = prev[x];
            let b = next[x];
            let l = curr[x - 1];
            let r = curr[x + 1];
            let lap = (4.0_f32 * c - (t + b + l + r)) as f64;

            count += 1;
            let delta = lap - mean;
            mean += delta / count as f64;
            let delta2 = lap - mean;
            m2 += delta * delta2;
        }
    }

    if count < 4 {
        return None;
    }
    Some(m2 / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn clean_source_path_handles_uris_and_windows_drives() {
        assert_eq!(
            clean_source_path("file:///C:/datasets/img.jpg"),
            PathBuf::from("C:/datasets/img.jpg")
        );
        assert_eq!(
            clean_source_path("file://C:/datasets/img.jpg"),
            PathBuf::from("C:/datasets/img.jpg")
        );
        assert_eq!(
            clean_source_path("file:///tmp/datasets/img.jpg"),
            PathBuf::from("/tmp/datasets/img.jpg")
        );
        assert_eq!(
            clean_source_path("datasets/img.jpg"),
            PathBuf::from("datasets/img.jpg")
        );
    }

    #[test]
    fn dhash_matches_rescaled_and_rejects_flat_dark_images() {
        let mut structured = RgbImage::new(128, 128);
        for (x, y, px) in structured.enumerate_pixels_mut() {
            let v = (((x * 2 + y) % 256) as u8).saturating_add(((x / 16) * 12) as u8);
            *px = Rgb([v, v, v]);
        }
        let dyn_orig = DynamicImage::ImageRgb8(structured);
        let dyn_scaled = dyn_orig.resize_exact(64, 64, FilterType::Triangle);

        let (h1, std1) = compute_dhash_from_image(&dyn_orig);
        let (h2, std2) = compute_dhash_from_image(&dyn_scaled);
        assert!(std1 >= 6.0);
        assert!(std2 >= 6.0);
        assert!((h1 ^ h2).count_ones() <= 2);

        let flat_dark = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, Rgb([4, 4, 4])));
        let flat_dark_2 = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, Rgb([5, 5, 5])));
        let (hf1, stdf1) = compute_dhash_from_image(&flat_dark);
        let (hf2, stdf2) = compute_dhash_from_image(&flat_dark_2);
        assert!(stdf1 < 6.0);
        assert!(stdf2 < 6.0);

        let clusters = cluster_near_duplicates(&[(hf1, stdf1), (hf2, stdf2)], 5, 10);
        assert!(clusters.is_empty());
    }

    #[test]
    fn leader_clustering_prevents_chaining() {
        // h0 = 0b0000 (leader 0)
        // h1 = 0b0011 (dist 2 from h0 -> joins leader 0)
        // h2 = 0b1111 (dist 2 from h1, but dist 4 from leader h0 -> must NOT chain into leader 0)
        // h3 = 0b1110 (dist 1 from leader h2 -> joins leader 1)
        let hashes = vec![
            (0b0000_u64, 20.0),
            (0b0011_u64, 20.0),
            (0b1111_u64, 20.0),
            (0b1110_u64, 20.0),
        ];

        let clusters = cluster_near_duplicates(&hashes, 2, 10);
        assert_eq!(clusters, vec![vec![0, 1], vec![2, 3]]);
    }

    #[test]
    fn bbox_aware_sharpness_protects_sharp_subject_on_blurry_background() {
        let mut img = RgbImage::from_pixel(240, 240, Rgb([120, 120, 120]));
        // Crisp 8x8 blocks inside subject bbox [80..160, 80..160]
        for y in 80..160 {
            for x in 80..160 {
                let block_val = if ((x / 8) + (y / 8)) % 2 == 0 {
                    235
                } else {
                    20
                };
                img.put_pixel(x, y, Rgb([block_val, block_val, block_val]));
            }
        }
        let dyn_img = DynamicImage::ImageRgb8(img);

        let full_image_score = compute_sharpness_from_image(&dyn_img, &[]);
        let subject_bbox = BBox::new(80.0, 80.0, 80.0, 80.0);
        let bbox_score = compute_sharpness_from_image(&dyn_img, &[subject_bbox]);

        assert!(bbox_score > 50.0, "expected sharp subject score, got {bbox_score}");
        assert!(
            bbox_score > full_image_score * 3.0,
            "expected bbox score ({bbox_score}) to exceed diluted full-image score ({full_image_score})"
        );
    }

    #[test]
    fn downscaled_large_image_preserves_bokeh_sharpness_discrimination() {
        let mut img = RgbImage::from_pixel(720, 720, Rgb([120, 120, 120]));
        for y in 260..460 {
            for x in 260..460 {
                let block_val = if ((x / 10) + (y / 10)) % 2 == 0 {
                    240
                } else {
                    15
                };
                img.put_pixel(x, y, Rgb([block_val, block_val, block_val]));
            }
        }
        let dyn_img = DynamicImage::ImageRgb8(img);

        let full_score = compute_sharpness_from_image(&dyn_img, &[]);
        let subject_bbox = BBox::new(260.0, 260.0, 200.0, 200.0);
        let bbox_score = compute_sharpness_from_image(&dyn_img, &[subject_bbox]);

        assert!(bbox_score > 50.0, "expected high sharpness on downscaled subject, got {bbox_score}");
        assert!(
            bbox_score > full_score * 3.0,
            "expected downscaled bbox score ({bbox_score}) to exceed diluted full-image score ({full_score})"
        );
    }

    fn make_football_pitch_frame(players: &[(u32, u32, u32, u32, [u8; 3])]) -> RgbImage {
        let mut img = RgbImage::new(160, 120);
        for y in 0..120u32 {
            for x in 0..160u32 {
                let px = if y < 24 {
                    // Dark stadium roof with subtle structural trusses
                    if x % 20 < 2 {
                        Rgb([34, 38, 46])
                    } else {
                        Rgb([22, 26, 32])
                    }
                } else if y < 30 {
                    // Touchline perimeter advertising strip
                    if (x / 20) % 2 == 0 {
                        Rgb([165, 170, 178])
                    } else {
                        Rgb([135, 142, 152])
                    }
                } else {
                    // Green pitch with broadcast horizontal mowing stripes & smooth stadium sun gradient
                    let sun = (x * 56 / 160) as u8;
                    let stripe = if (y / 12) % 2 == 0 { 6u8 } else { 0u8 };
                    Rgb([
                        24u8.saturating_add(sun / 2).saturating_add(stripe / 2),
                        108u8.saturating_add(sun).saturating_add(stripe),
                        34u8.saturating_add(sun / 2).saturating_add(stripe / 2),
                    ])
                };
                img.put_pixel(x, y, px);
            }
        }

        // White scoreboard in upper-right stadium roof
        for y in 4..18u32 {
            for x in 110..150u32 {
                let is_digit = (8..14).contains(&y)
                    && (116..144).contains(&x)
                    && ((x - 116) / 4) % 2 == 0;
                let c = if is_digit {
                    Rgb([28, 30, 36])
                } else {
                    Rgb([240, 240, 240])
                };
                img.put_pixel(x, y, c);
            }
        }

        // White pitch markings (touchline, halfway line, center box)
        for x in 0..160u32 {
            img.put_pixel(x, 31, Rgb([225, 232, 225]));
            img.put_pixel(x, 118, Rgb([225, 232, 225]));
        }
        for y in 31..119u32 {
            img.put_pixel(80, y, Rgb([225, 232, 225]));
        }
        for x in 68..=92u32 {
            img.put_pixel(x, 66, Rgb([225, 232, 225]));
            img.put_pixel(x, 84, Rgb([225, 232, 225]));
        }
        for y in 66..=84u32 {
            img.put_pixel(68, y, Rgb([225, 232, 225]));
            img.put_pixel(92, y, Rgb([225, 232, 225]));
        }

        // Players (small moving rectangles on the pitch)
        for &(px, py, pw, ph, jersey) in players {
            for dy in 0..ph {
                for dx in 0..pw {
                    let x = px + dx;
                    let y = py + dy;
                    if x < 160 && y < 120 {
                        let c = if dy < 2 {
                            Rgb([45, 36, 32])
                        } else {
                            Rgb(jersey)
                        };
                        img.put_pixel(x, y, c);
                    }
                }
            }
        }

        img
    }

    #[test]
    fn fixed_camera_moved_players_are_not_clustered_as_duplicates() {
        let white_jersey = [245, 245, 245];
        let red_jersey = [225, 35, 35];

        let frame_a_rgb = make_football_pitch_frame(&[
            (36, 44, 7, 12, white_jersey),
            (62, 83, 10, 14, red_jersey),
            (115, 43, 10, 14, red_jersey),
        ]);
        let frame_b_rgb = make_football_pitch_frame(&[
            (142, 84, 7, 12, white_jersey),
            (8, 83, 10, 14, red_jersey),
            (88, 63, 10, 14, red_jersey),
        ]);

        // Frame A2: slightly brightness-shifted & rescaled near-duplicate of Frame A
        let mut frame_a_shifted = frame_a_rgb.clone();
        for px in frame_a_shifted.pixels_mut() {
            *px = Rgb([
                px[0].saturating_add(4),
                px[1].saturating_add(4),
                px[2].saturating_add(4),
            ]);
        }
        let dyn_a = DynamicImage::ImageRgb8(frame_a_rgb);
        let dyn_b = DynamicImage::ImageRgb8(frame_b_rgb);
        let dyn_a2 = DynamicImage::ImageRgb8(frame_a_shifted).resize_exact(
            144,
            108,
            FilterType::Triangle,
        );

        let sig_a = compute_visual_signature_from_image(&dyn_a);
        let sig_b = compute_visual_signature_from_image(&dyn_b);
        let sig_a2 = compute_visual_signature_from_image(&dyn_a2);

        // Naive dHash sees a small Hamming distance on the static pitch background
        assert!(
            (sig_a.dhash ^ sig_b.dhash).count_ones() <= 6,
            "expected static-pitch dHash distance <= 6, got {}",
            (sig_a.dhash ^ sig_b.dhash).count_ones()
        );

        let clusters = cluster_near_duplicates_verified(&[sig_a, sig_b, sig_a2], 6, 50);
        assert_eq!(clusters.len(), 1, "expected only 1 cluster, got {clusters:?}");
        assert_eq!(clusters[0].0, vec![0, 2]);
        assert!(
            clusters[0].1 > 85.0,
            "expected high verified similarity for near-duplicate pair, got {}",
            clusters[0].1
        );
    }
}

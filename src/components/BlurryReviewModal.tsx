import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { convertFileSrc } from '@tauri-apps/api/core';
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Loader2,
  Scan,
  Trash2,
  X,
} from 'lucide-react';
import { useI18n } from '../i18n';
import {
  BlurryImageItem,
  UnifiedAnnotation,
  UnifiedDataset,
  UnifiedImage,
} from '../types/dataset';

export interface BlurryReviewModalProps {
  items: BlurryImageItem[];
  initialIdx: number;
  dataset: UnifiedDataset;
  onClose: () => void;
  onDeleteImage: (imageId: number) => Promise<void>;
  onOpenInExplorer: (imageId: number) => void;
}

function stripFileProtocol(p: string): string {
  return p.replace(/^file:\/\//, '');
}

function resolveImageSrc(path: string): string {
  const clean = stripFileProtocol(path);
  try {
    return convertFileSrc(clean);
  } catch {
    return clean;
  }
}

function renderAnnotationOverlay(
  ann: UnifiedAnnotation,
  idx: number,
  color: string,
  strokeW: number
) {
  const hasSeg =
    Array.isArray(ann.segmentation) && ann.segmentation.some((p) => p.length >= 6);
  if (hasSeg) {
    return (
      <g key={ann.id ?? idx}>
        {ann.segmentation!.map((poly, pIdx) => {
          if (poly.length < 6) return null;
          const pts: string[] = [];
          for (let i = 0; i + 1 < poly.length; i += 2) {
            pts.push(`${poly[i]},${poly[i + 1]}`);
          }
          return (
            <polygon
              key={pIdx}
              points={pts.join(' ')}
              fill={color}
              fillOpacity={0.18}
              stroke={color}
              strokeWidth={strokeW}
            />
          );
        })}
      </g>
    );
  }

  const hasObb = Array.isArray(ann.obb) && ann.obb.length === 8;
  if (hasObb) {
    const o = ann.obb!;
    const pts = `${o[0]},${o[1]} ${o[2]},${o[3]} ${o[4]},${o[5]} ${o[6]},${o[7]}`;
    return (
      <polygon
        key={ann.id ?? idx}
        points={pts}
        fill={color}
        fillOpacity={0.16}
        stroke={color}
        strokeWidth={strokeW}
      />
    );
  }

  return (
    <rect
      key={ann.id ?? idx}
      x={ann.bbox.x}
      y={ann.bbox.y}
      width={Math.max(0, ann.bbox.width)}
      height={Math.max(0, ann.bbox.height)}
      fill="none"
      stroke={color}
      strokeWidth={strokeW}
    />
  );
}

interface FittedImageCanvasProps {
  image: UnifiedImage | undefined;
  fallbackName: string;
  showBoxes: boolean;
  categoryColorById: Map<number, string>;
}

function FittedImageCanvas({
  image,
  fallbackName,
  showBoxes,
  categoryColorById,
}: FittedImageCanvasProps) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const [viewportSize, setViewportSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });
  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number } | null>(
    null
  );

  useEffect(() => {
    setNaturalSize(null);
  }, [image?.id, image?.source_path]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);
      setViewportSize((prev) =>
        prev.width === w && prev.height === h ? prev : { width: w, height: h }
      );
    };

    updateSize();

    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', updateSize);
      return () => window.removeEventListener('resize', updateSize);
    }

    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const imgW = image && image.width > 0 ? image.width : naturalSize?.width ?? 0;
  const imgH = image && image.height > 0 ? image.height : naturalSize?.height ?? 0;

  let dispW = 0;
  let dispH = 0;
  if (viewportSize.width > 0 && viewportSize.height > 0 && imgW > 0 && imgH > 0) {
    const scale = Math.min(viewportSize.width / imgW, viewportSize.height / imgH);
    dispW = Math.max(1, Math.floor(imgW * scale));
    dispH = Math.max(1, Math.floor(imgH * scale));
  }

  const strokeW = dispW > 0 && imgW > 0 ? Math.max(0.5, (imgW / dispW) * 1.75) : 2;

  return (
    <div className="flex-1 min-h-0 flex items-center justify-center bg-[var(--bg-subtle)] p-3 overflow-hidden">
      <div
        ref={viewportRef}
        className="w-full h-full flex items-center justify-center overflow-hidden"
      >
        {image ? (
          <div
            className="relative shrink-0"
            style={
              dispW > 0 && dispH > 0
                ? { width: `${dispW}px`, height: `${dispH}px` }
                : { width: '100%', height: '100%' }
            }
          >
            <img
              src={resolveImageSrc(image.source_path)}
              alt={image.file_name || fallbackName}
              draggable={false}
              className="w-full h-full object-contain block select-none"
              onLoad={(e) => {
                const nw = e.currentTarget.naturalWidth;
                const nh = e.currentTarget.naturalHeight;
                if (nw > 0 && nh > 0) {
                  setNaturalSize((prev) =>
                    prev && prev.width === nw && prev.height === nh
                      ? prev
                      : { width: nw, height: nh }
                  );
                }
              }}
            />
            {showBoxes &&
              dispW > 0 &&
              dispH > 0 &&
              imgW > 0 &&
              imgH > 0 &&
              image.annotations.length > 0 && (
                <svg
                  viewBox={`0 0 ${imgW} ${imgH}`}
                  className="absolute inset-0 w-full h-full pointer-events-none"
                >
                  {image.annotations.map((ann, idx) =>
                    renderAnnotationOverlay(
                      ann,
                      idx,
                      categoryColorById.get(ann.category_id) ?? '#e8833a',
                      strokeW
                    )
                  )}
                </svg>
              )}
          </div>
        ) : (
          <span className="font-mono text-[12px] text-[var(--text-muted)]">
            {fallbackName}
          </span>
        )}
      </div>
    </div>
  );
}

export default function BlurryReviewModal({
  items,
  initialIdx,
  dataset,
  onClose,
  onDeleteImage,
  onOpenInExplorer,
}: BlurryReviewModalProps) {
  const { t } = useI18n();

  const [idx, setIdx] = useState<number>(() =>
    items.length > 0 ? Math.max(0, Math.min(items.length - 1, initialIdx)) : 0
  );
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [deleting, setDeleting] = useState<boolean>(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  // Deleting is permanent (image + label files), so both the button and the
  // Delete key only open a confirmation; Enter confirms, Escape cancels.
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);

  useEffect(() => {
    if (items.length === 0) {
      onClose();
      return;
    }
    const clamped = Math.max(0, Math.min(items.length - 1, idx));
    if (clamped !== idx) {
      setIdx(clamped);
    }
  }, [idx, items.length, onClose]);

  const imageById = useMemo(() => {
    const map = new Map<number, UnifiedImage>();
    for (const img of dataset.images) {
      map.set(img.id, img);
    }
    return map;
  }, [dataset.images]);

  const categoryColorById = useMemo(() => {
    const map = new Map<number, string>();
    for (const cat of dataset.categories) {
      map.set(cat.id, cat.color || '#e8833a');
    }
    return map;
  }, [dataset.categories]);

  const safeIdx = items.length > 0 ? Math.max(0, Math.min(items.length - 1, idx)) : 0;
  const currentItem = items[safeIdx];

  const handlePrev = useCallback(() => {
    if (items.length <= 1) return;
    setIdx((safeIdx - 1 + items.length) % items.length);
    setDeleteError(null);
  }, [items.length, safeIdx]);

  const handleNext = useCallback(() => {
    if (items.length <= 1) return;
    setIdx((safeIdx + 1) % items.length);
    setDeleteError(null);
  }, [items.length, safeIdx]);

  const handleDeleteCurrent = useCallback(async () => {
    if (deleting || !currentItem) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      await onDeleteImage(currentItem.imageId);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeleting(false);
      setConfirmDelete(false);
    }
  }, [currentItem, deleting, onDeleteImage]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target;
      if (
        target instanceof HTMLElement &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }

      if (confirmDelete) {
        e.preventDefault();
        e.stopPropagation();
        if (deleting) return;
        if (e.key === 'Escape') {
          setConfirmDelete(false);
        } else if (e.key === 'Enter') {
          void handleDeleteCurrent();
        }
        return;
      }

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        e.stopPropagation();
        handlePrev();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        e.stopPropagation();
        handleNext();
      } else if (e.key === 'Delete') {
        if (!deleting) {
          e.preventDefault();
          e.stopPropagation();
          setDeleteError(null);
          setConfirmDelete(true);
        }
      } else if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };

    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [confirmDelete, deleting, handleDeleteCurrent, handleNext, handlePrev, onClose]);

  if (!currentItem) {
    return null;
  }

  const currentImg = imageById.get(currentItem.imageId);
  const fileName = currentImg?.file_name ?? currentItem.fileName;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={t('dash.quality.blurryReviewTitle')}
    >
      <div
        className="w-[92vw] max-w-[1280px] h-[88vh] flex flex-col bg-[var(--surface)] border border-[var(--border)] rounded-[6px] overflow-hidden shadow-lg"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-3.5 py-2 border-b border-[var(--border)] flex items-center justify-between gap-3 flex-wrap shrink-0">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <h2 className="text-[13.5px] font-semibold text-[var(--text)] shrink-0">
              {t('dash.quality.blurryReviewTitle')}
            </h2>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={handlePrev}
                disabled={items.length <= 1}
                className="icon-btn disabled:opacity-40 disabled:pointer-events-none"
                aria-label={t('exp.previous')}
              >
                <ChevronLeft size={15} strokeWidth={1.75} />
              </button>
              <span className="text-[12px] font-mono tabular-nums text-[var(--text-secondary)] px-1.5">
                {t('dash.quality.blurryItemOf', {
                  current: safeIdx + 1,
                  total: items.length,
                })}
              </span>
              <button
                type="button"
                onClick={handleNext}
                disabled={items.length <= 1}
                className="icon-btn disabled:opacity-40 disabled:pointer-events-none"
                aria-label={t('exp.next')}
              >
                <ChevronRight size={15} strokeWidth={1.75} />
              </button>
            </div>

            <div className="h-4 w-px bg-[var(--border)] shrink-0" />

            <span className="px-1.5 py-0.5 rounded-[3px] text-[11px] font-mono tabular-nums bg-[var(--warning-bg)] border border-[var(--warning-border)] text-[var(--warning)] shrink-0">
              {`${t('dash.quality.sharpnessScore')}: ${currentItem.sharpnessScore.toFixed(1)}`}
            </span>

            <span
              className="font-mono text-[12px] text-[var(--text)] truncate min-w-0"
              title={fileName}
            >
              {fileName}
            </span>

            {currentImg && (
              <>
                <span className="chip mono-num shrink-0">
                  {`${currentImg.width}×${currentImg.height}`}
                </span>
                <span className="chip mono-num shrink-0">
                  {currentImg.annotations.length}
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setShowBoxes((prev) => !prev)}
              aria-pressed={showBoxes}
              className={
                showBoxes
                  ? 'btn h-[28px] px-2.5 text-[12px] bg-[var(--accent-soft)] text-[var(--accent-text-soft)] border border-[var(--accent-soft-border)]'
                  : 'btn-secondary h-[28px] px-2.5 text-[12px]'
              }
            >
              <Scan size={13.5} strokeWidth={1.75} />
              <span>{t('dash.quality.showBoxes')}</span>
            </button>

            <button
              type="button"
              onClick={() => onOpenInExplorer(currentItem.imageId)}
              className="btn-secondary h-[28px] px-2.5 text-[12px]"
              title={t('dash.quality.openInExplorer')}
            >
              <ExternalLink size={13.5} strokeWidth={1.75} />
              <span>{t('dash.quality.openInExplorer')}</span>
            </button>

            <button
              type="button"
              onClick={() => {
                setDeleteError(null);
                setConfirmDelete(true);
              }}
              disabled={deleting}
              className="btn-danger h-[28px] px-2.5 text-[12px]"
            >
              {deleting ? (
                <Loader2 size={13.5} strokeWidth={1.75} className="animate-spin" />
              ) : (
                <Trash2 size={13.5} strokeWidth={1.75} />
              )}
              <span>{t('dash.quality.deleteThisImage')}</span>
            </button>

            <button
              type="button"
              onClick={onClose}
              className="icon-btn"
              aria-label={t('exp.close')}
            >
              <X size={15} strokeWidth={1.75} />
            </button>
          </div>
        </div>

        {deleteError && (
          <div className="mx-3.5 mt-2 result-fail flex items-center justify-between gap-2 shrink-0">
            <span className="truncate">{deleteError}</span>
            <button
              type="button"
              onClick={() => setDeleteError(null)}
              className="icon-btn h-[20px] w-[20px] shrink-0"
              aria-label={t('exp.close')}
            >
              <X size={12} strokeWidth={1.75} />
            </button>
          </div>
        )}

        <FittedImageCanvas
          image={currentImg}
          fallbackName={fileName}
          showBoxes={showBoxes}
          categoryColorById={categoryColorById}
        />

        <div className="border-t border-[var(--border)] px-3.5 py-1.5 bg-[var(--surface)] text-[11px] text-[var(--text-muted)] font-mono shrink-0">
          {t('dash.quality.blurryNavHint')}
        </div>
      </div>

      {confirmDelete && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/70 p-4"
          onClick={() => {
            if (!deleting) setConfirmDelete(false);
          }}
        >
          <div
            role="alertdialog"
            aria-modal="true"
            aria-label={t('exp.deleteConfirmTitle')}
            className="bg-[var(--surface)] border border-[var(--border-strong)] rounded-[6px] max-w-md w-full p-5 shadow-md"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="text-[14px] font-semibold text-[var(--text)]">
              {t('exp.deleteConfirmTitle')}
            </h3>
            <p className="mt-2 text-[12.5px] text-[var(--text-secondary)] break-words">
              {t('exp.deleteConfirmDesc', { name: fileName })}
            </p>
            <div className="mt-5 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmDelete(false)}
                disabled={deleting}
                className="btn-secondary"
              >
                {t('exp.cancel')}
              </button>
              <button
                type="button"
                autoFocus
                onClick={() => void handleDeleteCurrent()}
                disabled={deleting}
                className="btn-danger"
              >
                {deleting ? t('exp.deleting') : t('exp.confirmDelete')}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

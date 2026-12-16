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
  NearDuplicateCluster,
  UnifiedAnnotation,
  UnifiedDataset,
  UnifiedImage,
} from '../types/dataset';

export interface DuplicateCompareModalProps {
  clusters: NearDuplicateCluster[];
  initialClusterIdx: number;
  initialCopyIdx?: number;
  dataset: UnifiedDataset;
  onClose: () => void;
  onDeleteCopy: (imageId: number) => Promise<void>;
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

export default function DuplicateCompareModal({
  clusters,
  initialClusterIdx,
  initialCopyIdx = 0,
  dataset,
  onClose,
  onDeleteCopy,
  onOpenInExplorer,
}: DuplicateCompareModalProps) {
  const { t } = useI18n();

  const [clusterIdx, setClusterIdx] = useState<number>(() =>
    clusters.length > 0
      ? Math.max(0, Math.min(clusters.length - 1, initialClusterIdx))
      : 0
  );
  const [copyIdx, setCopyIdx] = useState<number>(() => Math.max(0, initialCopyIdx));
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [deleting, setDeleting] = useState<boolean>(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  // Deleting is permanent (image + label files), so both the button and the
  // Delete key only open a confirmation; Enter confirms, Escape cancels.
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);

  useEffect(() => {
    if (clusters.length === 0) {
      onClose();
      return;
    }
    const clampedCluster = Math.max(0, Math.min(clusters.length - 1, clusterIdx));
    if (clampedCluster !== clusterIdx) {
      setClusterIdx(clampedCluster);
    }
    const dupLen = clusters[clampedCluster]?.duplicateImageIds.length ?? 0;
    const clampedCopy =
      dupLen > 0 ? Math.max(0, Math.min(dupLen - 1, copyIdx)) : 0;
    if (clampedCopy !== copyIdx) {
      setCopyIdx(clampedCopy);
    }
  }, [clusters, clusterIdx, copyIdx, onClose]);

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

  const safeClusterIdx =
    clusters.length > 0
      ? Math.max(0, Math.min(clusters.length - 1, clusterIdx))
      : 0;
  const cluster = clusters[safeClusterIdx];
  const dupIds = cluster ? cluster.duplicateImageIds : [];
  const safeCopyIdx =
    dupIds.length > 0 ? Math.max(0, Math.min(dupIds.length - 1, copyIdx)) : 0;
  const currentCopyId = dupIds[safeCopyIdx];

  const handlePrevCluster = useCallback(() => {
    if (clusters.length <= 1) return;
    setClusterIdx((safeClusterIdx - 1 + clusters.length) % clusters.length);
    setCopyIdx(0);
    setDeleteError(null);
  }, [clusters.length, safeClusterIdx]);

  const handleNextCluster = useCallback(() => {
    if (clusters.length <= 1) return;
    setClusterIdx((safeClusterIdx + 1) % clusters.length);
    setCopyIdx(0);
    setDeleteError(null);
  }, [clusters.length, safeClusterIdx]);

  const handlePrevCopy = useCallback(() => {
    if (dupIds.length <= 1) return;
    setCopyIdx((safeCopyIdx - 1 + dupIds.length) % dupIds.length);
    setDeleteError(null);
  }, [dupIds.length, safeCopyIdx]);

  const handleNextCopy = useCallback(() => {
    if (dupIds.length <= 1) return;
    setCopyIdx((safeCopyIdx + 1) % dupIds.length);
    setDeleteError(null);
  }, [dupIds.length, safeCopyIdx]);

  const handleDeleteCurrentCopy = useCallback(async () => {
    if (deleting || currentCopyId == null) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      await onDeleteCopy(currentCopyId);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeleting(false);
      setConfirmDelete(false);
    }
  }, [currentCopyId, deleting, onDeleteCopy]);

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
          void handleDeleteCurrentCopy();
        }
        return;
      }

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        e.stopPropagation();
        handlePrevCopy();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        e.stopPropagation();
        handleNextCopy();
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
  }, [confirmDelete, deleting, handleDeleteCurrentCopy, handleNextCopy, handlePrevCopy, onClose]);

  if (!cluster) {
    return null;
  }

  const keepImg = imageById.get(cluster.keepImageId);
  const keepName = keepImg?.file_name ?? cluster.keepFileName;
  const copyImg = currentCopyId != null ? imageById.get(currentCopyId) : undefined;
  const copyName =
    copyImg?.file_name ??
    cluster.duplicateFileNames[safeCopyIdx] ??
    (currentCopyId != null ? `#${currentCopyId}` : '');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={t('dash.quality.compareTitle')}
    >
      <div
        className="w-[95vw] max-w-[1440px] h-[90vh] flex flex-col bg-[var(--surface)] border border-[var(--border)] rounded-[6px] overflow-hidden shadow-lg"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-3.5 py-2 border-b border-[var(--border)] flex items-center justify-between gap-3 flex-wrap shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <h2 className="text-[13.5px] font-semibold text-[var(--text)] truncate">
              {t('dash.quality.compareTitle')}
            </h2>
            <span className="chip mono-num shrink-0">
              {`${Math.round(cluster.avgSimilarityPct)}%`}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={handlePrevCluster}
                disabled={clusters.length <= 1}
                className="icon-btn disabled:opacity-40 disabled:pointer-events-none"
                title={t('dash.quality.prevCluster')}
                aria-label={t('dash.quality.prevCluster')}
              >
                <ChevronLeft size={15} strokeWidth={1.75} />
              </button>
              <span className="text-[12px] font-mono tabular-nums text-[var(--text-secondary)] px-1.5">
                {t('dash.quality.clusterOf', {
                  current: safeClusterIdx + 1,
                  total: clusters.length,
                })}
              </span>
              <button
                type="button"
                onClick={handleNextCluster}
                disabled={clusters.length <= 1}
                className="icon-btn disabled:opacity-40 disabled:pointer-events-none"
                title={t('dash.quality.nextCluster')}
                aria-label={t('dash.quality.nextCluster')}
              >
                <ChevronRight size={15} strokeWidth={1.75} />
              </button>
            </div>

            <div className="h-4 w-px bg-[var(--border)]" />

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
              onClick={onClose}
              className="icon-btn"
              aria-label={t('exp.close')}
            >
              <X size={15} strokeWidth={1.75} />
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-[var(--border)]">
          <div className="flex flex-col min-h-0 min-w-0">
            <div className="px-3 py-2 border-b border-[var(--border)] bg-[var(--surface)] flex items-center justify-between gap-2 min-w-0 shrink-0">
              <div className="flex items-center gap-2 min-w-0">
                <span className="px-1.5 py-0.5 rounded-[3px] text-[10.5px] font-medium bg-[var(--success-soft)] text-[var(--success-text-soft)] border border-[var(--success)]/30 shrink-0">
                  {t('dash.quality.keepLabel')}
                </span>
                <span
                  className="font-mono text-[12px] text-[var(--text)] truncate"
                  title={keepName}
                >
                  {keepName}
                </span>
                {keepImg && (
                  <>
                    <span className="chip mono-num shrink-0">
                      {`${keepImg.width}×${keepImg.height}`}
                    </span>
                    <span className="chip mono-num shrink-0">
                      {keepImg.annotations.length}
                    </span>
                  </>
                )}
              </div>

              <button
                type="button"
                onClick={() => onOpenInExplorer(cluster.keepImageId)}
                className="btn-subtle h-[24px] px-2 text-[11.5px] shrink-0"
                title={t('dash.quality.openInExplorer')}
              >
                <ExternalLink size={12.5} strokeWidth={1.75} />
                <span>{t('dash.quality.openInExplorer')}</span>
              </button>
            </div>

            <FittedImageCanvas
              image={keepImg}
              fallbackName={keepName}
              showBoxes={showBoxes}
              categoryColorById={categoryColorById}
            />
          </div>

          <div className="flex flex-col min-h-0 min-w-0">
            <div className="px-3 py-2 border-b border-[var(--border)] bg-[var(--surface)] flex items-center justify-between gap-2 flex-wrap min-w-0 shrink-0">
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <span className="px-1.5 py-0.5 rounded-[3px] text-[10.5px] font-medium bg-[var(--danger-soft)] text-[var(--danger-text-soft)] shrink-0">
                  {t('dash.quality.dropLabel')}
                </span>
                <span
                  className="font-mono text-[12px] text-[var(--text)] truncate"
                  title={copyName}
                >
                  {copyName}
                </span>
                {copyImg && (
                  <>
                    <span className="chip mono-num shrink-0">
                      {`${copyImg.width}×${copyImg.height}`}
                    </span>
                    <span className="chip mono-num shrink-0">
                      {copyImg.annotations.length}
                    </span>
                  </>
                )}
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <div className="flex items-center gap-0.5">
                  <button
                    type="button"
                    onClick={handlePrevCopy}
                    disabled={dupIds.length <= 1}
                    className="icon-btn h-[24px] w-[24px] disabled:opacity-40 disabled:pointer-events-none"
                    aria-label={t('exp.previous')}
                  >
                    <ChevronLeft size={14} strokeWidth={1.75} />
                  </button>
                  <span className="text-[11.5px] font-mono tabular-nums text-[var(--text-secondary)] px-1">
                    {t('dash.quality.copyOf', {
                      current: dupIds.length > 0 ? safeCopyIdx + 1 : 0,
                      total: dupIds.length,
                    })}
                  </span>
                  <button
                    type="button"
                    onClick={handleNextCopy}
                    disabled={dupIds.length <= 1}
                    className="icon-btn h-[24px] w-[24px] disabled:opacity-40 disabled:pointer-events-none"
                    aria-label={t('exp.next')}
                  >
                    <ChevronRight size={14} strokeWidth={1.75} />
                  </button>
                </div>

                {currentCopyId != null && (
                  <button
                    type="button"
                    onClick={() => onOpenInExplorer(currentCopyId)}
                    className="btn-subtle h-[24px] px-2 text-[11.5px]"
                    title={t('dash.quality.openInExplorer')}
                  >
                    <ExternalLink size={12.5} strokeWidth={1.75} />
                    <span>{t('dash.quality.openInExplorer')}</span>
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => {
                setDeleteError(null);
                setConfirmDelete(true);
              }}
                  disabled={deleting || currentCopyId == null}
                  className="btn-danger h-[24px] px-2 text-[11.5px]"
                >
                  {deleting ? (
                    <Loader2 size={12.5} strokeWidth={1.75} className="animate-spin" />
                  ) : (
                    <Trash2 size={12.5} strokeWidth={1.75} />
                  )}
                  <span>{t('dash.quality.deleteThisCopy')}</span>
                </button>
              </div>
            </div>

            {deleteError && (
              <div className="mx-3 mt-2 result-fail flex items-center justify-between gap-2 shrink-0">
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
              image={copyImg}
              fallbackName={copyName}
              showBoxes={showBoxes}
              categoryColorById={categoryColorById}
            />

            {dupIds.length > 1 && (
              <div className="border-t border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5 flex items-center gap-1.5 overflow-x-auto shrink-0">
                {dupIds.map((dupId, idx) => {
                  const isActive = idx === safeCopyIdx;
                  const itemName =
                    imageById.get(dupId)?.file_name ??
                    cluster.duplicateFileNames[idx] ??
                    `#${dupId}`;
                  return (
                    <button
                      key={dupId}
                      type="button"
                      onClick={() => {
                        setCopyIdx(idx);
                        setDeleteError(null);
                      }}
                      title={itemName}
                      className={`px-2 py-1 rounded-[4px] border text-[11px] font-mono inline-flex items-center gap-1.5 shrink-0 max-w-[180px] transition-colors ${
                        isActive
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text)]'
                          : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text)]'
                      }`}
                    >
                      <span className="tabular-nums text-[var(--text-muted)]">
                        {`#${idx + 1}`}
                      </span>
                      <span className="truncate">{itemName}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        <div className="border-t border-[var(--border)] px-3.5 py-1.5 bg-[var(--surface)] text-[11px] text-[var(--text-muted)] font-mono shrink-0">
          {t('dash.quality.navHint')}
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
              {t('exp.deleteConfirmDesc', { name: copyName })}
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
                onClick={() => void handleDeleteCurrentCopy()}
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

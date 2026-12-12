import { useState, useEffect, useMemo, useRef, useCallback, KeyboardEvent as ReactKeyboardEvent } from 'react';
import { useSearchParams } from 'react-router-dom';
import { invoke, convertFileSrc } from '@tauri-apps/api/core';
import {
  Search,
  X,
  Scan,
  CheckSquare,
  Check,
  Trash2,
  Eye,
  Copy,
  FolderOpen,
  ChevronLeft,
  ChevronRight,
  Image as ImageIcon,
  AlertCircle,
  Loader2,
  Undo2,
  ZoomIn,
  ZoomOut,
  Maximize2,
} from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { useDataset } from '../hooks/useDataset';
import {
  BBox,
  UnifiedAnnotation,
  UnifiedDataset,
  UnifiedImage,
} from '../types/dataset';
import { useI18n } from '../i18n';
import ContextMenu, { ContextMenuItem } from '../components/ContextMenu';

type SortBy = 'name' | 'ann_desc' | 'ann_asc';
type Density = 'S' | 'M' | 'L';

const DENSITY_CONFIG: Record<Density, { gridClass: string; pageSize: number }> = {
  S: {
    gridClass: 'grid-cols-3 sm:grid-cols-5 md:grid-cols-7 lg:grid-cols-9 xl:grid-cols-10 gap-2',
    pageSize: 80,
  },
  M: {
    gridClass: 'grid-cols-2 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6 xl:grid-cols-7 gap-2.5',
    pageSize: 56,
  },
  L: {
    gridClass: 'grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3',
    pageSize: 40,
  },
};

function useThumbnails(imagePaths: string[]) {
  const [thumbnails, setThumbnails] = useState<Record<string, string>>({});
  const requestedRef = useRef<Set<string>>(new Set());
  const latestPathsRef = useRef<string[]>(imagePaths);
  latestPathsRef.current = imagePaths;
  const key = imagePaths.join('|');

  useEffect(() => {
    const toLoad = latestPathsRef.current.filter((p) => p && !requestedRef.current.has(p));
    if (toLoad.length === 0) return;

    toLoad.forEach((p) => requestedRef.current.add(p));

    invoke<string[]>('generate_thumbnails_batch', {
      imagePaths: toLoad,
      maxSize: 200,
    })
      .then((results) => {
        setThumbnails((prev) => {
          const next = { ...prev };
          toLoad.forEach((path, idx) => {
            if (results[idx]) next[path] = results[idx];
          });
          return next;
        });
      })
      .catch((err) => {
        console.error('Failed to load thumbnails:', err);
        toLoad.forEach((p) => requestedRef.current.delete(p));
      });
  }, [key]);

  return thumbnails;
}

export default function Explorer() {
  const { currentWorkspace } = useWorkspace();
  const { dataset, loading, error, scanWorkspace, progress, images, setDataset } = useDataset();
  const { t } = useI18n();
  const [searchParams, setSearchParams] = useSearchParams();
  const [page, setPage] = useState(1);
  const [density, setDensity] = useState<Density>('M');
  const [sortBy, setSortBy] = useState<SortBy>('name');
  const [showBBoxes, setShowBBoxes] = useState(false);
  const [selectedImage, setSelectedImage] = useState<UnifiedImage | null>(null);
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [confirmDeleteImages, setConfirmDeleteImages] = useState<UnifiedImage[]>([]);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [filterClass, setFilterClass] = useState<string | null>(null);
  const [filterDrafts, setFilterDrafts] = useState(false);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [focusedIdx, setFocusedIdx] = useState<number | null>(null);
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; image: UnifiedImage } | null>(null);
  const skipNextPageResetRef = useRef(false);
  const lastSelectedIdRef = useRef<number | null>(null);
  const gridRef = useRef<HTMLDivElement>(null);

  const pageSize = DENSITY_CONFIG[density].pageSize;
  const workspacePath = currentWorkspace?.path ?? null;

  useEffect(() => {
    setSelectionMode(false);
    setSelectedIds(new Set());
    setFocusedIdx(null);
    setContextMenu(null);
    setFilterDrafts(false);
    lastSelectedIdRef.current = null;
  }, [workspacePath]);

  useEffect(() => {
    if (!workspacePath) return;
    if (!dataset || dataset.info.path !== workspacePath) {
      scanWorkspace(workspacePath, { emitProgress: true });
    }
  }, [workspacePath, dataset, scanWorkspace]);

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedSearch(search), 300);
    return () => clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    if (skipNextPageResetRef.current) {
      skipNextPageResetRef.current = false;
      return;
    }
    setPage(1);
    setFocusedIdx(null);
  }, [debouncedSearch, filterClass, filterDrafts, sortBy]);

  useEffect(() => {
    const classParam = searchParams.get('class');
    if (classParam !== null) {
      setFilterClass(classParam || null);
      setSearchParams({}, { replace: true });
      return;
    }

    const draftsParam = searchParams.get('drafts');
    if (draftsParam === '1') {
      setFilterDrafts(true);
      setSearchParams({}, { replace: true });
      return;
    }

    const imageIdParam = searchParams.get('imageId');
    if (!imageIdParam || images.length === 0) return;

    const targetId = Number(imageIdParam);
    const target = images.find((img) => img.id === targetId);
    if (!target) return;

    const sortedAll = sortImages(images, sortBy);
    const idx = sortedAll.findIndex((img) => img.id === targetId);
    if (idx === -1) return;

    if (debouncedSearch !== '' || filterClass !== null || filterDrafts) {
      skipNextPageResetRef.current = true;
    }
    setSearch('');
    setDebouncedSearch('');
    setFilterClass(null);
    setFilterDrafts(false);
    const targetPage = Math.floor(idx / pageSize) + 1;
    setPage(targetPage);
    setSelectedImage(target);
    setSearchParams({}, { replace: true });
  }, [searchParams, images, pageSize, sortBy, setSearchParams, debouncedSearch, filterClass, filterDrafts]);

  const categoryColorMap = useMemo(() => {
    const map = new Map<number, string>();
    if (dataset) {
      dataset.categories.forEach((cat) => {
        map.set(cat.id, cat.color);
      });
    }
    return map;
  }, [dataset]);

  const unlabeledCount = useMemo(
    () => images.filter((img) => img.annotations.length === 0).length,
    [images],
  );

  const draftImageCount = useMemo(
    () => images.filter((img) => img.annotations.some((ann) => ann.is_draft === true)).length,
    [images],
  );

  useEffect(() => {
    if (draftImageCount === 0 && filterDrafts) {
      setFilterDrafts(false);
    }
  }, [draftImageCount, filterDrafts]);

  const filteredImages = useMemo(() => {
    if (!dataset || images.length === 0) return [];

    const categoryMap = new Map(dataset.categories.map((c) => [c.id, c.name]));
    const needle = debouncedSearch.trim().toLowerCase();

    const filtered = images.filter((img) => {
      if (needle && !img.file_name.toLowerCase().includes(needle)) return false;
      if (filterDrafts && !img.annotations.some((ann) => ann.is_draft === true)) return false;
      if (filterClass === '__unlabeled__') {
        return img.annotations.length === 0;
      }
      if (filterClass) {
        return img.annotations.some((ann) => categoryMap.get(ann.category_id) === filterClass);
      }
      return true;
    });

    return sortImages(filtered, sortBy);
  }, [images, dataset, debouncedSearch, filterClass, filterDrafts, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filteredImages.length / pageSize));
  const currentPage = Math.min(page, totalPages);
  const paginatedImages = useMemo(
    () => filteredImages.slice((currentPage - 1) * pageSize, currentPage * pageSize),
    [filteredImages, currentPage, pageSize],
  );

  const imagePaths = useMemo(
    () => paginatedImages.map((img) => stripFileProtocol(img.source_path)),
    [paginatedImages],
  );
  const thumbnails = useThumbnails(imagePaths);

  const exitSelectionMode = useCallback(() => {
    setSelectionMode(false);
    setSelectedIds(new Set());
    lastSelectedIdRef.current = null;
  }, []);

  const clearSelectionOnly = useCallback(() => {
    setSelectedIds(new Set());
    lastSelectedIdRef.current = null;
  }, []);

  useEffect(() => {
    const onEscape = () => {
      if (contextMenu) {
        setContextMenu(null);
        return;
      }
      if (confirmDeleteImages.length > 0) {
        if (!deleting) {
          setConfirmDeleteImages([]);
          setDeleteError(null);
        }
        return;
      }
      if (selectedImage) {
        setSelectedImage(null);
        return;
      }
      if (selectionMode || selectedIds.size > 0) {
        exitSelectionMode();
      }
    };

    window.addEventListener('dm:escape', onEscape);
    return () => window.removeEventListener('dm:escape', onEscape);
  }, [contextMenu, confirmDeleteImages.length, deleting, selectedImage, selectionMode, selectedIds.size, exitSelectionMode]);

  const openDeleteConfirm = useCallback((imgs: UnifiedImage[]) => {
    if (imgs.length === 0) return;
    setDeleteError(null);
    setConfirmDeleteImages(imgs);
  }, []);

  const toggleSelectImage = useCallback(
    (imgId: number, shiftKey: boolean) => {
      setSelectionMode(true);
      setSelectedIds((prev) => {
        const next = new Set(prev);
        if (shiftKey && lastSelectedIdRef.current !== null) {
          const startIdx = filteredImages.findIndex((i) => i.id === lastSelectedIdRef.current);
          const endIdx = filteredImages.findIndex((i) => i.id === imgId);
          if (startIdx !== -1 && endIdx !== -1) {
            const [lo, hi] = startIdx <= endIdx ? [startIdx, endIdx] : [endIdx, startIdx];
            for (let i = lo; i <= hi; i++) {
              next.add(filteredImages[i].id);
            }
            lastSelectedIdRef.current = imgId;
            return next;
          }
        }
        if (next.has(imgId)) {
          next.delete(imgId);
        } else {
          next.add(imgId);
        }
        lastSelectedIdRef.current = imgId;
        return next;
      });
    },
    [filteredImages],
  );

  const allPageSelected =
    paginatedImages.length > 0 && paginatedImages.every((img) => selectedIds.has(img.id));

  const toggleSelectPage = () => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (allPageSelected) {
        paginatedImages.forEach((img) => next.delete(img.id));
      } else {
        paginatedImages.forEach((img) => next.add(img.id));
      }
      return next;
    });
  };

  const selectAllFiltered = () => {
    setSelectionMode(true);
    setSelectedIds(new Set(filteredImages.map((img) => img.id)));
  };

  const handleConfirmDelete = async () => {
    if (confirmDeleteImages.length === 0 || deleting) return;
    setDeleting(true);
    setDeleteError(null);
    const idsToDelete = confirmDeleteImages.map((img) => img.id);
    const deletedSet = new Set(idsToDelete);
    try {
      const updated = await invoke<UnifiedDataset>('delete_dataset_images', {
        imageIds: idsToDelete,
        deleteFiles: true,
      });
      setDataset(updated);
      setSelectedIds((prev) => {
        const next = new Set(prev);
        idsToDelete.forEach((id) => next.delete(id));
        return next;
      });
      if (selectedImage && deletedSet.has(selectedImage.id)) {
        setSelectedImage(null);
      }
      setConfirmDeleteImages([]);
    } catch (err) {
      const msg = typeof err === 'string' ? err : (err as Error)?.message ?? String(err);
      setDeleteError(t('exp.deleteFailed', { error: msg }));
    } finally {
      setDeleting(false);
    }
  };

  const handleGridKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (selectedImage || confirmDeleteImages.length > 0 || paginatedImages.length === 0) return;

    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setFocusedIdx((prev) => {
        if (prev === null) return 0;
        return Math.min(paginatedImages.length - 1, prev + 1);
      });
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setFocusedIdx((prev) => {
        if (prev === null) return 0;
        return Math.max(0, prev - 1);
      });
    } else if ((e.key === 'Enter' || e.key === ' ') && focusedIdx !== null) {
      const target = paginatedImages[focusedIdx];
      if (target) {
        e.preventDefault();
        setSelectedImage(target);
      }
    }
  };

  const contextMenuItems: ContextMenuItem[] = useMemo(() => {
    if (!contextMenu) return [];
    const target = contextMenu.image;
    return [
      {
        label: t('exp.ctx.openDetail'),
        icon: <Eye size={13} strokeWidth={1.75} />,
        onClick: () => setSelectedImage(target),
      },
      {
        label: t('exp.ctx.copyName'),
        icon: <Copy size={13} strokeWidth={1.75} />,
        onClick: () => {
          navigator.clipboard?.writeText(target.file_name);
        },
      },
      {
        label: t('exp.ctx.copyPath'),
        icon: <FolderOpen size={13} strokeWidth={1.75} />,
        onClick: () => {
          navigator.clipboard?.writeText(stripFileProtocol(target.source_path));
        },
      },
      {
        label: t('exp.deleteImage'),
        icon: <Trash2 size={13} strokeWidth={1.75} />,
        danger: true,
        onClick: () => openDeleteConfirm([target]),
      },
    ];
  }, [contextMenu, t, openDeleteConfirm]);

  if (!currentWorkspace) {
    return (
      <div className="h-full flex flex-col items-center justify-center bg-[var(--bg)] text-[var(--text-muted)] gap-2.5 px-4">
        <FolderOpen size={28} strokeWidth={1.5} />
        <p className="text-[13px]">{t('exp.selectFirst')}</p>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="h-full flex flex-col items-center justify-center bg-[var(--bg)] gap-3 px-4">
        <Loader2 size={24} strokeWidth={1.75} className="animate-spin text-[var(--accent)]" />
        <div className="text-[12.5px] font-mono text-[var(--text-secondary)]">
          {progress
            ? t('exp.scanning', { current: progress.current, total: progress.total, stage: progress.stage })
            : t('exp.scanningDataset')}
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="h-full flex flex-col items-center justify-center bg-[var(--bg)] px-4 text-center gap-2">
        <AlertCircle size={26} strokeWidth={1.75} className="text-[var(--danger)]" />
        <h2 className="text-[14px] font-semibold text-[var(--danger-text-soft)]">{t('exp.error')}</h2>
        <p className="text-[12.5px] text-[var(--text-secondary)] max-w-lg break-all font-mono">{error}</p>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col overflow-hidden bg-[var(--bg)]">
      <div className="h-[40px] shrink-0 border-b border-[var(--border)] bg-[var(--surface)] px-3.5 flex items-center justify-between gap-2.5">
        <div className="flex items-center gap-3 min-w-0">
          <span className="text-[12px] font-mono tabular-nums text-[var(--text-secondary)] shrink-0">
            {filteredImages.length.toLocaleString()} / {images.length.toLocaleString()}
          </span>
          <div className="relative w-48 sm:w-56">
            <Search
              size={13}
              strokeWidth={1.75}
              className="absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] pointer-events-none"
            />
            <input
              type="text"
              placeholder={t('exp.searchPlaceholder')}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="input h-[28px] w-full pl-7 pr-6 text-[12.5px] font-mono"
              aria-label={t('exp.searchPlaceholder')}
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch('')}
                className="absolute right-1.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text)] p-0.5 rounded-[3px]"
                aria-label={t('exp.clearSelection')}
              >
                <X size={12} strokeWidth={1.75} />
              </button>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {draftImageCount > 0 && (
            <button
              type="button"
              onClick={() => setFilterDrafts((v) => !v)}
              aria-pressed={filterDrafts}
              className={`h-[28px] px-2.5 text-[12px] font-medium rounded-[4px] border inline-flex items-center gap-1.5 transition-colors ${
                filterDrafts
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-text-soft)]'
                  : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text)] hover:border-[var(--border-strong)]'
              }`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)] shrink-0" />
              <span>{t('exp.filterDrafts', { count: draftImageCount })}</span>
            </button>
          )}

          <select
            value={filterClass || ''}
            onChange={(e) => setFilterClass(e.target.value || null)}
            className="input h-[28px] text-[12px] font-mono max-w-[170px] py-0"
            aria-label={t('exp.allClasses')}
          >
            <option value="">{t('exp.allClasses')}</option>
            <option value="__unlabeled__">
              {t('exp.unlabeled')} ({unlabeledCount.toLocaleString()})
            </option>
            {dataset?.categories.map((cat) => (
              <option key={cat.id} value={cat.name}>
                {cat.name} ({(dataset.info.class_distribution[cat.name] || 0).toLocaleString()})
              </option>
            ))}
          </select>

          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as SortBy)}
            className="input h-[28px] text-[12px] py-0"
            aria-label={t('exp.sort.name')}
          >
            <option value="name">{t('exp.sort.name')}</option>
            <option value="ann_desc">{t('exp.sort.annDesc')}</option>
            <option value="ann_asc">{t('exp.sort.annAsc')}</option>
          </select>

          <div className="h-[28px] p-0.5 bg-[var(--bg-subtle)] border border-[var(--border)] rounded-[4px] inline-flex items-center">
            {(['S', 'M', 'L'] as const).map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => {
                  setDensity(d);
                  setPage(1);
                  setFocusedIdx(null);
                }}
                className={`w-[24px] h-[22px] text-[11px] font-mono rounded-[3px] transition-colors ${
                  density === d
                    ? 'bg-[var(--surface-active)] text-[var(--text)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text)]'
                }`}
              >
                {d}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowBBoxes((v) => !v)}
            className={
              showBBoxes
                ? 'icon-btn-active border border-[var(--accent)] text-[var(--accent)]'
                : 'icon-btn border border-[var(--border)]'
            }
            title={t('exp.bboxToggle')}
            aria-label={t('exp.bboxToggle')}
            aria-pressed={showBBoxes}
          >
            <Scan size={14} strokeWidth={1.75} />
          </button>

          <button
            type="button"
            onClick={() => (selectionMode ? exitSelectionMode() : setSelectionMode(true))}
            className={`btn-secondary h-[28px] px-2.5 text-[12px] ${
              selectionMode ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text)]' : ''
            }`}
          >
            <CheckSquare size={13.5} strokeWidth={1.75} />
            <span>{selectionMode ? t('exp.cancelSelection') : t('exp.selectMode')}</span>
          </button>
        </div>
      </div>

      {(selectionMode || selectedIds.size > 0) && (
        <div className="h-[34px] shrink-0 border-b border-[var(--border)] bg-[var(--accent-soft)] px-3.5 flex items-center justify-between gap-3 text-[12px]">
          <div className="flex items-center gap-2 min-w-0">
            <span className="font-mono tabular-nums font-medium text-[var(--text)]">
              {t('exp.selectedCount', { count: selectedIds.size.toLocaleString() })}
            </span>
            <span className="text-[var(--text-muted)]">·</span>
            <button
              type="button"
              onClick={toggleSelectPage}
              className="btn-subtle h-[24px] px-2 text-[12px]"
            >
              {allPageSelected ? t('exp.deselectPage') : t('exp.selectPage')}
            </button>
            <button
              type="button"
              onClick={selectAllFiltered}
              className="btn-subtle h-[24px] px-2 text-[12px]"
            >
              {t('exp.selectAllFiltered')} ({filteredImages.length.toLocaleString()})
            </button>
            <button
              type="button"
              onClick={clearSelectionOnly}
              disabled={selectedIds.size === 0}
              className="btn-subtle h-[24px] px-2 text-[12px]"
            >
              {t('exp.clearSelection')}
            </button>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => openDeleteConfirm(images.filter((img) => selectedIds.has(img.id)))}
              disabled={selectedIds.size === 0}
              className="btn-danger h-[26px] px-2.5 text-[12px]"
            >
              <Trash2 size={13} strokeWidth={1.75} />
              <span>{t('exp.deleteSelected', { count: selectedIds.size.toLocaleString() })}</span>
            </button>
          </div>
        </div>
      )}

      <div
        ref={gridRef}
        tabIndex={0}
        onKeyDown={handleGridKeyDown}
        className="flex-1 min-h-0 overflow-y-auto p-3 focus:outline-none"
      >
        {paginatedImages.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-[var(--text-muted)] min-h-[260px] gap-2.5">
            <ImageIcon size={32} strokeWidth={1.5} />
            <p className="text-[13px]">{t('exp.noImages')}</p>
          </div>
        ) : (
          <div className={`grid ${DENSITY_CONFIG[density].gridClass}`}>
            {paginatedImages.map((img, idx) => (
              <ImageTile
                key={img.id}
                image={img}
                selected={selectedImage?.id === img.id}
                checked={selectedIds.has(img.id)}
                focused={focusedIdx === idx}
                selectionMode={selectionMode}
                showBBoxes={showBBoxes}
                categoryColorMap={categoryColorMap}
                thumbnail={thumbnails[stripFileProtocol(img.source_path)]}
                onClick={(e) => {
                  setFocusedIdx(idx);
                  if (selectionMode || e.ctrlKey || e.metaKey || e.shiftKey) {
                    toggleSelectImage(img.id, e.shiftKey);
                  } else {
                    setSelectedImage(img);
                  }
                }}
                onToggleSelect={(shiftKey) => toggleSelectImage(img.id, shiftKey)}
                onContextMenu={(e) => {
                  e.preventDefault();
                  setFocusedIdx(idx);
                  setContextMenu({ x: e.clientX, y: e.clientY, image: img });
                }}
              />
            ))}
          </div>
        )}
      </div>

      {totalPages > 1 && (
        <div className="h-[32px] shrink-0 border-t border-[var(--border)] bg-[var(--surface)] px-3.5 flex items-center justify-between text-[12px] font-mono tabular-nums">
          <span className="text-[var(--text-secondary)]">
            {t('exp.pageOf', {
              page: currentPage,
              total: totalPages,
              count: filteredImages.length.toLocaleString(),
            })}
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setPage((p) => Math.max(1, p - 1));
                setFocusedIdx(null);
              }}
              disabled={currentPage === 1}
              className="btn-subtle h-[24px] px-2 text-[12px]"
            >
              <ChevronLeft size={13} strokeWidth={1.75} />
              <span>{t('exp.previous')}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setPage((p) => Math.min(totalPages, p + 1));
                setFocusedIdx(null);
              }}
              disabled={currentPage === totalPages}
              className="btn-subtle h-[24px] px-2 text-[12px]"
            >
              <span>{t('exp.next')}</span>
              <ChevronRight size={13} strokeWidth={1.75} />
            </button>
          </div>
        </div>
      )}

      {contextMenu && (
        <ContextMenu
          x={contextMenu.x}
          y={contextMenu.y}
          items={contextMenuItems}
          onClose={() => setContextMenu(null)}
        />
      )}

      {selectedImage && dataset && (
        <ImageDetailModal
          image={selectedImage}
          dataset={dataset}
          filteredImages={filteredImages}
          onSelectImage={setSelectedImage}
          onDatasetUpdated={(updated) => {
            setDataset(updated);
            const refreshed = updated.images.find((i) => i.id === selectedImage?.id) ?? null;
            setSelectedImage(refreshed);
          }}
          onClose={() => setSelectedImage(null)}
          onDelete={() => openDeleteConfirm([selectedImage])}
          hasConfirmOpen={confirmDeleteImages.length > 0}
        />
      )}

      {confirmDeleteImages.length > 0 && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/70 p-4"
          onClick={() => {
            if (!deleting) {
              setConfirmDeleteImages([]);
              setDeleteError(null);
            }
          }}
        >
          <div
            className="bg-[var(--surface)] border border-[var(--border-strong)] rounded-[6px] max-w-md w-full p-5 shadow-md"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="text-[14px] font-semibold text-[var(--text)]">
              {t('exp.deleteConfirmTitle')}
            </h3>
            <p className="mt-2 text-[12.5px] text-[var(--text-secondary)] break-words">
              {confirmDeleteImages.length === 1
                ? t('exp.deleteConfirmDesc', { name: confirmDeleteImages[0].file_name })
                : t('exp.deleteMultiConfirmDesc', { count: confirmDeleteImages.length })}
            </p>
            {deleteError && (
              <div className="mt-3 result-fail break-words">{deleteError}</div>
            )}
            <div className="mt-5 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setConfirmDeleteImages([]);
                  setDeleteError(null);
                }}
                disabled={deleting}
                className="btn-secondary"
              >
                {t('exp.cancel')}
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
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

function sortImages(list: UnifiedImage[], sortBy: SortBy): UnifiedImage[] {
  const copy = [...list];
  if (sortBy === 'ann_desc') {
    copy.sort(
      (a, b) =>
        b.annotations.length - a.annotations.length ||
        a.file_name.localeCompare(b.file_name, undefined, { numeric: true }),
    );
  } else if (sortBy === 'ann_asc') {
    copy.sort(
      (a, b) =>
        a.annotations.length - b.annotations.length ||
        a.file_name.localeCompare(b.file_name, undefined, { numeric: true }),
    );
  } else {
    copy.sort((a, b) => a.file_name.localeCompare(b.file_name, undefined, { numeric: true }));
  }
  return copy;
}

function stripFileProtocol(path: string): string {
  return path.replace(/^file:\/\//, '');
}

function imageSrc(path: string, thumbnail?: string): string {
  if (thumbnail && thumbnail.length > 0) return thumbnail;
  try {
    return convertFileSrc(path);
  } catch {
    return path;
  }
}


type DragMode = 'move' | 'nw' | 'ne' | 'sw' | 'se';

function bboxesEqual(a: BBox, b: BBox): boolean {
  return (
    Math.abs(a.x - b.x) < 1e-4 &&
    Math.abs(a.y - b.y) < 1e-4 &&
    Math.abs(a.width - b.width) < 1e-4 &&
    Math.abs(a.height - b.height) < 1e-4
  );
}

function computeDraggedBBox(
  orig: BBox,
  mode: DragMode,
  dx: number,
  dy: number,
  imgW: number,
  imgH: number,
): BBox {
  const minW = Math.min(2, imgW);
  const minH = Math.min(2, imgH);
  const bw = Math.min(imgW, Math.max(minW, orig.width));
  const bh = Math.min(imgH, Math.max(minH, orig.height));

  if (mode === 'move') {
    return {
      x: Math.max(0, Math.min(imgW - bw, orig.x + dx)),
      y: Math.max(0, Math.min(imgH - bh, orig.y + dy)),
      width: bw,
      height: bh,
    };
  }

  const right = Math.min(imgW, orig.x + bw);
  const bottom = Math.min(imgH, orig.y + bh);
  const left = Math.max(0, orig.x);
  const top = Math.max(0, orig.y);

  if (mode === 'nw') {
    const nx = Math.max(0, Math.min(right - minW, left + dx));
    const ny = Math.max(0, Math.min(bottom - minH, top + dy));
    return { x: nx, y: ny, width: right - nx, height: bottom - ny };
  }
  if (mode === 'ne') {
    const nRight = Math.min(imgW, Math.max(left + minW, right + dx));
    const ny = Math.max(0, Math.min(bottom - minH, top + dy));
    return { x: left, y: ny, width: nRight - left, height: bottom - ny };
  }
  if (mode === 'sw') {
    const nx = Math.max(0, Math.min(right - minW, left + dx));
    const nBottom = Math.min(imgH, Math.max(top + minH, bottom + dy));
    return { x: nx, y: top, width: right - nx, height: nBottom - top };
  }
  const nRight = Math.min(imgW, Math.max(left + minW, right + dx));
  const nBottom = Math.min(imgH, Math.max(top + minH, bottom + dy));
  return { x: left, y: top, width: nRight - left, height: nBottom - top };
}

function AnnotationSvgOverlay({
  annotations,
  width,
  height,
  screenScale,
  getCategoryColor,
  getCategorySkeleton,
  compact = false,
  selectedAnnId = null,
  editable = false,
  onSelectAnn,
  onUpdateBBox,
  onCommitBBox,
}: {
  annotations: UnifiedAnnotation[];
  width: number;
  height: number;
  screenScale?: number;
  getCategoryColor: (catId: number) => string;
  getCategorySkeleton?: (catId: number) => [number, number][] | undefined;
  compact?: boolean;
  selectedAnnId?: number | null;
  editable?: boolean;
  onSelectAnn?: (id: number | null) => void;
  onUpdateBBox?: (id: number, bbox: BBox) => void;
  onCommitBBox?: (id: number, bbox: BBox) => void;
}) {
  const w = width || 1;
  const h = height || 1;
  const invPx = !compact && screenScale && screenScale > 0 ? 1 / screenScale : null;
  const strokeW = invPx
    ? 1.75 * invPx
    : compact
      ? Math.max(w, h) * 0.008
      : Math.max(w, h) * 0.003;
  const selectedStrokeW = invPx ? 2.5 * invPx : strokeW * 1.6;
  const kpR = invPx
    ? 3.5 * invPx
    : compact
      ? Math.max(w, h) * 0.012
      : Math.max(w, h) * 0.006;
  const handleSize = invPx ? 10 * invPx : Math.max(w, h) * 0.018;
  const handleHalf = handleSize / 2;
  const handleHitSize = invPx ? 18 * invPx : handleSize * 1.7;
  const handleHitHalf = handleHitSize / 2;

  const svgRef = useRef<SVGSVGElement | null>(null);
  const didDragRef = useRef(false);
  const dragRef = useRef<{
    pointerId: number;
    annId: number;
    mode: DragMode;
    startClientX: number;
    startClientY: number;
    startPoint: { x: number; y: number };
    origBBox: BBox;
    lastBBox: BBox;
    exceededThreshold: boolean;
  } | null>(null);

  const clientToImage = (clientX: number, clientY: number) => {
    const svgEl = svgRef.current;
    if (!svgEl) return { x: 0, y: 0 };
    const rect = svgEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    const x = ((clientX - rect.left) / rect.width) * w;
    const y = ((clientY - rect.top) / rect.height) * h;
    return { x, y };
  };

  const startDrag = (e: React.PointerEvent<SVGRectElement>, ann: UnifiedAnnotation, mode: DragMode) => {
    if (!editable || e.button !== 0 || e.altKey) return;
    e.stopPropagation();
    e.preventDefault();
    onSelectAnn?.(ann.id);
    const startPoint = clientToImage(e.clientX, e.clientY);
    const origBBox: BBox = {
      x: ann.bbox.x,
      y: ann.bbox.y,
      width: Math.max(0, ann.bbox.width),
      height: Math.max(0, ann.bbox.height),
    };
    didDragRef.current = false;
    dragRef.current = {
      pointerId: e.pointerId,
      annId: ann.id,
      mode,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPoint,
      origBBox,
      lastBBox: origBBox,
      exceededThreshold: false,
    };
    try {
      svgRef.current?.setPointerCapture(e.pointerId);
    } catch {
      // ignore if pointer capture unavailable
    }
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!editable) return;
    const drag = dragRef.current;
    if (!drag || e.pointerId !== drag.pointerId) return;
    if (!drag.exceededThreshold) {
      if (Math.hypot(e.clientX - drag.startClientX, e.clientY - drag.startClientY) < 3) {
        return;
      }
      drag.exceededThreshold = true;
    }
    const pt = clientToImage(e.clientX, e.clientY);
    const next = computeDraggedBBox(
      drag.origBBox,
      drag.mode,
      pt.x - drag.startPoint.x,
      pt.y - drag.startPoint.y,
      w,
      h,
    );
    if (!bboxesEqual(drag.lastBBox, next)) {
      didDragRef.current = true;
      drag.lastBBox = next;
      onUpdateBBox?.(drag.annId, next);
    }
  };

  const finishDrag = (e: React.PointerEvent<SVGSVGElement>, cancelled: boolean) => {
    const drag = dragRef.current;
    if (!drag || e.pointerId !== drag.pointerId) return;
    dragRef.current = null;
    try {
      if (svgRef.current?.hasPointerCapture?.(e.pointerId)) {
        svgRef.current.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    if (cancelled) {
      if (drag.exceededThreshold && !bboxesEqual(drag.origBBox, drag.lastBBox)) {
        onUpdateBBox?.(drag.annId, drag.origBBox);
      }
    } else if (drag.exceededThreshold && !bboxesEqual(drag.origBBox, drag.lastBBox)) {
      onCommitBBox?.(drag.annId, drag.lastBBox);
    }
    if (didDragRef.current) {
      window.setTimeout(() => {
        didDragRef.current = false;
      }, 0);
    }
  };

  const renderAnnotations = useMemo(() => {
    if (!editable) return annotations;
    return [...annotations].sort((a, b) => {
      const aSel = selectedAnnId != null && a.id === selectedAnnId;
      const bSel = selectedAnnId != null && b.id === selectedAnnId;
      if (aSel !== bSel) return aSel ? 1 : -1;
      const areaA = Math.max(0, a.bbox.width) * Math.max(0, a.bbox.height);
      const areaB = Math.max(0, b.bbox.width) * Math.max(0, b.bbox.height);
      return areaB - areaA;
    });
  }, [annotations, editable, selectedAnnId]);

  const selectedBBoxAnn =
    editable && selectedAnnId != null
      ? annotations.find((a) => {
          const hasObb = Array.isArray(a.obb) && a.obb.length === 8;
          const hasSeg = Array.isArray(a.segmentation) && a.segmentation.some((p) => p.length >= 6);
          return a.id === selectedAnnId && !hasObb && !hasSeg;
        })
      : undefined;

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio={compact ? 'xMidYMid slice' : 'none'}
      className={`absolute inset-0 w-full h-full ${editable ? 'pointer-events-auto' : 'pointer-events-none'}`}
      onClick={(e) => {
        if (!editable) return;
        if (didDragRef.current) {
          didDragRef.current = false;
          return;
        }
        if (e.target === svgRef.current) {
          onSelectAnn?.(null);
        }
      }}
      onPointerMove={handlePointerMove}
      onPointerUp={(e) => finishDrag(e, false)}
      onPointerCancel={(e) => finishDrag(e, true)}
    >
      {renderAnnotations.map((ann, idx) => {
        const color = getCategoryColor(ann.category_id);
        const isSelected = selectedAnnId != null && ann.id === selectedAnnId;
        const hasObb = Array.isArray(ann.obb) && ann.obb.length === 8;
        const hasSeg = Array.isArray(ann.segmentation) && ann.segmentation.some((p) => p.length >= 6);
        const hasKpts = Array.isArray(ann.keypoints) && ann.keypoints.length > 0;
        const skeleton = getCategorySkeleton?.(ann.category_id);
        const draftDash = ann.is_draft ? `${strokeW * 4} ${strokeW * 2}` : undefined;

        return (
          <g key={ann.id ?? idx}>
            {hasSeg &&
              ann.segmentation!.map((poly, pIdx) => {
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
                    fillOpacity={isSelected ? 0.3 : 0.22}
                    stroke={color}
                    strokeWidth={isSelected ? selectedStrokeW : strokeW}
                    strokeDasharray={draftDash}
                    pointerEvents={editable ? 'all' : undefined}
                    data-ann-interactive={editable ? 'true' : undefined}
                    className={editable ? 'cursor-pointer' : undefined}
                    onClick={(e) => {
                      if (!editable || e.altKey) return;
                      e.stopPropagation();
                      onSelectAnn?.(ann.id);
                    }}
                  />
                );
              })}

            {hasObb && (() => {
              const o = ann.obb!;
              const pts = `${o[0]},${o[1]} ${o[2]},${o[3]} ${o[4]},${o[5]} ${o[6]},${o[7]}`;
              return (
                <>
                  <polygon
                    points={pts}
                    fill={color}
                    fillOpacity={isSelected ? 0.24 : 0.14}
                    stroke={color}
                    strokeWidth={isSelected ? selectedStrokeW : strokeW}
                    strokeDasharray={draftDash}
                    pointerEvents={editable ? 'all' : undefined}
                    data-ann-interactive={editable ? 'true' : undefined}
                    className={editable ? 'cursor-pointer' : undefined}
                    onClick={(e) => {
                      if (!editable || e.altKey) return;
                      e.stopPropagation();
                      onSelectAnn?.(ann.id);
                    }}
                  />
                  <line
                    x1={o[0]}
                    y1={o[1]}
                    x2={o[2]}
                    y2={o[3]}
                    stroke="#ffffff"
                    strokeWidth={strokeW * 0.6}
                    strokeOpacity={0.85}
                    className="pointer-events-none"
                  />
                </>
              );
            })()}

            {(!hasSeg && !hasObb) && (
              <rect
                x={ann.bbox.x}
                y={ann.bbox.y}
                width={Math.max(0, ann.bbox.width)}
                height={Math.max(0, ann.bbox.height)}
                fill={editable ? (isSelected ? color : 'transparent') : 'none'}
                fillOpacity={editable ? (isSelected ? 0.16 : 1) : undefined}
                stroke={color}
                strokeWidth={editable && isSelected ? selectedStrokeW : strokeW}
                strokeDasharray={
                  draftDash ?? (hasKpts ? `${strokeW * 3} ${strokeW * 2}` : undefined)
                }
                pointerEvents={editable ? 'all' : undefined}
                data-ann-interactive={editable ? 'true' : undefined}
                className={editable ? (isSelected ? 'cursor-move' : 'cursor-pointer') : undefined}
                onPointerDown={(e) => startDrag(e, ann, 'move')}
                onClick={(e) => {
                  if (!editable || e.altKey) return;
                  e.stopPropagation();
                }}
              />
            )}

            {hasKpts && skeleton &&
              skeleton.map(([a, b], sIdx) => {
                const kpA = ann.keypoints![a - 1];
                const kpB = ann.keypoints![b - 1];
                if (!kpA || !kpB || kpA.visibility === 0 || kpB.visibility === 0) return null;
                return (
                  <line
                    key={sIdx}
                    x1={kpA.x}
                    y1={kpA.y}
                    x2={kpB.x}
                    y2={kpB.y}
                    stroke={color}
                    strokeWidth={strokeW * 0.9}
                    strokeOpacity={0.85}
                    className="pointer-events-none"
                  />
                );
              })}

            {hasKpts &&
              ann.keypoints!.map((kp, kIdx) => {
                if (kp.visibility === 0) return null;
                return (
                  <circle
                    key={kIdx}
                    cx={kp.x}
                    cy={kp.y}
                    r={kpR}
                    fill={kp.visibility >= 2 ? color : '#ffffff'}
                    stroke={color}
                    strokeWidth={strokeW * 0.6}
                    className="pointer-events-none"
                  />
                );
              })}
          </g>
        );
      })}

      {selectedBBoxAnn && (() => {
        const color = getCategoryColor(selectedBBoxAnn.category_id);
        const bx = selectedBBoxAnn.bbox.x;
        const by = selectedBBoxAnn.bbox.y;
        const bw = Math.max(0, selectedBBoxAnn.bbox.width);
        const bh = Math.max(0, selectedBBoxAnn.bbox.height);
        const corners: { mode: 'nw' | 'ne' | 'sw' | 'se'; cx: number; cy: number; cursor: string }[] = [
          { mode: 'nw', cx: bx, cy: by, cursor: 'nwse-resize' },
          { mode: 'ne', cx: bx + bw, cy: by, cursor: 'nesw-resize' },
          { mode: 'sw', cx: bx, cy: by + bh, cursor: 'nesw-resize' },
          { mode: 'se', cx: bx + bw, cy: by + bh, cursor: 'nwse-resize' },
        ];
        return (
          <g>
            {corners.map((c) => (
              <g key={c.mode}>
                <rect
                  x={c.cx - handleHalf}
                  y={c.cy - handleHalf}
                  width={handleSize}
                  height={handleSize}
                  fill="#ffffff"
                  stroke={color}
                  strokeWidth={invPx ? 1.5 * invPx : strokeW}
                  className="pointer-events-none"
                />
                <rect
                  x={c.cx - handleHitHalf}
                  y={c.cy - handleHitHalf}
                  width={handleHitSize}
                  height={handleHitSize}
                  fill="transparent"
                  pointerEvents="all"
                  data-ann-interactive="true"
                  style={{ cursor: c.cursor }}
                  onPointerDown={(e) => startDrag(e, selectedBBoxAnn, c.mode)}
                  onClick={(e) => e.stopPropagation()}
                />
              </g>
            ))}
          </g>
        );
      })()}
    </svg>
  );
}

function getAnnotationBadge(ann: UnifiedAnnotation): string {
  if (ann.keypoints && ann.keypoints.length > 0) return `POSE(${ann.keypoints.length})`;
  if (ann.obb && ann.obb.length === 8) return 'OBB';
  if (ann.segmentation && ann.segmentation.some((p) => p.length >= 6)) return 'SEG';
  return 'BOX';
}

function ImageTile({
  image,
  selected,
  checked,
  focused,
  selectionMode,
  showBBoxes,
  categoryColorMap,
  thumbnail,
  onClick,
  onToggleSelect,
  onContextMenu,
}: {
  image: UnifiedImage;
  selected: boolean;
  checked: boolean;
  focused: boolean;
  selectionMode: boolean;
  showBBoxes: boolean;
  categoryColorMap: Map<number, string>;
  thumbnail?: string;
  onClick: (e: React.MouseEvent<HTMLDivElement>) => void;
  onToggleSelect: (shiftKey: boolean) => void;
  onContextMenu: (e: React.MouseEvent<HTMLDivElement>) => void;
}) {
  const { t } = useI18n();
  const annCount = image.annotations.length;
  const path = stripFileProtocol(image.source_path);

  const borderClass =
    checked || selected
      ? 'border-[1.5px] border-[var(--accent)]'
      : focused
        ? 'border border-[var(--accent)]'
        : 'border border-[var(--border)] hover:border-[var(--border-strong)]';

  return (
    <div
      onClick={onClick}
      onContextMenu={onContextMenu}
      className={`group relative flex flex-col rounded-[4px] overflow-hidden bg-[var(--surface)] transition-colors cursor-pointer ${borderClass}`}
    >
      <div className="relative aspect-[4/3] w-full bg-[var(--bg-subtle)] overflow-hidden">
        <img
          src={imageSrc(path, thumbnail)}
          alt={image.file_name}
          className="w-full h-full object-cover block"
          loading="lazy"
          onError={(e) => {
            (e.currentTarget as HTMLImageElement).style.opacity = '0.2';
          }}
        />
        {showBBoxes && image.width > 0 && image.height > 0 && (
          <AnnotationSvgOverlay
            annotations={image.annotations}
            width={image.width}
            height={image.height}
            getCategoryColor={(id) => categoryColorMap.get(id) || '#e8833a'}
            compact
          />
        )}
        {checked && <div className="absolute inset-0 bg-accent/10 pointer-events-none" />}
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onToggleSelect(e.shiftKey);
          }}
          title={t('exp.selectMode')}
          aria-label={t('exp.selectMode')}
          aria-pressed={checked}
          className={`w-4 h-4 rounded-[3px] border flex items-center justify-center absolute top-1.5 left-1.5 transition-opacity ${
            checked
              ? 'bg-[var(--accent)] border-[var(--accent)] text-[#121315] opacity-100'
              : selectionMode
                ? 'bg-black/55 border-white/75 text-transparent opacity-100'
                : 'bg-black/55 border-white/75 text-transparent opacity-0 group-hover:opacity-100 focus:opacity-100'
          }`}
        >
          <Check size={11} strokeWidth={2.5} />
        </button>
      </div>
      <div className="h-[26px] px-2 bg-[var(--surface)] border-t border-[var(--border)] flex items-center justify-between gap-1.5">
        <span
          className="text-[11.5px] font-mono text-[var(--text)] truncate"
          title={image.file_name}
        >
          {image.file_name}
        </span>
        <span
          className={`text-[11px] font-mono tabular-nums shrink-0 ${
            annCount === 0 ? 'text-[var(--warning)]' : 'text-[var(--text-secondary)]'
          }`}
        >
          {annCount}
        </span>
      </div>
    </div>
  );
}

function ImageDetailModal({
  image,
  dataset,
  filteredImages,
  onSelectImage,
  onDatasetUpdated,
  onClose,
  onDelete,
  hasConfirmOpen,
}: {
  image: UnifiedImage;
  dataset: UnifiedDataset;
  filteredImages: UnifiedImage[];
  onSelectImage: (img: UnifiedImage) => void;
  onDatasetUpdated: (updated: UnifiedDataset) => void;
  onClose: () => void;
  onDelete: () => void;
  hasConfirmOpen: boolean;
}) {
  const { t } = useI18n();
  const path = stripFileProtocol(image.source_path);
  const currentIdx = filteredImages.findIndex((img) => img.id === image.id);
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx !== -1 && currentIdx < filteredImages.length - 1;
  const isYolo = image.source_format.type === 'YOLO';

  const [draftAnns, setDraftAnns] = useState<UnifiedAnnotation[]>(image.annotations);
  const [selectedAnnId, setSelectedAnnId] = useState<number | null>(null);
  const [undoStack, setUndoStack] = useState<UnifiedAnnotation[][]>([]);
  const [saving, setSaving] = useState(false);
  const [saveFeedback, setSaveFeedback] = useState<{ text: string; isError?: boolean } | null>(null);
  const [saveToDisk, setSaveToDisk] = useState<boolean>(isYolo);
  const [viewportSize, setViewportSize] = useState<{ vw: number; vh: number }>({ vw: 0, vh: 0 });
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState<boolean>(false);

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const zoomRef = useRef<number>(1);
  const panRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const didPanRef = useRef<boolean>(false);
  const panDragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    origPan: { x: number; y: number };
    didMove: boolean;
  } | null>(null);

  const draftAnnsRef = useRef<UnifiedAnnotation[]>(draftAnns);
  draftAnnsRef.current = draftAnns;
  const preDragAnnsRef = useRef<UnifiedAnnotation[] | null>(null);
  const feedbackTimerRef = useRef<number | null>(null);

  const setViewTransform = useCallback((nextZoom: number, nextPan: { x: number; y: number }) => {
    zoomRef.current = nextZoom;
    panRef.current = nextPan;
    setZoom(nextZoom);
    setPan(nextPan);
  }, []);

  const resetZoom = useCallback(() => {
    setViewTransform(1, { x: 0, y: 0 });
  }, [setViewTransform]);

  const zoomByFactor = useCallback(
    (factor: number) => {
      const currZoom = zoomRef.current;
      const currPan = panRef.current;
      const nextZoom = Math.min(8, Math.max(1, currZoom * factor));
      if (nextZoom <= 1.005) {
        setViewTransform(1, { x: 0, y: 0 });
        return;
      }
      const ratio = nextZoom / currZoom;
      setViewTransform(nextZoom, { x: currPan.x * ratio, y: currPan.y * ratio });
    },
    [setViewTransform],
  );

  useEffect(() => {
    setDraftAnns(image.annotations);
  }, [image.annotations]);

  useEffect(() => {
    setDraftAnns(image.annotations);
    setSelectedAnnId(null);
    setUndoStack([]);
    setSaveFeedback(null);
    setSaveToDisk(image.source_format.type === 'YOLO');
    preDragAnnsRef.current = null;
    panDragRef.current = null;
    didPanRef.current = false;
    setIsPanning(false);
    setViewTransform(1, { x: 0, y: 0 });
  }, [image.id, setViewTransform]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      setViewportSize({ vw: rect.width, vh: rect.height });
    };
    measure();
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        setViewportSize({ vw: width, vh: height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const viewportEl = viewportRef.current;
    if (!viewportEl) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.deltaY === 0) return;
      const currZoom = zoomRef.current;
      const currPan = panRef.current;
      const nextZoom = Math.min(8, Math.max(1, currZoom * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
      if (nextZoom <= 1.005) {
        setViewTransform(1, { x: 0, y: 0 });
        return;
      }
      const vpRect = viewportEl.getBoundingClientRect();
      const cx = e.clientX - (vpRect.left + vpRect.width / 2);
      const cy = e.clientY - (vpRect.top + vpRect.height / 2);
      const ratio = nextZoom / currZoom;
      const nextPanX = cx - (cx - currPan.x) * ratio;
      const nextPanY = cy - (cy - currPan.y) * ratio;
      setViewTransform(nextZoom, { x: nextPanX, y: nextPanY });
    };

    viewportEl.addEventListener('wheel', onWheel, { passive: false });
    return () => viewportEl.removeEventListener('wheel', onWheel);
  }, [setViewTransform]);

  useEffect(() => {
    return () => {
      if (feedbackTimerRef.current !== null) {
        window.clearTimeout(feedbackTimerRef.current);
      }
    };
  }, []);

  const showFeedback = useCallback((text: string, isError = false) => {
    if (feedbackTimerRef.current !== null) {
      window.clearTimeout(feedbackTimerRef.current);
      feedbackTimerRef.current = null;
    }
    setSaveFeedback({ text, isError });
    if (!isError) {
      feedbackTimerRef.current = window.setTimeout(() => {
        setSaveFeedback(null);
        feedbackTimerRef.current = null;
      }, 2600);
    }
  }, []);

  const persistAnnotations = useCallback(
    async (
      nextAnns: UnifiedAnnotation[],
      pushUndo = true,
      undoSnapshot?: UnifiedAnnotation[],
    ): Promise<boolean> => {
      const prevAnns = undoSnapshot ?? draftAnnsRef.current;
      preDragAnnsRef.current = null;
      if (pushUndo) {
        setUndoStack((prev) => [...prev.slice(-29), prevAnns]);
      }
      setDraftAnns(nextAnns);
      setSaving(true);
      setSaveFeedback(null);
      try {
        const updated = await invoke<UnifiedDataset>('update_image_annotations', {
          imageId: image.id,
          annotations: nextAnns,
          saveToDisk,
        });
        onDatasetUpdated(updated);
        showFeedback(
          image.source_format.type === 'YOLO' && saveToDisk
            ? t('exp.savedToDisk')
            : t('exp.savedInMemory'),
        );
        return true;
      } catch (err) {
        const msg = typeof err === 'string' ? err : (err as Error)?.message ?? String(err);
        setDraftAnns(prevAnns);
        showFeedback(t('exp.saveError', { error: msg }), true);
        return false;
      } finally {
        setSaving(false);
      }
    },
    [image.id, image.source_format.type, saveToDisk, onDatasetUpdated, showFeedback, t],
  );

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0 || saving) return;
    const prevSnapshot = undoStack[undoStack.length - 1];
    setUndoStack((prev) => prev.slice(0, -1));
    if (selectedAnnId !== null && !prevSnapshot.some((a) => a.id === selectedAnnId)) {
      setSelectedAnnId(null);
    }
    persistAnnotations(prevSnapshot, false);
  }, [undoStack, saving, selectedAnnId, persistAnnotations]);

  const handleApproveAllDrafts = useCallback(async () => {
    if (saving) return;
    const prevAnns = draftAnnsRef.current;
    preDragAnnsRef.current = null;
    setUndoStack((prev) => [...prev.slice(-29), prevAnns]);
    setDraftAnns((curr) => curr.map((a) => (a.is_draft ? { ...a, is_draft: false } : a)));
    setSaving(true);
    setSaveFeedback(null);
    try {
      const updated = await invoke<UnifiedDataset>('approve_image_drafts', {
        imageId: image.id,
        saveToDisk,
      });
      onDatasetUpdated(updated);
      showFeedback(
        image.source_format.type === 'YOLO' && saveToDisk
          ? t('exp.savedToDisk')
          : t('exp.savedInMemory'),
      );
    } catch (err) {
      const msg = typeof err === 'string' ? err : (err as Error)?.message ?? String(err);
      setDraftAnns(prevAnns);
      showFeedback(t('exp.saveError', { error: msg }), true);
    } finally {
      setSaving(false);
    }
  }, [saving, image.id, image.source_format.type, saveToDisk, onDatasetUpdated, showFeedback, t]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (hasConfirmOpen) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') {
        return;
      }

      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        if (selectedAnnId !== null) {
          setSelectedAnnId(null);
        } else {
          onClose();
        }
        return;
      }

      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z') {
        if (undoStack.length > 0 && !saving) {
          e.preventDefault();
          handleUndo();
        }
        return;
      }

      if ((e.key === 'Delete' || e.key === 'Backspace') && selectedAnnId !== null && !saving) {
        e.preventDefault();
        const nextAnns = draftAnnsRef.current.filter((a) => a.id !== selectedAnnId);
        setSelectedAnnId(null);
        persistAnnotations(nextAnns);
        return;
      }

      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === '+' || e.key === '=') {
          e.preventDefault();
          zoomByFactor(1.25);
          return;
        }
        if (e.key === '-' || e.key === '_') {
          e.preventDefault();
          zoomByFactor(1 / 1.25);
          return;
        }
        if (e.key === '0') {
          e.preventDefault();
          resetZoom();
          return;
        }
      }

      if (e.key === 'ArrowLeft' && hasPrev) {
        e.preventDefault();
        onSelectImage(filteredImages[currentIdx - 1]);
      } else if (e.key === 'ArrowRight' && hasNext) {
        e.preventDefault();
        onSelectImage(filteredImages[currentIdx + 1]);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [
    hasConfirmOpen,
    hasPrev,
    hasNext,
    currentIdx,
    filteredImages,
    onSelectImage,
    selectedAnnId,
    undoStack.length,
    saving,
    handleUndo,
    persistAnnotations,
    onClose,
    zoomByFactor,
    resetZoom,
  ]);

  const draftCount = useMemo(
    () => draftAnns.filter((a) => a.is_draft).length,
    [draftAnns],
  );

  const imgW = image.width || 1;
  const imgH = image.height || 1;
  const fitScale =
    viewportSize.vw > 0 && viewportSize.vh > 0
      ? Math.min(
          Math.max(1, viewportSize.vw - 24) / imgW,
          Math.max(1, viewportSize.vh - 24) / imgH,
        )
      : 1;
  const baseW = Math.max(1, imgW * fitScale);
  const baseH = Math.max(1, imgH * fitScale);
  const screenScale = baseW > 0 && imgW > 0 ? (baseW * zoom) / imgW : undefined;

  const handleViewportPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const isForcePan = e.button === 1 || (e.altKey && e.button === 0);
    if (!isForcePan) {
      if (e.button !== 0 || zoomRef.current <= 1) return;
      if ((e.target as Element | null)?.closest?.('[data-ann-interactive="true"]')) return;
    }
    e.preventDefault();
    panDragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origPan: { ...panRef.current },
      didMove: false,
    };
    setIsPanning(true);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
  };

  const handleViewportPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const pd = panDragRef.current;
    if (!pd || e.pointerId !== pd.pointerId) return;
    const dx = e.clientX - pd.startX;
    const dy = e.clientY - pd.startY;
    if (!pd.didMove && Math.hypot(dx, dy) >= 3) {
      pd.didMove = true;
    }
    if (pd.didMove) {
      setViewTransform(zoomRef.current, { x: pd.origPan.x + dx, y: pd.origPan.y + dy });
    }
  };

  const finishViewportPan = (e: React.PointerEvent<HTMLDivElement>) => {
    const pd = panDragRef.current;
    if (!pd || e.pointerId !== pd.pointerId) return;
    panDragRef.current = null;
    setIsPanning(false);
    if (pd.didMove) {
      didPanRef.current = true;
      window.setTimeout(() => {
        didPanRef.current = false;
      }, 0);
    }
    try {
      if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-2 sm:p-4"
      onClick={onClose}
    >
      <div
        className="bg-[var(--surface)] border border-[var(--border-strong)] rounded-[6px] w-[95vw] max-w-[1440px] h-[92vh] flex flex-col shadow-md overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="h-[44px] px-3.5 border-b border-[var(--border)] flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <h3 className="font-mono text-[13px] font-medium text-[var(--text)] truncate min-w-0">
              {image.file_name}
            </h3>
            <span className="text-[11.5px] font-mono tabular-nums text-[var(--text-secondary)] shrink-0">
              {image.width}×{image.height}
            </span>
            {currentIdx !== -1 && (
              <span className="text-[11.5px] font-mono tabular-nums text-[var(--text-muted)] shrink-0">
                {currentIdx + 1} / {filteredImages.length}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => hasPrev && onSelectImage(filteredImages[currentIdx - 1])}
              disabled={!hasPrev}
              className="icon-btn border border-[var(--border)] disabled:opacity-40 disabled:pointer-events-none"
              aria-label={t('exp.previous')}
            >
              <ChevronLeft size={14} strokeWidth={1.75} />
            </button>
            <button
              type="button"
              onClick={() => hasNext && onSelectImage(filteredImages[currentIdx + 1])}
              disabled={!hasNext}
              className="icon-btn border border-[var(--border)] disabled:opacity-40 disabled:pointer-events-none"
              aria-label={t('exp.next')}
            >
              <ChevronRight size={14} strokeWidth={1.75} />
            </button>
            <button
              type="button"
              onClick={onDelete}
              className="btn-danger h-[28px] px-2.5 text-[12px] ml-1"
            >
              <Trash2 size={13} strokeWidth={1.75} />
              <span>{t('exp.deleteImage')}</span>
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
        <div className="flex-1 min-h-0 overflow-hidden flex flex-col md:flex-row">
          <div
            ref={viewportRef}
            className={`relative flex-1 min-w-0 min-h-0 overflow-hidden bg-[var(--bg-subtle)] flex items-center justify-center select-none ${
              isPanning ? 'cursor-grabbing' : zoom > 1 ? 'cursor-grab' : ''
            }`}
            onMouseDown={(e) => {
              if (e.button === 1) e.preventDefault();
            }}
            onAuxClick={(e) => {
              if (e.button === 1) e.preventDefault();
            }}
            onPointerDown={handleViewportPointerDown}
            onPointerMove={handleViewportPointerMove}
            onPointerUp={finishViewportPan}
            onPointerCancel={finishViewportPan}
            onClickCapture={(e) => {
              if (didPanRef.current) {
                didPanRef.current = false;
                e.stopPropagation();
              }
            }}
            onClick={(e) => {
              if (e.target === viewportRef.current) {
                setSelectedAnnId(null);
              }
            }}
          >
            <div
              className="relative shrink-0"
              style={{
                width: `${baseW}px`,
                height: `${baseH}px`,
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                transformOrigin: 'center center',
              }}
            >
              <img
                src={imageSrc(path)}
                alt={image.file_name}
                className="block w-full h-full select-none pointer-events-none"
                draggable={false}
              />
              <AnnotationSvgOverlay
                annotations={draftAnns}
                width={imgW}
                height={imgH}
                screenScale={screenScale}
                getCategoryColor={(id) => dataset.categories.find((c) => c.id === id)?.color || '#e8833a'}
                getCategorySkeleton={(id) => dataset.categories.find((c) => c.id === id)?.skeleton}
                selectedAnnId={selectedAnnId}
                editable
                onSelectAnn={setSelectedAnnId}
                onUpdateBBox={(id, bbox) => {
                  if (!preDragAnnsRef.current) {
                    preDragAnnsRef.current = draftAnnsRef.current;
                  }
                  setDraftAnns((prev) =>
                    prev.map((a) => (a.id === id ? { ...a, bbox } : a)),
                  );
                }}
                onCommitBBox={(id, bbox) => {
                  const snapshot = preDragAnnsRef.current ?? draftAnnsRef.current;
                  preDragAnnsRef.current = null;
                  const nextAnns = draftAnnsRef.current.map((a) =>
                    a.id === id ? { ...a, bbox, area: bbox.width * bbox.height } : a,
                  );
                  persistAnnotations(nextAnns, true, snapshot);
                }}
              />
              {draftAnns.map((ann: UnifiedAnnotation, idx: number) => {
                const cat = dataset.categories.find((c) => c.id === ann.category_id);
                const bbox = ann.bbox;
                const color = cat?.color || '#e8833a';
                return (
                  <div
                    key={ann.id ?? idx}
                    className="absolute pointer-events-none"
                    style={{
                      left: `${(bbox.x / imgW) * 100}%`,
                      top: `${(bbox.y / imgH) * 100}%`,
                    }}
                  >
                    <div
                      className="absolute bottom-0.5 left-0 px-1 py-0.5 text-[10.5px] font-mono font-medium text-white rounded-[3px] whitespace-nowrap pointer-events-none"
                      style={{
                        backgroundColor: color,
                        transform: `scale(${1 / zoom})`,
                        transformOrigin: 'bottom left',
                      }}
                    >
                      {cat?.name}
                    </div>
                  </div>
                );
              })}
            </div>

            <div
              className="absolute bottom-3 left-3 z-20 flex items-center gap-1 px-1.5 py-1 rounded-[5px] bg-[var(--surface)]/90 backdrop-blur border border-[var(--border)] shadow-sm"
              onPointerDown={(e) => e.stopPropagation()}
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                onClick={() => zoomByFactor(1 / 1.25)}
                disabled={zoom <= 1}
                className="icon-btn h-[24px] w-[24px] disabled:opacity-40 disabled:pointer-events-none"
                title="Zoom out (-)"
                aria-label="Zoom out"
              >
                <ZoomOut size={13} strokeWidth={1.75} />
              </button>
              <button
                type="button"
                onClick={resetZoom}
                className="px-1.5 h-[24px] rounded-[3px] text-[11px] font-mono tabular-nums text-[var(--text)] hover:bg-[var(--bg-subtle)] transition-colors"
                title="Reset zoom (0)"
              >
                {Math.round(zoom * 100)}%
              </button>
              <button
                type="button"
                onClick={() => zoomByFactor(1.25)}
                disabled={zoom >= 8}
                className="icon-btn h-[24px] w-[24px] disabled:opacity-40 disabled:pointer-events-none"
                title="Zoom in (+)"
                aria-label="Zoom in"
              >
                <ZoomIn size={13} strokeWidth={1.75} />
              </button>
              <button
                type="button"
                onClick={resetZoom}
                className="icon-btn h-[24px] w-[24px]"
                title="Fit to viewport (0)"
                aria-label="Fit to viewport"
              >
                <Maximize2 size={12.5} strokeWidth={1.75} />
              </button>
            </div>
          </div>
          <div className="w-full md:w-80 shrink-0 border-t md:border-t-0 md:border-l border-[var(--border)] bg-[var(--surface)] p-3.5 overflow-y-auto max-h-[40vh] md:max-h-none flex flex-col gap-2.5">
            <div className="flex flex-col gap-1.5 pb-2 border-b border-[var(--border)]">
              <div className="flex items-center justify-between gap-2">
                <h4 className="text-[12.5px] font-semibold text-[var(--text)]">
                  {t('exp.annotations', { count: draftAnns.length })}
                </h4>
                <button
                  type="button"
                  onClick={handleUndo}
                  disabled={undoStack.length === 0 || saving}
                  title={t('exp.undoEdit')}
                  className="btn-secondary h-[24px] px-2 text-[11px] gap-1"
                >
                  <Undo2 size={12} strokeWidth={1.75} />
                  <span>{t('exp.undoEdit')}</span>
                </button>
              </div>
              <p className="text-[11px] text-[var(--text-muted)] leading-snug">
                {t('exp.quickFixHint')}
              </p>
              {isYolo && (
                <label className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={saveToDisk}
                    onChange={(e) => setSaveToDisk(e.target.checked)}
                    className="w-3.5 h-3.5 rounded-[3px] accent-[var(--accent)] cursor-pointer"
                  />
                  <span>{t('exp.saveToDisk')}</span>
                </label>
              )}
              {draftCount > 0 && (
                <button
                  type="button"
                  onClick={handleApproveAllDrafts}
                  disabled={saving}
                  className="btn-primary h-[26px] px-2.5 text-[11.5px] w-full justify-center"
                >
                  <Check size={13} strokeWidth={2} />
                  <span>{t('exp.approveAllDrafts', { count: draftCount })}</span>
                </button>
              )}
              {(saving || saveFeedback) && (
                <div
                  className={`px-2 py-1 rounded-[4px] border text-[11px] flex items-start gap-1.5 ${
                    saving
                      ? 'bg-[var(--bg-subtle)] border-[var(--border)] text-[var(--text-secondary)]'
                      : saveFeedback?.isError
                        ? 'bg-[var(--danger-soft)] border-[var(--danger)]/30 text-[var(--danger-text-soft)]'
                        : 'bg-[var(--success-soft)] border-[var(--success)]/30 text-[var(--success-text-soft)]'
                  }`}
                >
                  {saving && <Loader2 size={11.5} className="animate-spin shrink-0" />}
                  <span className="whitespace-normal break-words leading-snug">
                    {saving ? t('exp.savingAnnotations') : saveFeedback?.text}
                  </span>
                </div>
              )}
            </div>

            {draftAnns.length === 0 ? (
              <p className="text-[12px] text-[var(--text-muted)]">{t('exp.noAnnotations')}</p>
            ) : (
              <ul className="space-y-1.5">
                {draftAnns.map((ann, idx) => {
                  const cat = dataset.categories.find((c) => c.id === ann.category_id);
                  const isSelected = selectedAnnId === ann.id;
                  return (
                    <li
                      key={ann.id ?? idx}
                      onClick={() => setSelectedAnnId(ann.id)}
                      className={`flex flex-col gap-1.5 px-2 py-1.5 bg-[var(--bg-subtle)] border rounded-[4px] min-w-0 cursor-pointer transition-colors ${
                        isSelected
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                          : 'border-[var(--border)] hover:border-[var(--border-strong)]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1.5 min-w-0">
                        <div className="flex items-center gap-1.5 min-w-0 flex-1">
                          <span
                            className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                            style={{ backgroundColor: cat?.color || '#e8833a' }}
                          />
                          <select
                            value={ann.category_id}
                            aria-label={t('exp.changeClass')}
                            disabled={saving}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => {
                              const nextCatId = Number(e.target.value);
                              if (nextCatId === ann.category_id) return;
                              const nextAnns = draftAnns.map((a) =>
                                a.id === ann.id ? { ...a, category_id: nextCatId } : a,
                              );
                              persistAnnotations(nextAnns);
                            }}
                            className="input h-[24px] text-[11.5px] py-0 px-1.5 min-w-0 flex-1"
                          >
                            {dataset.categories.map((c) => (
                              <option key={c.id} value={c.id}>
                                {c.name}
                              </option>
                            ))}
                          </select>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {ann.is_draft && (
                            <button
                              type="button"
                              disabled={saving}
                              title={t('exp.approveDraft')}
                              aria-label={t('exp.approveDraft')}
                              onClick={(e) => {
                                e.stopPropagation();
                                const nextAnns = draftAnns.map((a) =>
                                  a.id === ann.id ? { ...a, is_draft: false } : a,
                                );
                                persistAnnotations(nextAnns);
                              }}
                              className="icon-btn h-[22px] w-[22px] border border-[var(--border)] text-[var(--success)] hover:border-[var(--success)] hover:bg-[var(--success-soft)]"
                            >
                              <Check size={12} strokeWidth={2} />
                            </button>
                          )}
                          <button
                            type="button"
                            disabled={saving}
                            title={t('exp.deleteAnnotation')}
                            aria-label={t('exp.deleteAnnotation')}
                            onClick={(e) => {
                              e.stopPropagation();
                              const nextAnns = draftAnns.filter((a) => a.id !== ann.id);
                              if (selectedAnnId === ann.id) {
                                setSelectedAnnId(null);
                              }
                              persistAnnotations(nextAnns);
                            }}
                            className="icon-btn h-[22px] w-[22px] border border-[var(--border)] text-[var(--text-muted)] hover:text-[var(--danger)] hover:border-[var(--danger)] hover:bg-[var(--danger-soft)]"
                          >
                            <Trash2 size={12} strokeWidth={1.75} />
                          </button>
                        </div>
                      </div>
                      <div className="flex items-center justify-between gap-1.5 min-w-0">
                        <div className="flex items-center gap-1 min-w-0">
                          <span className="px-1 py-0.2 rounded-[2px] border border-[var(--border)] bg-[var(--surface)] text-[9.5px] font-mono text-[var(--text-muted)]">
                            {getAnnotationBadge(ann)}
                          </span>
                          {ann.is_draft && (
                            <span className="px-1 py-0.2 rounded-[2px] border border-[var(--accent-soft-border)] bg-[var(--accent-soft)] text-[9.5px] font-mono text-[var(--accent-text-soft)]">
                              {t('exp.draftBadge')}
                              {typeof ann.confidence === 'number'
                                ? ` ${Math.round(ann.confidence * 100)}%`
                                : ''}
                            </span>
                          )}
                        </div>
                        <span className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)] shrink-0">
                          [{ann.bbox.x.toFixed(0)}, {ann.bbox.y.toFixed(0)}, {ann.bbox.width.toFixed(0)}, {ann.bbox.height.toFixed(0)}]
                        </span>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

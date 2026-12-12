import { ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { useNavigate } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  FolderOpen,
  Loader2,
  ScanSearch,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { useDataset } from '../hooks/useDataset';
import { usePageHeaderActions } from '../hooks/useShellHeader';
import { useOperationStatus } from '../hooks/useOperationStatus';
import ContextMenu, { ContextMenuItem } from '../components/ContextMenu';
import BBoxAnalyticsPanel from '../components/BBoxAnalyticsPanel';
import BlurryReviewModal from '../components/BlurryReviewModal';
import DuplicateCompareModal from '../components/DuplicateCompareModal';
import { useI18n } from '../i18n';
import { readAppSettings } from '../utils/appSettings';
import {
  DatasetHealthReport,
  HealthIssueImage,
  QualityAnalysisReport,
  UnifiedDataset,
} from '../types/dataset';

type HealthCategory = 'missing' | 'empty' | 'oob' | 'degenerate' | 'duplicates';
type CleanTarget = 'duplicates' | 'blurry';
type SortKey = 'name' | 'annotations' | 'images' | 'pct';
type SortDir = 'asc' | 'desc';

interface ClassRow {
  id: number;
  name: string;
  color: string;
  annotations: number;
  images: number;
  pct: number;
}

type ParsedClassNames =
  | { kind: 'array'; names: string[] }
  | { kind: 'map'; names: Record<number, string> };

function stripYamlScalar(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return '';
  if (trimmed.startsWith("'")) {
    let out = '';
    for (let i = 1; i < trimmed.length; i += 1) {
      if (trimmed[i] === "'") {
        if (trimmed[i + 1] === "'") {
          out += "'";
          i += 1;
        } else {
          return out.trim();
        }
      } else {
        out += trimmed[i];
      }
    }
    return out.trim();
  }
  if (trimmed.startsWith('"')) {
    let out = '';
    for (let i = 1; i < trimmed.length; i += 1) {
      if (trimmed[i] === '\\' && i + 1 < trimmed.length) {
        out += trimmed[i + 1];
        i += 1;
      } else if (trimmed[i] === '"') {
        return out.trim();
      } else {
        out += trimmed[i];
      }
    }
    return out.trim();
  }
  const commentIdx = trimmed.indexOf('#');
  const withoutComment = commentIdx >= 0 ? trimmed.slice(0, commentIdx) : trimmed;
  return withoutComment.trim();
}

function splitInlineYamlArray(inner: string): string[] {
  const items: string[] = [];
  let current = '';
  let quote: "'" | '"' | null = null;
  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i];
    if (quote) {
      current += ch;
      if (ch === '\\' && quote === '"' && i + 1 < inner.length) {
        current += inner[i + 1];
        i += 1;
      } else if (ch === quote) {
        if (quote === "'" && inner[i + 1] === "'") {
          current += inner[i + 1];
          i += 1;
        } else {
          quote = null;
        }
      }
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      current += ch;
    } else if (ch === ',') {
      const cleaned = stripYamlScalar(current);
      if (cleaned) items.push(cleaned);
      current = '';
    } else {
      current += ch;
    }
  }
  const last = stripYamlScalar(current);
  if (last) items.push(last);
  return items;
}

function parseClassNamesFile(content: string, fileName: string): ParsedClassNames | null {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.txt')) {
    const lines = content
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    return lines.length > 0 ? { kind: 'array', names: lines } : null;
  }

  const inlineMatch = content.match(/^\s*names\s*:\s*\[([\s\S]*?)\]/m);
  if (inlineMatch) {
    const items = splitInlineYamlArray(inlineMatch[1]);
    if (items.length > 0) {
      return { kind: 'array', names: items };
    }
  }

  const lines = content.split(/\r?\n/);
  let inNames = false;
  let namesIndent = 0;
  const listItems: string[] = [];
  const indexedItems: Record<number, string> = {};

  for (const line of lines) {
    const trimmed = line.trim();
    if (!inNames) {
      const headerMatch = line.match(/^(\s*)names\s*:\s*(?:#.*)?$/);
      if (headerMatch) {
        inNames = true;
        namesIndent = headerMatch[1].length;
      }
      continue;
    }

    if (!trimmed || trimmed.startsWith('#')) {
      continue;
    }

    const indent = line.length - line.trimStart().length;
    const listMatch = line.match(/^\s*-\s+(.+)$/);
    const mapMatch = line.match(/^\s*(\d+)\s*:\s*(.+)$/);

    if (indent <= namesIndent && !listMatch && !mapMatch) {
      break;
    }

    if (listMatch) {
      const val = stripYamlScalar(listMatch[1]);
      if (val) listItems.push(val);
    } else if (mapMatch) {
      const idx = Number(mapMatch[1]);
      const val = stripYamlScalar(mapMatch[2]);
      if (!Number.isNaN(idx) && val) {
        indexedItems[idx] = val;
      }
    }
  }

  if (Object.keys(indexedItems).length > 0) {
    return { kind: 'map', names: indexedItems };
  }
  if (listItems.length > 0) {
    return { kind: 'array', names: listItems };
  }
  return null;
}

export default function Dashboard() {
  const navigate = useNavigate();
  const { currentWorkspace } = useWorkspace();
  const {
    dataset,
    loading,
    error,
    scanWorkspace,
    stats,
    setDataset,
    healthReport: health,
    setHealthReport: setHealth,
    qualityReport,
    setQualityReport,
    qualityConfig,
    setQualityConfig,
    qualityTab,
    setQualityTab,
  } = useDataset();
  const { startOperation, finishOperation, pushLog } = useOperationStatus();
  const { t } = useI18n();

  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<{ success: boolean; message: string } | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [selectedHealthCategory, setSelectedHealthCategory] = useState<HealthCategory | null>(null);

  const [analyzingQuality, setAnalyzingQuality] = useState(false);
  const [confirmCleanTarget, setConfirmCleanTarget] = useState<CleanTarget | null>(null);
  const [cleaningQuality, setCleaningQuality] = useState(false);
  const [qualityNotice, setQualityNotice] = useState<{ success: boolean; message: string } | null>(null);
  const [compareTarget, setCompareTarget] = useState<{ clusterIdx: number; copyIdx: number } | null>(null);
  const [blurryReviewIdx, setBlurryReviewIdx] = useState<number | null>(null);

  const [hideEmpty, setHideEmpty] = useState(true);
  const [showEmptyExpanded, setShowEmptyExpanded] = useState(false);
  const [classSearch, setClassSearch] = useState('');
  const [sortKey, setSortKey] = useState<SortKey>('annotations');
  const [sortDir, setSortDir] = useState<SortDir>('desc');
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; row: ClassRow } | null>(null);

  const yamlInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (currentWorkspace && (!dataset || dataset.info.path !== currentWorkspace.path)) {
      setExportResult(null);
      setSelectedHealthCategory(null);
      setConfirmCleanTarget(null);
      setQualityNotice(null);
      setCompareTarget(null);
      setBlurryReviewIdx(null);
      setContextMenu(null);
      setShowEmptyExpanded(false);
      scanWorkspace(currentWorkspace.path, { emitProgress: true });
    }
  }, [currentWorkspace, dataset, scanWorkspace]);

  const handleExportLabelStudio = useCallback(async () => {
    if (!dataset) return;
    setExporting(true);
    setExportResult(null);
    startOperation(t('dash.exportLS'));
    const appSettings = readAppSettings();
    const config = {
      fromName: appSettings.lsFromName,
      toName: appSettings.lsToName,
      imageSource: 'local-files',
      outputFormat: 'Tasks',
      outputDir: appSettings.defaultExportDir || undefined,
    };
    try {
      let outputPath: string;
      try {
        outputPath = await invoke<string>('export_label_studio', {
          dataset: null,
          config,
        });
      } catch (firstErr) {
        if (String(firstErr).includes('No active dataset')) {
          outputPath = await invoke<string>('export_label_studio', {
            dataset,
            config,
          });
        } else {
          throw firstErr;
        }
      }
      const msg = t('dash.exportSaved', { path: outputPath });
      setExportResult({ success: true, message: msg });
      finishOperation(msg, 'success');
    } catch (err) {
      const msg = t('dash.exportFailed', { error: String(err) });
      setExportResult({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setExporting(false);
    }
  }, [dataset, finishOperation, startOperation, t]);

  const handleCheckHealth = useCallback(async () => {
    setCheckingHealth(true);
    setSelectedHealthCategory(null);
    startOperation(t('dash.health.running'));
    try {
      const report = await invoke<DatasetHealthReport>('check_dataset_health', { dataset: null });
      setHealth(report);
      finishOperation(`${t('dash.health.score')}: ${report.healthScore}/100`, 'success');
    } catch (err) {
      const msg = String(err);
      setExportResult({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setCheckingHealth(false);
    }
  }, [finishOperation, setHealth, startOperation, t]);

  const handleAnalyzeQuality = useCallback(async () => {
    const clampedHamming = Math.min(
      12,
      Math.max(2, Math.round(Number.isFinite(qualityConfig.hammingThreshold) ? qualityConfig.hammingThreshold : 6))
    );
    const clampedBlur = Math.min(
      250,
      Math.max(10, Number.isFinite(qualityConfig.blurThreshold) ? qualityConfig.blurThreshold : 60)
    );
    setQualityConfig({
      hammingThreshold: clampedHamming,
      blurThreshold: clampedBlur,
    });
    setAnalyzingQuality(true);
    setConfirmCleanTarget(null);
    setQualityNotice(null);
    startOperation(t('dash.quality.running'));
    try {
      const report = await invoke<QualityAnalysisReport>('analyze_dataset_quality', {
        config: {
          hammingThreshold: clampedHamming,
          blurThreshold: clampedBlur,
        },
      });
      setQualityReport(report);
      if (report.nearDuplicateCount === 0 && report.blurryItems.length > 0) {
        setQualityTab('blurry');
      } else {
        setQualityTab('duplicates');
      }
      finishOperation(
        `${t('dash.quality.tabDuplicates')}: ${report.nearDuplicateCount}, ${t('dash.quality.tabBlurry')}: ${report.blurryItems.length}`,
        'success'
      );
    } catch (err) {
      const msg = String(err);
      setQualityNotice({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setAnalyzingQuality(false);
    }
  }, [finishOperation, qualityConfig.blurThreshold, qualityConfig.hammingThreshold, setQualityConfig, setQualityReport, setQualityTab, startOperation, t]);

  const duplicateIds = useMemo(() => {
    if (!qualityReport) return [];
    const seen = new Set<number>();
    for (const cluster of qualityReport.nearDuplicateClusters) {
      for (const id of cluster.duplicateImageIds) {
        seen.add(id);
      }
    }
    return Array.from(seen);
  }, [qualityReport]);

  const blurryIds = useMemo(() => {
    if (!qualityReport) return [];
    const seen = new Set<number>();
    for (const item of qualityReport.blurryItems) {
      seen.add(item.imageId);
    }
    return Array.from(seen);
  }, [qualityReport]);

  const sortedBlurryItems = useMemo(() => {
    if (!qualityReport) return [];
    return [...qualityReport.blurryItems].sort((a, b) => a.sharpnessScore - b.sharpnessScore);
  }, [qualityReport]);

  const handleConfirmCleanQuality = useCallback(async () => {
    if (!confirmCleanTarget) return;
    const imageIds = confirmCleanTarget === 'duplicates' ? duplicateIds : blurryIds;
    if (imageIds.length === 0) {
      setConfirmCleanTarget(null);
      return;
    }
    setCleaningQuality(true);
    setQualityNotice(null);
    startOperation(t('dash.quality.running'));
    try {
      const updated = await invoke<UnifiedDataset>('delete_dataset_images', {
        imageIds,
        deleteFiles: true,
      });
      setDataset(updated);
      const msg = t('dash.quality.cleaned', { count: imageIds.length });
      setConfirmCleanTarget(null);
      setQualityNotice({ success: true, message: msg });
      finishOperation(msg, 'success');
    } catch (err) {
      const msg = String(err);
      setQualityNotice({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setCleaningQuality(false);
    }
  }, [blurryIds, confirmCleanTarget, duplicateIds, finishOperation, setDataset, startOperation, t]);

  const handleDeleteDuplicateCopy = useCallback(
    async (imageId: number) => {
      setQualityNotice(null);
      startOperation(t('dash.quality.running'));
      try {
        const updated = await invoke<UnifiedDataset>('delete_dataset_images', {
          imageIds: [imageId],
          deleteFiles: true,
        });
        setDataset(updated);
        const msg = t('dash.quality.cleaned', { count: 1 });
        setQualityNotice({ success: true, message: msg });
        finishOperation(msg, 'success');
      } catch (err) {
        const msg = String(err);
        setQualityNotice({ success: false, message: msg });
        finishOperation(msg, 'error');
        throw err;
      }
    },
    [finishOperation, setDataset, startOperation, t]
  );

  const handleOpenInExplorerFromModal = useCallback(
    (imageId: number) => {
      setCompareTarget(null);
      setBlurryReviewIdx(null);
      navigate(`/explorer?imageId=${imageId}`);
    },
    [navigate]
  );

  const headerActionsNode = useMemo(() => {
    if (!currentWorkspace || !dataset || loading || error) return null;
    return (
      <>
        <button
          type="button"
          onClick={handleCheckHealth}
          disabled={checkingHealth}
          className="btn-secondary h-[28px] px-2.5 text-[12px]"
        >
          <Activity size={13.5} strokeWidth={1.75} className={checkingHealth ? 'animate-pulse' : ''} />
          <span>{checkingHealth ? t('dash.health.running') : t('dash.health.run')}</span>
          {health && (
            <span className="ml-1 font-mono tabular-nums text-[11px] text-[var(--text-secondary)]">
              {health.healthScore}/100
            </span>
          )}
        </button>
        <button
          type="button"
          onClick={handleExportLabelStudio}
          disabled={exporting}
          className="btn-secondary h-[28px] px-2.5 text-[12px]"
        >
          <Download size={13.5} strokeWidth={1.75} />
          <span>{t('dash.exportLS')}</span>
        </button>
      </>
    );
  }, [
    checkingHealth,
    currentWorkspace,
    dataset,
    error,
    exporting,
    handleCheckHealth,
    handleExportLabelStudio,
    health,
    loading,
    t,
  ]);

  usePageHeaderActions(headerActionsNode);

  const classRows = useMemo<ClassRow[]>(() => {
    if (!dataset) return [];
    const imageCounts = new Map<number, number>();
    for (const img of dataset.images) {
      const seenCategories = new Set<number>();
      for (const ann of img.annotations) {
        if (!seenCategories.has(ann.category_id)) {
          seenCategories.add(ann.category_id);
          imageCounts.set(ann.category_id, (imageCounts.get(ann.category_id) ?? 0) + 1);
        }
      }
    }
    const totalAnnotations = stats?.totalAnnotations ?? 0;
    return dataset.categories.map((cat) => {
      const annotations = dataset.info.class_distribution[cat.name] ?? 0;
      const images = imageCounts.get(cat.id) ?? 0;
      const pct = totalAnnotations > 0 ? (annotations / totalAnnotations) * 100 : 0;
      return {
        id: cat.id,
        name: cat.name,
        color: cat.color,
        annotations,
        images,
        pct,
      };
    });
  }, [dataset, stats?.totalAnnotations]);

  const activeClassCount = useMemo(
    () => classRows.filter((row) => row.annotations > 0).length,
    [classRows]
  );

  const zeroClassCount = useMemo(
    () => classRows.filter((row) => row.annotations === 0).length,
    [classRows]
  );

  const topClass = useMemo(() => {
    let best: ClassRow | null = null;
    for (const row of classRows) {
      if (row.annotations > 0 && (!best || row.annotations > best.annotations)) {
        best = row;
      }
    }
    return best;
  }, [classRows]);

  const hasDefaultClassNames = useMemo(() => {
    if (!dataset || dataset.categories.length === 0) return false;
    return dataset.categories.every((c) => /^class_\d+$/.test(c.name));
  }, [dataset]);

  const unlabeledImagesCount = useMemo(() => {
    if (!dataset) return 0;
    return dataset.images.filter((img) => img.annotations.length === 0).length;
  }, [dataset]);

  const sortedFilteredRows = useMemo(() => {
    const query = classSearch.trim().toLowerCase();
    const filtered = query
      ? classRows.filter((row) => row.name.toLowerCase().includes(query))
      : classRows;
    const sorted = [...filtered].sort((a, b) => {
      let cmp = 0;
      if (sortKey === 'name') {
        cmp = a.name.localeCompare(b.name);
      } else {
        cmp = a[sortKey] - b[sortKey];
        if (cmp === 0) {
          cmp = a.name.localeCompare(b.name);
        }
      }
      return sortDir === 'asc' ? cmp : -cmp;
    });
    return sorted;
  }, [classRows, classSearch, sortDir, sortKey]);

  const hasSearchQuery = classSearch.trim().length > 0;
  const activeRows = useMemo(
    () => sortedFilteredRows.filter((row) => row.annotations > 0),
    [sortedFilteredRows]
  );
  const emptyRows = useMemo(
    () => sortedFilteredRows.filter((row) => row.annotations === 0),
    [sortedFilteredRows]
  );

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir(key === 'name' ? 'asc' : 'desc');
    }
  };

  const handleLoadClassNamesFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file || !dataset) return;
    try {
      const content = await file.text();
      const parsed = parseClassNamesFile(content, file.name);
      if (!parsed) {
        pushLog(`No class names found in ${file.name}`, 'warn');
        return;
      }
      const oldToNew = new Map<string, string>();
      const updatedCategories = dataset.categories.map((cat, idx) => {
        const match = cat.name.match(/^class_(\d+)$/);
        const numericIdx = match ? Number(match[1]) : idx;
        let resolved: string | undefined;
        if (parsed.kind === 'map') {
          resolved = parsed.names[cat.id] ?? parsed.names[numericIdx] ?? parsed.names[idx];
        } else {
          resolved = parsed.names[numericIdx] ?? parsed.names[idx];
        }
        const cleaned = resolved?.trim();
        if (cleaned) {
          oldToNew.set(cat.name, cleaned);
          return { ...cat, name: cleaned };
        }
        return cat;
      });
      const nextDistribution: Record<string, number> = {};
      for (const [key, count] of Object.entries(dataset.info.class_distribution)) {
        const mappedKey = oldToNew.get(key) ?? key;
        nextDistribution[mappedKey] = (nextDistribution[mappedKey] ?? 0) + count;
      }
      setDataset({
        ...dataset,
        categories: updatedCategories,
        info: {
          ...dataset.info,
          class_distribution: nextDistribution,
        },
      });
      pushLog(`${t('dash.diag.loadDataYaml')}: ${file.name}`, 'success');
    } catch (err) {
      pushLog(String(err), 'error');
    }
  };

  if (!currentWorkspace) {
    return (
      <div className="p-4 max-w-[1400px]">
        <div className="panel py-16 px-6 text-center">
          <FolderOpen size={28} strokeWidth={1.75} className="mx-auto text-[var(--text-muted)]" />
          <h2 className="mt-3 text-[15px] font-semibold text-[var(--text)]">{t('dash.noWorkspace')}</h2>
          <p className="mt-1 text-[12.5px] text-[var(--text-secondary)]">{t('dash.selectHint')}</p>
        </div>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <Loader2 size={24} strokeWidth={1.75} className="animate-spin text-[var(--accent)]" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 max-w-[1400px]">
        <div className="panel py-14 px-6 text-center">
          <AlertTriangle size={24} strokeWidth={1.75} className="mx-auto text-[var(--danger)]" />
          <h2 className="mt-3 text-[15px] font-semibold text-[var(--danger)]">{t('dash.error')}</h2>
          <p className="mt-1.5 text-[12.5px] font-mono text-[var(--text-secondary)] break-all">{error}</p>
        </div>
      </div>
    );
  }

  if (!dataset) {
    return (
      <div className="p-4 max-w-[1400px]">
        <div className="panel py-14 px-6 text-center">
          <p className="text-[12.5px] text-[var(--text-muted)]">{t('dash.notLoaded')}</p>
        </div>
      </div>
    );
  }

  const healthCategories: {
    key: HealthCategory;
    label: string;
    count: number;
    items: HealthIssueImage[];
  }[] = health
    ? [
        {
          key: 'missing',
          label: t('dash.health.missing'),
          count: health.missingFiles,
          items: health.missingItems ?? [],
        },
        {
          key: 'empty',
          label: t('dash.health.empty'),
          count: health.emptyImages,
          items: health.emptyItems ?? [],
        },
        {
          key: 'oob',
          label: t('dash.health.oob'),
          count: health.outOfBoundsBboxes,
          items: health.outOfBoundsItems ?? [],
        },
        {
          key: 'degenerate',
          label: t('dash.health.degenerate'),
          count: health.degenerateBboxes,
          items: health.degenerateItems ?? [],
        },
        {
          key: 'duplicates',
          label: t('dash.health.duplicates'),
          count: health.duplicateFiles,
          items: health.duplicateItems ?? [],
        },
      ]
    : [];

  const activeHealthCategory = selectedHealthCategory
    ? healthCategories.find((cat) => cat.key === selectedHealthCategory) ?? null
    : null;

  const showZeroClassesWarning = zeroClassCount > 0 && topClass !== null;
  const hasAutoWarnings = showZeroClassesWarning || hasDefaultClassNames || unlabeledImagesCount > 0;

  const renderSortIcon = (key: SortKey) => {
    if (sortKey !== key) {
      return <ArrowUpDown size={12} strokeWidth={1.75} className="text-[var(--text-muted)] opacity-60" />;
    }
    return sortDir === 'asc' ? (
      <ArrowUp size={12} strokeWidth={1.75} className="text-[var(--accent)]" />
    ) : (
      <ArrowDown size={12} strokeWidth={1.75} className="text-[var(--accent)]" />
    );
  };

  const visibleRows =
    hasSearchQuery || !hideEmpty ? sortedFilteredRows : activeRows;

  const showCollapsibleEmpty = !hasSearchQuery && hideEmpty && emptyRows.length > 0;

  const contextMenuItems: ContextMenuItem[] = contextMenu
    ? [
        {
          label: t('dash.ctx.showInExplorer'),
          icon: <ExternalLink size={13} strokeWidth={1.75} />,
          onClick: () => {
            navigate(`/explorer?class=${encodeURIComponent(contextMenu.row.name)}`);
          },
        },
        {
          label: t('dash.ctx.copyClassName'),
          icon: <Copy size={13} strokeWidth={1.75} />,
          onClick: () => {
            navigator.clipboard?.writeText(contextMenu.row.name).catch(() => {});
          },
        },
      ]
    : [];

  const renderClassRow = (row: ClassRow, isEmptyRow: boolean) => (
    <tr
      key={row.id}
      onDoubleClick={() => navigate(`/explorer?class=${encodeURIComponent(row.name)}`)}
      onContextMenu={(e) => {
        e.preventDefault();
        setContextMenu({ x: e.clientX, y: e.clientY, row });
      }}
      className={`border-t border-[var(--border)] hover:bg-[var(--surface-hover)] transition-colors cursor-default ${
        isEmptyRow ? 'opacity-45' : ''
      }`}
    >
      <td className="px-3.5 py-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className="w-1.5 h-1.5 rounded-full shrink-0"
            style={{ backgroundColor: row.color }}
          />
          <span className="font-mono text-[12.5px] text-[var(--text)] truncate">
            {row.name}
          </span>
        </div>
      </td>
      <td className="px-3.5 py-2 text-right font-mono tabular-nums text-[12.5px] text-[var(--text)]">
        {row.annotations.toLocaleString()}
      </td>
      <td className="px-3.5 py-2 text-right font-mono tabular-nums text-[12.5px] text-[var(--text-secondary)]">
        {row.images.toLocaleString()}
      </td>
      <td className="px-3.5 py-2 w-56">
        <div className="flex items-center gap-2.5">
          <div className="flex-1 h-[4px] bg-[var(--bg-subtle)] rounded-[2px] overflow-hidden">
            <div
              className="h-full bg-[var(--accent)]"
              style={{ width: `${Math.min(100, row.pct)}%` }}
            />
          </div>
          <span className="w-12 text-right font-mono tabular-nums text-[12px] text-[var(--text-secondary)]">
            {row.pct.toFixed(1)}%
          </span>
        </div>
      </td>
    </tr>
  );

  return (
    <div className="p-4 space-y-4 max-w-[1400px]">
      {exportResult && (
        <div
          className={`${
            exportResult.success ? 'result-ok' : 'result-fail'
          } flex items-center justify-between gap-3 font-mono text-[12px]`}
        >
          <span className="break-all selectable">{exportResult.message}</span>
          <button
            type="button"
            onClick={() => setExportResult(null)}
            aria-label={t('exp.close')}
            className="shrink-0 p-0.5 rounded-[4px] text-current hover:bg-[var(--surface-hover)] transition-colors"
          >
            <X size={13.5} strokeWidth={1.75} />
          </button>
        </div>
      )}

      <div className="panel grid grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border)]">
        <div className="px-4 py-3">
          <div className="text-[20px] font-semibold font-mono tabular-nums text-[var(--text)] leading-tight">
            {(stats?.totalImages ?? 0).toLocaleString()}
          </div>
          <div className="mt-0.5 text-[11.5px] text-[var(--text-muted)]">
            {t('dash.metric.images')}
          </div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[20px] font-semibold font-mono tabular-nums text-[var(--text)] leading-tight">
            {(stats?.totalAnnotations ?? 0).toLocaleString()}
          </div>
          <div className="mt-0.5 text-[11.5px] text-[var(--text-muted)]">
            {t('dash.metric.annotations')}
          </div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[20px] font-semibold font-mono tabular-nums text-[var(--text)] leading-tight">
            {(stats?.totalClasses ?? 0).toLocaleString()}
          </div>
          <div className="mt-0.5 text-[11.5px] text-[var(--text-muted)]">
            {t('dash.metric.classesActive', { active: activeClassCount.toLocaleString() })}
          </div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[20px] font-semibold font-mono tabular-nums text-[var(--text)] leading-tight">
            {(stats?.avgAnnotationsPerImage ?? 0).toFixed(2)}
          </div>
          <div className="mt-0.5 text-[11.5px] text-[var(--text-muted)]">
            {t('dash.metric.perImage')}
          </div>
        </div>
      </div>

      <section className="panel">
        <div className="panel-head">
          <div className="flex items-center gap-2.5">
            <h2 className="text-[13px] font-semibold text-[var(--text)]">{t('dash.diag.title')}</h2>
            {health && (
              <span className="chip font-mono tabular-nums">
                {t('dash.health.score')}: {health.healthScore}/100
              </span>
            )}
          </div>
          <span className="text-[11.5px] font-mono text-[var(--text-muted)]">
            {dataset.images[0]?.source_format?.type || t('dash.unknown')}
          </span>
        </div>
        <div className="p-3.5 space-y-2.5">
          <input
            ref={yamlInputRef}
            type="file"
            accept=".yaml,.yml,.txt"
            onChange={handleLoadClassNamesFile}
            className="hidden"
          />

          {hasAutoWarnings && (
            <div className="space-y-2">
              {showZeroClassesWarning && topClass && (
                <div className="px-3 py-2 rounded-[4px] bg-[var(--warning-bg)] border border-[var(--warning-border)] flex items-center justify-between gap-3 text-[12.5px] text-[var(--text)]">
                  <div className="flex items-center gap-2 min-w-0">
                    <AlertTriangle size={14} strokeWidth={1.75} className="text-[var(--warning)] shrink-0" />
                    <span className="truncate">
                      {t('dash.diag.zeroClasses', {
                        zero: zeroClassCount,
                        topClass: topClass.name,
                        topPct: topClass.pct.toFixed(1),
                      })}
                    </span>
                  </div>
                </div>
              )}

              {hasDefaultClassNames && (
                <div className="px-3 py-2 rounded-[4px] bg-[var(--warning-bg)] border border-[var(--warning-border)] flex items-center justify-between gap-3 text-[12.5px] text-[var(--text)]">
                  <div className="flex items-center gap-2 min-w-0">
                    <AlertTriangle size={14} strokeWidth={1.75} className="text-[var(--warning)] shrink-0" />
                    <span className="truncate">
                      {t('dash.diag.defaultClassNames', {
                        range: `class_0..${dataset.categories.length - 1}`,
                      })}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => yamlInputRef.current?.click()}
                    className="shrink-0 text-[12px] font-medium text-[var(--accent-text-soft)] hover:underline"
                  >
                    {t('dash.diag.loadDataYaml')}
                  </button>
                </div>
              )}

              {unlabeledImagesCount > 0 && (
                <div className="px-3 py-2 rounded-[4px] bg-[var(--warning-bg)] border border-[var(--warning-border)] flex items-center justify-between gap-3 text-[12.5px] text-[var(--text)]">
                  <div className="flex items-center gap-2 min-w-0">
                    <AlertTriangle size={14} strokeWidth={1.75} className="text-[var(--warning)] shrink-0" />
                    <span className="truncate">
                      {t('dash.diag.unlabeledImages', {
                        count: unlabeledImagesCount.toLocaleString(),
                      })}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => navigate('/explorer?class=__unlabeled__')}
                    className="shrink-0 text-[12px] font-medium text-[var(--accent-text-soft)] hover:underline"
                  >
                    {t('dash.ctx.showInExplorer')}
                  </button>
                </div>
              )}
            </div>
          )}

          {health ? (
            <div className="space-y-2.5">
              <div className="flex items-center flex-wrap gap-2">
                {healthCategories.map((cat) => {
                  const active = selectedHealthCategory === cat.key;
                  return (
                    <button
                      key={cat.key}
                      type="button"
                      onClick={() => setSelectedHealthCategory(active ? null : cat.key)}
                      className={`px-2.5 py-1 rounded-[4px] border text-[12px] flex items-center gap-2 transition-colors ${
                        active
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text)]'
                          : cat.count > 0
                            ? 'border-[var(--warning-border)] bg-[var(--warning-bg)] text-[var(--text)] hover:border-[var(--accent)]'
                            : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]'
                      }`}
                    >
                      <span>{cat.label}</span>
                      <span className="font-mono tabular-nums font-semibold">
                        {cat.count.toLocaleString()}
                      </span>
                    </button>
                  );
                })}
                <div className="px-2.5 py-1 rounded-[4px] border border-[var(--border)] bg-[var(--bg-subtle)] text-[12px] text-[var(--text-secondary)] flex items-center gap-2">
                  <span>{t('dash.health.imbalance')}</span>
                  <span className="font-mono tabular-nums font-semibold text-[var(--text)]">
                    {`${health.imbalanceRatio.toFixed(1)}x`}
                  </span>
                </div>
              </div>

              {activeHealthCategory ? (
                <div className="panel p-2.5 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[12px] font-semibold text-[var(--text)]">
                      {activeHealthCategory.label}
                    </span>
                    <span className="chip font-mono tabular-nums">
                      {activeHealthCategory.count.toLocaleString()}
                    </span>
                  </div>
                  {activeHealthCategory.items.length === 0 ? (
                    <p className="text-[12px] text-[var(--text-muted)]">
                      {t('dash.health.noCategoryIssues')}
                    </p>
                  ) : (
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-1.5 max-h-56 overflow-auto">
                      {activeHealthCategory.items.map((item) => (
                        <button
                          key={`${activeHealthCategory.key}-${item.imageId}-${item.fileName}`}
                          type="button"
                          onClick={() => navigate(`/explorer?imageId=${item.imageId}`)}
                          className="px-2.5 py-1.5 rounded-[4px] border border-[var(--border)] bg-[var(--bg-subtle)] hover:border-[var(--accent)] flex items-center justify-between gap-2 text-left font-mono text-[12px] transition-colors min-w-0"
                          title={item.fileName}
                        >
                          <span className="text-[var(--text)] truncate">{item.fileName}</span>
                          {item.count > 1 && (
                            <span className="chip shrink-0 tabular-nums">{item.count}</span>
                          )}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                health.sampleIssues.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[11.5px] text-[var(--text-muted)]">
                      {t('dash.health.clickCategoryHint')}
                    </p>
                    <ul className="space-y-1 text-[11.5px] font-mono text-[var(--text-secondary)] bg-[var(--bg-subtle)] border border-[var(--border)] rounded-[4px] px-3 py-2">
                      {health.sampleIssues.map((issue, idx) => (
                        <li key={idx} className="truncate" title={issue}>
                          {issue}
                        </li>
                      ))}
                    </ul>
                  </div>
                )
              )}
            </div>
          ) : (
            !hasAutoWarnings && (
              <p className="text-[12px] text-[var(--text-muted)]">{t('dash.health.hint')}</p>
            )
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-head flex-wrap">
          <div className="flex items-center gap-2">
            <ScanSearch size={14.5} strokeWidth={1.75} className="text-[var(--text-secondary)]" />
            <h2 className="text-[13px] font-semibold text-[var(--text)]">{t('dash.quality.title')}</h2>
          </div>
          <div className="flex items-center gap-2.5 flex-wrap">
            <label className="flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)]">
              <span>{t('dash.quality.hammingLabel')}</span>
              <input
                type="number"
                min={2}
                max={12}
                value={qualityConfig.hammingThreshold}
                onChange={(e) =>
                  setQualityConfig((prev) => ({
                    ...prev,
                    hammingThreshold: Number(e.target.value),
                  }))
                }
                disabled={analyzingQuality || cleaningQuality}
                className="input h-[26px] w-14 px-2 text-right font-mono tabular-nums text-[12px]"
              />
            </label>
            <label className="flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)]">
              <span>{t('dash.quality.blurLabel')}</span>
              <input
                type="number"
                min={10}
                max={250}
                value={qualityConfig.blurThreshold}
                onChange={(e) =>
                  setQualityConfig((prev) => ({
                    ...prev,
                    blurThreshold: Number(e.target.value),
                  }))
                }
                disabled={analyzingQuality || cleaningQuality}
                className="input h-[26px] w-16 px-2 text-right font-mono tabular-nums text-[12px]"
              />
            </label>
            <button
              type="button"
              onClick={handleAnalyzeQuality}
              disabled={analyzingQuality || cleaningQuality}
              className="btn-secondary h-[28px] px-2.5 text-[12px]"
            >
              {analyzingQuality ? (
                <Loader2 size={13.5} strokeWidth={1.75} className="animate-spin" />
              ) : (
                <ScanSearch size={13.5} strokeWidth={1.75} />
              )}
              <span>{analyzingQuality ? t('dash.quality.running') : t('dash.quality.run')}</span>
            </button>
          </div>
        </div>

        <div className="p-3.5 space-y-3">
          {qualityNotice && (
            <div
              className={`${
                qualityNotice.success ? 'result-ok' : 'result-fail'
              } flex items-center justify-between gap-3 text-[12px]`}
            >
              <div className="flex items-center gap-2 min-w-0">
                {qualityNotice.success ? (
                  <CheckCircle2 size={14} strokeWidth={1.75} className="shrink-0" />
                ) : (
                  <AlertTriangle size={14} strokeWidth={1.75} className="shrink-0" />
                )}
                <span className="truncate">{qualityNotice.message}</span>
              </div>
              <button
                type="button"
                onClick={() => setQualityNotice(null)}
                aria-label={t('exp.close')}
                className="shrink-0 p-0.5 rounded-[4px] text-current hover:bg-[var(--surface-hover)] transition-colors"
              >
                <X size={13.5} strokeWidth={1.75} />
              </button>
            </div>
          )}

          {!qualityReport ? (
            <p className="text-[12px] text-[var(--text-muted)]">{t('dash.quality.hint')}</p>
          ) : (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-3 flex-wrap border-b border-[var(--border)] pb-2">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setQualityTab('duplicates');
                      setConfirmCleanTarget(null);
                    }}
                    className={`px-2.5 py-1 rounded-[4px] border text-[12px] font-medium flex items-center gap-2 transition-colors ${
                      qualityTab === 'duplicates'
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text)]'
                        : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text)]'
                    }`}
                  >
                    <span>{t('dash.quality.tabDuplicates')}</span>
                    <span className="chip font-mono tabular-nums">
                      {qualityReport.nearDuplicateCount}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setQualityTab('blurry');
                      setConfirmCleanTarget(null);
                    }}
                    className={`px-2.5 py-1 rounded-[4px] border text-[12px] font-medium flex items-center gap-2 transition-colors ${
                      qualityTab === 'blurry'
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text)]'
                        : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text)]'
                    }`}
                  >
                    <span>{t('dash.quality.tabBlurry')}</span>
                    <span className="chip font-mono tabular-nums">
                      {qualityReport.blurryItems.length}
                    </span>
                  </button>
                </div>

                {qualityTab === 'duplicates' ? (
                  <div className="flex items-center gap-2.5 flex-wrap">
                    <span className="text-[12px] text-[var(--text-secondary)] font-mono tabular-nums">
                      {t('dash.quality.clustersFound', {
                        clusters: qualityReport.nearDuplicateClusters.length,
                        duplicates: qualityReport.nearDuplicateCount,
                      })}
                    </span>
                    {duplicateIds.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setConfirmCleanTarget('duplicates')}
                        disabled={cleaningQuality}
                        className="btn-danger h-[26px] px-2.5 text-[11.5px]"
                      >
                        <Trash2 size={12.5} strokeWidth={1.75} />
                        <span>
                          {t('dash.quality.cleanDuplicates', { count: duplicateIds.length })}
                        </span>
                      </button>
                    )}
                  </div>
                ) : (
                  <div className="flex items-center gap-2.5 flex-wrap">
                    <span className="text-[12px] text-[var(--text-secondary)] font-mono tabular-nums">
                      {t('dash.quality.blurryFound', {
                        count: qualityReport.blurryItems.length,
                      })}
                    </span>
                    {sortedBlurryItems.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setBlurryReviewIdx(0)}
                        className="btn-secondary h-[24px] px-2 text-[11px]"
                      >
                        {t('dash.quality.reviewBtn')}
                      </button>
                    )}
                    {blurryIds.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setConfirmCleanTarget('blurry')}
                        disabled={cleaningQuality}
                        className="btn-danger h-[26px] px-2.5 text-[11.5px]"
                      >
                        <Trash2 size={12.5} strokeWidth={1.75} />
                        <span>
                          {t('dash.quality.cleanBlurry', { count: blurryIds.length })}
                        </span>
                      </button>
                    )}
                  </div>
                )}
              </div>

              {confirmCleanTarget && (
                <div className="px-3 py-2 rounded-[4px] bg-[var(--danger-soft)] border border-danger/30 flex items-center justify-between gap-3 flex-wrap">
                  <div className="flex items-center gap-2 min-w-0 text-[12px] text-[var(--text)]">
                    <AlertTriangle size={14} strokeWidth={1.75} className="text-[var(--danger)] shrink-0" />
                    <span>
                      {t('dash.quality.cleanConfirm', {
                        count:
                          confirmCleanTarget === 'duplicates'
                            ? duplicateIds.length
                            : blurryIds.length,
                      })}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => setConfirmCleanTarget(null)}
                      disabled={cleaningQuality}
                      className="btn-secondary h-[26px] px-2.5 text-[11.5px]"
                    >
                      {t('exp.cancel')}
                    </button>
                    <button
                      type="button"
                      onClick={handleConfirmCleanQuality}
                      disabled={cleaningQuality}
                      className="btn-danger h-[26px] px-2.5 text-[11.5px]"
                    >
                      {cleaningQuality && (
                        <Loader2 size={12.5} strokeWidth={1.75} className="animate-spin" />
                      )}
                      <span>{t('exp.confirmDelete')}</span>
                    </button>
                  </div>
                </div>
              )}

              {qualityTab === 'duplicates' ? (
                qualityReport.nearDuplicateClusters.length === 0 ? (
                  <p className="text-[12px] text-[var(--text-muted)]">
                    {t('dash.quality.noDuplicates')}
                  </p>
                ) : (
                  <div className="space-y-2 max-h-72 overflow-auto pr-0.5">
                    {qualityReport.nearDuplicateClusters.map((cluster, clusterIdx) => (
                      <div
                        key={cluster.clusterId}
                        className="p-2.5 rounded-[4px] border border-[var(--border)] bg-[var(--bg-subtle)] space-y-2"
                      >
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <button
                            type="button"
                            onClick={() => setCompareTarget({ clusterIdx, copyIdx: 0 })}
                            className="inline-flex items-center gap-2 min-w-0 text-left hover:underline"
                            title={cluster.keepFileName}
                          >
                            <span className="px-1.5 py-0.5 rounded-[3px] text-[10.5px] font-medium bg-[var(--success-soft)] text-[var(--success-text-soft)] border border-[var(--success)]/30 shrink-0">
                              {t('dash.quality.keepLabel')}
                            </span>
                            <span className="font-mono text-[12px] text-[var(--text)] truncate">
                              {cluster.keepFileName}
                            </span>
                          </button>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span className="chip font-mono tabular-nums">
                              {`${cluster.avgSimilarityPct.toFixed(0)}%`}
                            </span>
                            <button
                              type="button"
                              onClick={() => setCompareTarget({ clusterIdx, copyIdx: 0 })}
                              className="btn-secondary h-[24px] px-2 text-[11px]"
                            >
                              {t('dash.quality.compareBtn')}
                            </button>
                          </div>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-1.5">
                          {cluster.duplicateImageIds.map((dupId, dIdx) => {
                            const dupName = cluster.duplicateFileNames[dIdx] ?? `#${dupId}`;
                            return (
                              <button
                                key={`${cluster.clusterId}-${dupId}`}
                                type="button"
                                onClick={() => setCompareTarget({ clusterIdx, copyIdx: dIdx })}
                                className="px-2 py-1 rounded-[4px] border border-[var(--border)] bg-[var(--surface)] hover:border-[var(--accent)] flex items-center gap-2 text-left transition-colors min-w-0"
                                title={dupName}
                              >
                                <span className="px-1.5 py-0.5 rounded-[3px] text-[10px] font-medium bg-[var(--danger-soft)] text-[var(--danger-text-soft)] shrink-0">
                                  {t('dash.quality.dropLabel')}
                                </span>
                                <span className="font-mono text-[11.5px] text-[var(--text-secondary)] truncate">
                                  {dupName}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                )
              ) : sortedBlurryItems.length === 0 ? (
                <p className="text-[12px] text-[var(--text-muted)]">{t('dash.quality.noBlurry')}</p>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-1.5 max-h-72 overflow-auto pr-0.5">
                  {sortedBlurryItems.map((item, idx) => (
                    <button
                      key={item.imageId}
                      type="button"
                      onClick={() => setBlurryReviewIdx(idx)}
                      className="px-2.5 py-1.5 rounded-[4px] border border-[var(--border)] bg-[var(--bg-subtle)] hover:border-[var(--accent)] flex items-center justify-between gap-2 text-left font-mono text-[12px] transition-colors min-w-0"
                      title={item.fileName}
                    >
                      <span className="text-[var(--text)] truncate">{item.fileName}</span>
                      <span className="chip shrink-0 tabular-nums">
                        {`${t('dash.quality.sharpnessScore')}: ${item.sharpnessScore.toFixed(1)}`}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {stats && stats.totalAnnotations > 0 && <BBoxAnalyticsPanel dataset={dataset} />}

      <section className="panel overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[var(--border)] flex items-center justify-between gap-3 flex-wrap">
          <h2 className="text-[13px] font-semibold text-[var(--text)]">
            {t('dash.classDistribution')}
          </h2>
          <div className="flex items-center gap-3">
            <label className="text-[12px] text-[var(--text-secondary)] flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={hideEmpty}
                onChange={(e) => setHideEmpty(e.target.checked)}
                className="accent-[var(--accent)] rounded-[2px] cursor-pointer"
              />
              <span>{t('dash.table.hideEmpty')}</span>
            </label>
            <div className="relative">
              <Search
                size={13}
                strokeWidth={1.75}
                className="absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] pointer-events-none"
              />
              <input
                type="text"
                value={classSearch}
                onChange={(e) => setClassSearch(e.target.value)}
                placeholder={t('dash.table.search')}
                className="input h-[28px] pl-7 w-48 text-[12px] font-mono"
              />
            </div>
          </div>
        </div>

        {dataset.categories.length === 0 ? (
          <p className="text-center text-[var(--text-muted)] py-8 text-[12.5px]">
            {t('dash.noClasses')}
          </p>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse">
                <thead>
                  <tr className="bg-[var(--bg-subtle)] text-[11.5px] font-medium text-[var(--text-muted)]">
                    <th className="px-3.5 py-2 text-left">
                      <button
                        type="button"
                        onClick={() => handleSort('name')}
                        className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors"
                      >
                        <span>{t('dash.table.colClass')}</span>
                        {renderSortIcon('name')}
                      </button>
                    </th>
                    <th className="px-3.5 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => handleSort('annotations')}
                        className="inline-flex items-center justify-end gap-1 hover:text-[var(--text)] transition-colors"
                      >
                        <span>{t('dash.table.colAnnotations')}</span>
                        {renderSortIcon('annotations')}
                      </button>
                    </th>
                    <th className="px-3.5 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => handleSort('images')}
                        className="inline-flex items-center justify-end gap-1 hover:text-[var(--text)] transition-colors"
                      >
                        <span>{t('dash.table.colImages')}</span>
                        {renderSortIcon('images')}
                      </button>
                    </th>
                    <th className="px-3.5 py-2 text-left w-56">
                      <button
                        type="button"
                        onClick={() => handleSort('pct')}
                        className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors"
                      >
                        <span>{t('dash.table.colDist')}</span>
                        {renderSortIcon('pct')}
                      </button>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {visibleRows.map((row) => renderClassRow(row, row.annotations === 0))}
                  {showCollapsibleEmpty &&
                    showEmptyExpanded &&
                    emptyRows.map((row) => renderClassRow(row, true))}
                </tbody>
              </table>
            </div>

            {visibleRows.length === 0 && !showCollapsibleEmpty && (
              <p className="text-center text-[var(--text-muted)] py-6 text-[12px]">
                {t('dash.noClasses')}
              </p>
            )}

            {showCollapsibleEmpty && (
              <button
                type="button"
                onClick={() => setShowEmptyExpanded((prev) => !prev)}
                className="w-full px-3.5 py-2 text-left text-[12px] text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] flex items-center gap-1.5 border-t border-[var(--border)] transition-colors"
              >
                {showEmptyExpanded ? (
                  <ChevronDown size={13} strokeWidth={1.75} />
                ) : (
                  <ChevronRight size={13} strokeWidth={1.75} />
                )}
                <span>
                  {showEmptyExpanded
                    ? t('dash.table.collapseEmpty', { count: emptyRows.length })
                    : t('dash.table.showEmpty', { count: emptyRows.length })}
                </span>
              </button>
            )}
          </>
        )}
      </section>

      {contextMenu && (
        <ContextMenu
          x={contextMenu.x}
          y={contextMenu.y}
          items={contextMenuItems}
          onClose={() => setContextMenu(null)}
        />
      )}

      {compareTarget &&
        qualityReport &&
        qualityReport.nearDuplicateClusters.length > 0 &&
        dataset && (
          <DuplicateCompareModal
            clusters={qualityReport.nearDuplicateClusters}
            initialClusterIdx={compareTarget.clusterIdx}
            initialCopyIdx={compareTarget.copyIdx}
            dataset={dataset}
            onClose={() => setCompareTarget(null)}
            onDeleteCopy={handleDeleteDuplicateCopy}
            onOpenInExplorer={handleOpenInExplorerFromModal}
          />
        )}

      {blurryReviewIdx !== null &&
        qualityReport &&
        qualityReport.blurryItems.length > 0 &&
        dataset && (
          <BlurryReviewModal
            items={sortedBlurryItems}
            initialIdx={blurryReviewIdx}
            dataset={dataset}
            onClose={() => setBlurryReviewIdx(null)}
            onDeleteImage={handleDeleteDuplicateCopy}
            onOpenInExplorer={handleOpenInExplorerFromModal}
          />
        )}
    </div>
  );
}

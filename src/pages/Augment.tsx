import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { invoke, convertFileSrc } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import {
  ChevronDown,
  ChevronUp,
  Contrast,
  Droplet,
  FlipHorizontal2,
  GripVertical,
  Play,
  RefreshCw,
  RotateCw,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import { useDataset } from '../hooks/useDataset';
import { useOperationStatus } from '../hooks/useOperationStatus';
import { useI18n } from '../i18n';
import { OperationResult } from '../types/dataset';
import { readAppSettings } from '../utils/appSettings';

const AUGMENT_OPS = [
  { opType: 'Flip', params: { horizontal: true, vertical: false }, icon: FlipHorizontal2 },
  { opType: 'Rotate', params: { degrees: 15 }, icon: RotateCw },
  { opType: 'Brightness', params: { factor: 1.3 }, icon: Sun },
  { opType: 'Contrast', params: { factor: 1.3 }, icon: Contrast },
  { opType: 'Noise', params: { std: 15 }, icon: Sparkles },
  { opType: 'Blur', params: { sigma: 1.5 }, icon: Droplet },
] as const;

const PARAM_SPECS: Record<string, { min: number; max: number; step: number; format: (v: number) => string }> = {
  degrees: { min: 0, max: 180, step: 1, format: (v) => `±${v}°` },
  factor: { min: 0.2, max: 2.5, step: 0.05, format: (v) => `${Number(v).toFixed(2)}×` },
  std: { min: 1, max: 80, step: 1, format: (v) => `${v}` },
  sigma: { min: 0.1, max: 10, step: 0.1, format: (v) => `${Number(v).toFixed(1)}` },
};

function normalizePath(p: string): string {
  return p.replace(/[\\/]+$/, '').toLowerCase();
}

function resolveLocalSrc(sourcePath: string): string {
  const cleaned = sourcePath.replace(/^file:\/\//, '');
  try {
    return convertFileSrc(cleaned);
  } catch {
    return cleaned;
  }
}

interface PipelineItem {
  id: string;
  opType: string;
  params: Record<string, any>;
  probability: number;
  enabled: boolean;
}

export default function Augment() {
  const { dataset } = useDataset();
  const { startOperation, finishOperation } = useOperationStatus();
  const { t } = useI18n();
  const [pipeline, setPipeline] = useState<PipelineItem[]>([]);
  const [outputDir, setOutputDir] = useState(() => readAppSettings().defaultExportDir);
  const [seed, setSeed] = useState(() => readAppSettings().augmentSeed);
  const [previewImages, setPreviewImages] = useState<string[]>([]);
  const [previewing, setPreviewing] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<OperationResult | null>(null);
  const [previewIdx, setPreviewIdx] = useState(0);
  const [viewMode, setViewMode] = useState<'single' | 'side'>('side');
  const previewSeq = useRef(0);
  const opSeq = useRef(0);

  const activeOps = useMemo(
    () =>
      pipeline
        .filter((op) => op.enabled)
        .map(({ opType, params, probability }) => ({ opType, params, probability })),
    [pipeline],
  );

  const addOp = (opType: string, params: Record<string, any>) => {
    const id = `op-${Date.now()}-${++opSeq.current}`;
    setPipeline((prev) => [
      ...prev,
      { id, opType, params: { ...params }, probability: 0.5, enabled: true },
    ]);
  };

  const removeOp = (id: string) => {
    setPipeline((prev) => prev.filter((op) => op.id !== id));
  };

  const updateOp = (id: string, updates: Partial<PipelineItem>) => {
    setPipeline((prev) => prev.map((op) => (op.id === id ? { ...op, ...updates } : op)));
  };

  const moveOp = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= pipeline.length) return;
    setPipeline((prev) => {
      const next = [...prev];
      const item = next[index];
      next[index] = next[target];
      next[target] = item;
      return next;
    });
  };

  const refreshPreview = useCallback(async () => {
    if (!dataset || dataset.images.length === 0 || activeOps.length === 0) {
      previewSeq.current += 1;
      setPreviewImages([]);
      setPreviewError(null);
      setPreviewing(false);
      return;
    }
    const seq = ++previewSeq.current;
    setPreviewing(true);
    setPreviewError(null);
    try {
      const idx = Math.min(previewIdx, dataset.images.length - 1);
      const sample = dataset.images[idx]?.source_path;
      const images = await invoke<string[]>('preview_augmentation', {
        imagePath: sample,
        pipeline: { operations: activeOps, seed },
      });
      if (seq === previewSeq.current) setPreviewImages(images);
    } catch (err) {
      if (seq === previewSeq.current) setPreviewError(String(err));
    } finally {
      if (seq === previewSeq.current) setPreviewing(false);
    }
  }, [dataset, activeOps, seed, previewIdx]);

  useEffect(() => {
    const timer = setTimeout(() => {
      refreshPreview();
    }, 350);
    return () => clearTimeout(timer);
  }, [refreshPreview]);

  const browseOutput = async () => {
    const dir = await open({ directory: true, title: t('aug.selectOutputTitle') });
    if (dir && typeof dir === 'string') setOutputDir(dir);
  };

  const handleRun = async () => {
    if (!dataset || activeOps.length === 0 || !outputDir) return;
    const validSeed = Number.isFinite(seed) && seed >= 0 ? seed : 42;
    setRunning(true);
    setResult(null);
    startOperation(t('aug.running'));
    try {
      const res = await invoke<OperationResult>('run_augmentation', {
        dataset: null,
        pipeline: { operations: activeOps, seed: validSeed },
        outputDir,
      });
      setResult(res);
      finishOperation(res.message, res.success ? 'success' : 'error');
    } catch (err) {
      const msg = String(err);
      setResult({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setRunning(false);
    }
  };

  if (!dataset) {
    return (
      <div className="p-4 max-w-[1400px]">
        <div className="panel py-14 px-6 text-center text-[12.5px] text-[var(--text-muted)]">
          {t('aug.noDataset')}
        </div>
      </div>
    );
  }

  const sameAsSource =
    !!outputDir && !!dataset.info?.path && normalizePath(outputDir) === normalizePath(dataset.info.path);
  const safePreviewIdx = dataset.images.length > 0 ? Math.min(previewIdx, dataset.images.length - 1) : 0;
  const sampleImage = dataset.images[safePreviewIdx];
  const sampleSrc = sampleImage ? resolveLocalSrc(sampleImage.source_path) : null;

  return (
    <div className="h-full grid lg:grid-cols-[420px_1fr] overflow-hidden">
      <div className="h-full flex flex-col border-r border-[var(--border)] bg-[var(--surface)] overflow-hidden">
        <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-4">
          <div>
            <div className="text-[12px] font-medium text-[var(--text-secondary)] mb-2">
              {t('aug.availableOps')}
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
              {AUGMENT_OPS.map((op) => {
                const Icon = op.icon;
                return (
                  <button
                    key={op.opType}
                    type="button"
                    onClick={() => addOp(op.opType, op.params)}
                    className="h-[30px] px-2.5 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] hover:bg-[var(--surface-hover)] hover:border-[var(--border-strong)] flex items-center gap-1.5 text-[12px] text-[var(--text)] transition-colors"
                  >
                    <Icon size={14} strokeWidth={1.75} className="shrink-0 text-[var(--text-secondary)]" />
                    <span className="truncate">{t(`aug.op.${op.opType.toLowerCase()}`)}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <div className="text-[12px] font-medium text-[var(--text-secondary)] mb-2">
              {t('aug.pipeline', { count: pipeline.length })}
            </div>
            {pipeline.length === 0 ? (
              <div className="py-6 px-3 rounded-[4px] border border-dashed border-[var(--border-strong)] bg-[var(--bg-subtle)] text-center text-[12px] text-[var(--text-muted)]">
                {t('aug.emptyPipeline')}
              </div>
            ) : (
              <div className="space-y-2">
                {pipeline.map((op, i) => (
                  <div
                    key={op.id}
                    className={`rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] p-2.5 space-y-2 transition-opacity ${
                      op.enabled ? '' : 'opacity-50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <GripVertical size={13} strokeWidth={1.75} className="text-[var(--text-muted)] shrink-0" />
                        <span className="text-[12.5px] font-medium text-[var(--text)] truncate">
                          {t(`aug.op.${op.opType.toLowerCase()}`)}
                        </span>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => moveOp(i, -1)}
                          disabled={i === 0}
                          className="icon-btn h-[22px] w-[22px] disabled:opacity-35 disabled:pointer-events-none"
                          aria-label="Move up"
                        >
                          <ChevronUp size={13} strokeWidth={1.75} />
                        </button>
                        <button
                          type="button"
                          onClick={() => moveOp(i, 1)}
                          disabled={i === pipeline.length - 1}
                          className="icon-btn h-[22px] w-[22px] disabled:opacity-35 disabled:pointer-events-none"
                          aria-label="Move down"
                        >
                          <ChevronDown size={13} strokeWidth={1.75} />
                        </button>
                        <input
                          type="checkbox"
                          checked={op.enabled}
                          onChange={(e) => updateOp(op.id, { enabled: e.target.checked })}
                          className="accent-[var(--accent)] cursor-pointer mx-1"
                          aria-label={t(`aug.op.${op.opType.toLowerCase()}`)}
                        />
                        <button
                          type="button"
                          onClick={() => removeOp(op.id)}
                          aria-label={t('mix.remove')}
                          className="icon-btn h-[22px] w-[22px] hover:text-[var(--danger)]"
                        >
                          <X size={13.5} strokeWidth={1.75} />
                        </button>
                      </div>
                    </div>

                    <div className="space-y-1.5 text-[12px]">
                      {Object.entries(op.params).some(([, value]) => typeof value === 'boolean') && (
                        <div className="flex items-center gap-4 flex-wrap">
                          {Object.entries(op.params)
                            .filter(([, value]) => typeof value === 'boolean')
                            .map(([key, value]) => (
                              <label key={key} className="flex items-center gap-1.5 cursor-pointer select-none">
                                <input
                                  type="checkbox"
                                  checked={Boolean(value)}
                                  onChange={(e) =>
                                    updateOp(op.id, { params: { ...op.params, [key]: e.target.checked } })
                                  }
                                  className="accent-[var(--accent)] cursor-pointer"
                                />
                                <span className="text-[12px] text-[var(--text-secondary)]">
                                  {t(`aug.param.${key}`)}
                                </span>
                              </label>
                            ))}
                        </div>
                      )}

                      {Object.entries(op.params)
                        .filter(([, value]) => typeof value === 'number')
                        .map(([key, value]) => {
                          const spec = PARAM_SPECS[key] ?? {
                            min: 0,
                            max: 100,
                            step: 0.1,
                            format: (v: number) => `${v}`,
                          };
                          const numVal = typeof value === 'number' ? value : Number(value) || 0;
                          return (
                            <div key={key} className="flex items-center gap-2">
                              <span className="w-12 text-[11.5px] text-[var(--text-muted)] truncate">
                                {t(`aug.param.${key}`)}
                              </span>
                              <input
                                type="range"
                                min={spec.min}
                                max={spec.max}
                                step={spec.step}
                                value={numVal}
                                onChange={(e) => {
                                  const v = parseFloat(e.target.value);
                                  if (Number.isFinite(v)) {
                                    updateOp(op.id, { params: { ...op.params, [key]: v } });
                                  }
                                }}
                                className="flex-1"
                              />
                              <span className="w-14 text-right font-mono tabular-nums text-[12px] text-[var(--text-secondary)]">
                                {spec.format(numVal)}
                              </span>
                            </div>
                          );
                        })}

                      <div className="flex items-center gap-2">
                        <span className="w-12 text-[11.5px] text-[var(--text-muted)] font-mono">p</span>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={op.probability}
                          onChange={(e) => updateOp(op.id, { probability: parseFloat(e.target.value) })}
                          className="flex-1"
                        />
                        <span className="w-11 text-right font-mono tabular-nums text-[12px] text-[var(--text-secondary)]">
                          {op.probability.toFixed(2)}
                        </span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="shrink-0 border-t border-[var(--border)] bg-[var(--bg-subtle)] p-3 space-y-2.5">
          <div className="flex items-center gap-2">
            <input
              type="number"
              min={0}
              value={seed}
              onChange={(e) => {
                const v = parseInt(e.target.value, 10);
                setSeed(Number.isFinite(v) && v >= 0 ? v : 0);
              }}
              title={t('aug.seed')}
              aria-label={t('aug.seed')}
              className="input h-[28px] w-20 font-mono tabular-nums text-[12px]"
            />
            <div className="flex-1 min-w-0 flex items-center gap-1.5">
              <input
                type="text"
                value={outputDir}
                onChange={(e) => setOutputDir(e.target.value)}
                placeholder={t('aug.outputDir')}
                aria-label={t('aug.outputDir')}
                className="input h-[28px] flex-1 min-w-0 font-mono text-[12px]"
              />
              <button
                type="button"
                onClick={browseOutput}
                className="btn-secondary h-[28px] px-2.5 text-[12px]"
              >
                {t('aug.browse')}
              </button>
            </div>
          </div>

          {sameAsSource && (
            <p className="text-[11.5px] text-[var(--danger)]">{t('aug.sameAsSource')}</p>
          )}

          {result && (
            <div className={`${result.success ? 'result-ok' : 'result-fail'} text-[12px] break-words`}>
              <div>{result.message}</div>
              {result.outputPath && (
                <div className="mt-0.5 font-mono text-[11px] break-all selectable">{result.outputPath}</div>
              )}
            </div>
          )}

          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono text-[var(--text-muted)] truncate">
              {t('aug.seed')}: {seed}
            </span>
            <button
              type="button"
              onClick={handleRun}
              disabled={running || activeOps.length === 0 || !outputDir || sameAsSource}
              className="btn-primary h-[28px] px-3 text-[12px]"
            >
              <Play size={13} strokeWidth={1.75} />
              <span>{running ? t('aug.running') : t('aug.runShort')}</span>
            </button>
          </div>
        </div>
      </div>

      <div className="h-full flex flex-col bg-[var(--bg-subtle)] overflow-hidden">
        <div className="h-[36px] shrink-0 border-b border-[var(--border)] bg-[var(--surface)] px-3 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span className="text-[12.5px] font-semibold text-[var(--text)]">{t('aug.livePreview')}</span>
            <div className="h-[24px] p-0.5 bg-[var(--bg-subtle)] border border-[var(--border)] rounded-[4px] inline-flex items-center text-[11px]">
              <button
                type="button"
                onClick={() => setViewMode('single')}
                className={`px-2 h-full rounded-[3px] transition-colors ${
                  viewMode === 'single'
                    ? 'bg-[var(--surface-active)] text-[var(--text)] font-medium'
                    : 'text-[var(--text-muted)] hover:text-[var(--text)]'
                }`}
              >
                {t('aug.viewSingle')}
              </button>
              <button
                type="button"
                onClick={() => setViewMode('side')}
                className={`px-2 h-full rounded-[3px] transition-colors ${
                  viewMode === 'side'
                    ? 'bg-[var(--surface-active)] text-[var(--text)] font-medium'
                    : 'text-[var(--text-muted)] hover:text-[var(--text)]'
                }`}
              >
                {t('aug.viewSideBySide')}
              </button>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <select
              value={safePreviewIdx}
              onChange={(e) => setPreviewIdx(parseInt(e.target.value, 10) || 0)}
              aria-label={t('aug.previewImage')}
              className="input h-[26px] py-0 text-[12px] font-mono max-w-[200px]"
            >
              {dataset.images.map((img, i) => (
                <option key={img.id ?? i} value={i}>
                  {img.file_name}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={refreshPreview}
              disabled={previewing || activeOps.length === 0}
              title={t('aug.refresh')}
              aria-label={t('aug.refresh')}
              className="icon-btn h-[26px] w-[26px] border border-[var(--border)] disabled:opacity-45 disabled:pointer-events-none"
            >
              <RefreshCw size={13.5} strokeWidth={1.75} className={previewing ? 'animate-spin' : ''} />
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 p-4 flex items-center justify-center overflow-auto">
          {previewError ? (
            <div className="result-fail max-w-lg break-words">{previewError}</div>
          ) : activeOps.length === 0 ? (
            sampleSrc ? (
              <div className="flex flex-col items-center gap-3 w-full h-full justify-center">
                <div className="px-2.5 py-1 rounded-[4px] bg-[var(--surface)] border border-[var(--border)] text-[11.5px] text-[var(--text-secondary)]">
                  {t('aug.emptyPreviewBanner')}
                </div>
                <div className="panel flex flex-col max-h-[68vh] w-full max-w-3xl overflow-hidden">
                  <div className="flex-1 min-h-0 bg-[var(--bg-subtle)] flex items-center justify-center p-2">
                    <img
                      src={sampleSrc}
                      alt={sampleImage?.file_name || t('aug.original')}
                      className="max-h-full max-w-full object-contain"
                    />
                  </div>
                  <div className="h-[24px] px-2.5 border-t border-[var(--border)] bg-[var(--surface)] flex items-center justify-between text-[11px] font-mono text-[var(--text-secondary)]">
                    <span>{t('aug.original')}</span>
                    <span className="truncate max-w-[220px]">{sampleImage?.file_name}</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-[12px] text-[var(--text-muted)]">{t('aug.noPreview')}</div>
            )
          ) : previewImages.length > 0 ? (
            viewMode === 'side' ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 w-full h-full items-center">
                <div className="panel flex flex-col h-full max-h-[68vh] overflow-hidden">
                  <div className="flex-1 min-h-0 bg-[var(--bg-subtle)] flex items-center justify-center p-2">
                    <img
                      src={`data:image/png;base64,${previewImages[0]}`}
                      alt={t('aug.original')}
                      className="max-h-full max-w-full object-contain"
                    />
                  </div>
                  <div className="h-[24px] px-2.5 border-t border-[var(--border)] bg-[var(--surface)] flex items-center justify-between text-[11px] font-mono text-[var(--text-secondary)]">
                    <span>{t('aug.original')}</span>
                    <span className="truncate max-w-[160px]">{sampleImage?.file_name}</span>
                  </div>
                </div>
                <div className="panel flex flex-col h-full max-h-[68vh] overflow-hidden">
                  <div className="flex-1 min-h-0 bg-[var(--bg-subtle)] flex items-center justify-center p-2">
                    <img
                      src={`data:image/png;base64,${previewImages[1] ?? previewImages[0]}`}
                      alt={t('aug.variant', { n: 1 })}
                      className="max-h-full max-w-full object-contain"
                    />
                  </div>
                  <div className="h-[24px] px-2.5 border-t border-[var(--border)] bg-[var(--surface)] flex items-center justify-between text-[11px] font-mono text-[var(--text-secondary)]">
                    <span>{t('aug.variant', { n: 1 })}</span>
                    <span>{activeOps.length} ops</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="panel flex flex-col max-h-[72vh] w-full max-w-3xl overflow-hidden">
                <div className="flex-1 min-h-0 bg-[var(--bg-subtle)] flex items-center justify-center p-2">
                  <img
                    src={`data:image/png;base64,${previewImages[1] ?? previewImages[0]}`}
                    alt={t('aug.variant', { n: 1 })}
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
                <div className="h-[24px] px-2.5 border-t border-[var(--border)] bg-[var(--surface)] flex items-center justify-between text-[11px] font-mono text-[var(--text-secondary)]">
                  <span>{t('aug.variant', { n: 1 })}</span>
                  <span className="truncate max-w-[200px]">{sampleImage?.file_name}</span>
                </div>
              </div>
            )
          ) : (
            <div className="text-[12px] font-mono text-[var(--text-muted)]">
              {previewing ? t('aug.previewing') : t('aug.noPreview')}
            </div>
          )}
        </div>

        <div className="h-[28px] shrink-0 border-t border-[var(--border)] bg-[var(--surface)] px-3 flex items-center text-[11.5px] text-[var(--text-muted)] truncate">
          {t('aug.previewNote')}
        </div>
      </div>
    </div>
  );
}

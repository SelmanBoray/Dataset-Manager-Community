import { useCallback, useEffect, useMemo, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { AlertCircle, FolderPlus, Merge, Trash2 } from 'lucide-react';
import { useDataset } from '../hooks/useDataset';
import { useWorkspace } from '../hooks/useWorkspace';
import { useOperationStatus } from '../hooks/useOperationStatus';
import { useI18n } from '../i18n';
import { DetectedFormat, MixSource, OperationResult } from '../types/dataset';

type MixStrategy = 'Concatenate' | 'Stratified' | 'Balanced';

const STRATEGIES: { value: MixStrategy; labelKey: string; descKey: string }[] = [
  { value: 'Concatenate', labelKey: 'mix.concatenate', descKey: 'mix.concatenateDesc' },
  { value: 'Stratified', labelKey: 'mix.stratified', descKey: 'mix.stratifiedDesc' },
  { value: 'Balanced', labelKey: 'mix.balanced', descKey: 'mix.balancedDesc' },
];

function normalizePath(p: string): string {
  return p.replace(/[\\/]+$/, '').toLowerCase();
}

export default function Mixer() {
  const { dataset } = useDataset();
  const { workspaces } = useWorkspace();
  const { startOperation, finishOperation } = useOperationStatus();
  const { t } = useI18n();
  const [sources, setSources] = useState<MixSource[]>([]);
  const [detectedFormats, setDetectedFormats] = useState<Record<string, string>>({});
  const [strategy, setStrategy] = useState<MixStrategy>('Stratified');
  const [balanceClasses, setBalanceClasses] = useState(true);
  const [mixing, setMixing] = useState(false);
  const [result, setResult] = useState<OperationResult | null>(null);

  const addPaths = useCallback((rawPaths: string[]) => {
    const uniqueInput: string[] = [];
    const seen = new Set<string>();
    for (const raw of rawPaths) {
      if (!raw) continue;
      const key = normalizePath(raw);
      if (!seen.has(key)) {
        seen.add(key);
        uniqueInput.push(raw);
      }
    }
    if (uniqueInput.length === 0) return;

    setSources((prev) => {
      const existing = new Set(prev.map((s) => normalizePath(s.path)));
      const next = [...prev];
      for (const path of uniqueInput) {
        const key = normalizePath(path);
        if (!existing.has(key)) {
          existing.add(key);
          next.push({ path, weight: 1, maxSamples: undefined });
        }
      }
      return next;
    });

    uniqueInput.forEach((path) => {
      invoke<DetectedFormat>('detect_workspace_format', { path })
        .then((fmt) => {
          setDetectedFormats((prev) => ({
            ...prev,
            [path]: fmt?.type ?? 'Unknown',
          }));
        })
        .catch(() => {
          setDetectedFormats((prev) => ({
            ...prev,
            [path]: prev[path] ?? 'Unknown',
          }));
        });
    });
  }, []);

  useEffect(() => {
    const onMixerDrop = (e: Event) => {
      const paths = (e as CustomEvent<{ paths: string[] }>).detail?.paths;
      if (Array.isArray(paths) && paths.length > 0) {
        addPaths(paths);
      }
    };
    window.addEventListener('dm:mixer-drop', onMixerDrop);
    return () => {
      window.removeEventListener('dm:mixer-drop', onMixerDrop);
    };
  }, [addPaths]);

  const addSource = async () => {
    const path = await open({ directory: true, title: t('mix.selectFolderTitle') });
    if (path && typeof path === 'string') {
      addPaths([path]);
    }
  };

  const handleMix = async () => {
    if (sources.length < 2) return;
    setMixing(true);
    setResult(null);
    startOperation(t('mix.mixing'));
    try {
      const res = await invoke<OperationResult>('mix_datasets', {
        sources,
        config: { strategy, outputFormat: { type: 'YOLO' }, balanceClasses },
      });
      setResult(res);
      const summary = res.outputPath ? `${res.message} (${res.outputPath})` : res.message;
      finishOperation(summary, res.success ? 'success' : 'error');
    } catch (err) {
      const msg = String(err);
      setResult({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setMixing(false);
    }
  };

  const updateSource = (
    idx: number,
    updates: { weight?: number; maxSamples?: number | undefined }
  ) => {
    setSources((s) => s.map((src, i) => (i === idx ? { ...src, ...updates } : src)));
  };

  const removeSource = (idx: number) => {
    setSources((s) => s.filter((_, i) => i !== idx));
  };

  const summary = useMemo(() => {
    const formatSet = new Set<string>();
    let knownImages = 0;
    let knownAnnotations = 0;
    let matchedCount = 0;
    const classSet = new Set<string>();

    for (const src of sources) {
      const norm = normalizePath(src.path);
      const ws = workspaces.find((w) => normalizePath(w.path) === norm);
      const fmt = detectedFormats[src.path] ?? ws?.detected_format?.type;
      if (fmt && fmt !== 'Unknown') {
        formatSet.add(fmt);
      }
      if (dataset && normalizePath(dataset.info.path) === norm) {
        matchedCount += 1;
        const imgCount = src.maxSamples
          ? Math.min(dataset.info.total_images, src.maxSamples)
          : dataset.info.total_images;
        knownImages += imgCount;
        knownAnnotations += dataset.info.total_annotations;
        for (const cat of dataset.categories) {
          classSet.add(cat.name);
        }
      } else if (src.maxSamples) {
        knownImages += src.maxSamples;
      }
    }

    const estImagesText =
      sources.length === 0
        ? '0'
        : knownImages > 0
        ? matchedCount === sources.length
          ? knownImages.toLocaleString()
          : `≥ ${knownImages.toLocaleString()}`
        : '—';

    const estAnnotationsText =
      sources.length === 0
        ? '0'
        : knownAnnotations > 0
        ? matchedCount === sources.length
          ? knownAnnotations.toLocaleString()
          : `≥ ${knownAnnotations.toLocaleString()}`
        : '—';

    const classesText = classSet.size > 0 ? classSet.size.toLocaleString() : '—';

    return {
      formats: Array.from(formatSet),
      estImagesText,
      estAnnotationsText,
      classesText,
    };
  }, [dataset, detectedFormats, sources, workspaces]);

  return (
    <div className="p-4 max-w-[1320px] space-y-4">
      <div className="grid lg:grid-cols-[1.4fr_1fr] gap-4 items-start">
        <div className="space-y-4">
          <div className="panel overflow-hidden">
            <div className="panel-head">
              <h3 className="text-[13px] font-semibold text-[var(--text)]">
                {t('mix.sourceDatasets')}
              </h3>
              <button
                type="button"
                onClick={addSource}
                className="btn-secondary h-[28px] px-2.5 text-[12px]"
              >
                <FolderPlus size={13.5} strokeWidth={1.75} />
                <span>{t('mix.addFolderShort')}</span>
              </button>
            </div>

            {sources.length === 0 ? (
              <div
                role="button"
                tabIndex={0}
                onClick={addSource}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    addSource();
                  }
                }}
                className="min-h-[110px] m-3.5 rounded-[4px] border border-dashed border-[var(--border-strong)] bg-[var(--bg-subtle)] hover:border-[var(--accent)] flex flex-col items-center justify-center p-4 text-center cursor-pointer transition-colors"
              >
                <FolderPlus
                  size={18}
                  strokeWidth={1.75}
                  className="text-[var(--text-muted)] mb-1.5"
                />
                <span className="text-[12px] text-[var(--text-secondary)]">
                  {t('mix.dropzoneHint')}
                </span>
              </div>
            ) : (
              <div className="divide-y divide-[var(--border)]">
                {sources.map((src, i) => (
                  <div
                    key={src.path}
                    className="px-3.5 py-2.5 flex items-center justify-between gap-3 flex-wrap"
                  >
                    <div className="flex items-center gap-2.5 min-w-0 flex-1">
                      <span className="font-mono text-[11.5px] text-[var(--text-muted)] tabular-nums w-5 shrink-0">
                        {String(i + 1).padStart(2, '0')}
                      </span>
                      <span
                        className="font-mono text-[12px] text-[var(--text)] truncate max-w-[340px] file-path"
                        title={src.path}
                      >
                        {src.path}
                      </span>
                      <span className="chip shrink-0">
                        {detectedFormats[src.path] || '...'}
                      </span>
                    </div>

                    <div className="flex items-center gap-2.5 shrink-0">
                      <label className="flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)]">
                        <span>{t('mix.weight')}</span>
                        <input
                          type="number"
                          value={src.weight}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            updateSource(i, {
                              weight: Number.isFinite(v) && v > 0 ? v : 0.1,
                            });
                          }}
                          step={0.1}
                          min={0.1}
                          className="input h-[26px] w-16 font-mono tabular-nums text-[12px]"
                        />
                      </label>

                      <label className="flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)]">
                        <span>{t('mix.maxSamples')}</span>
                        <input
                          type="number"
                          value={src.maxSamples ?? ''}
                          onChange={(e) => {
                            const v = parseInt(e.target.value, 10);
                            updateSource(i, {
                              maxSamples: Number.isFinite(v) && v > 0 ? v : undefined,
                            });
                          }}
                          placeholder={t('mix.noLimit')}
                          className="input h-[26px] w-24 font-mono tabular-nums text-[12px]"
                        />
                      </label>

                      <button
                        type="button"
                        onClick={() => removeSource(i)}
                        title={t('mix.remove')}
                        aria-label={t('mix.remove')}
                        className="icon-btn hover:text-[var(--danger)]"
                      >
                        <Trash2 size={14} strokeWidth={1.75} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="panel p-3.5 space-y-3">
            <h3 className="text-[13px] font-semibold text-[var(--text)]">
              {t('mix.strategy')}
            </h3>

            <div className="space-y-1.5">
              {STRATEGIES.map((s) => {
                const active = strategy === s.value;
                return (
                  <label
                    key={s.value}
                    className={`p-2.5 rounded-[4px] border cursor-pointer flex items-start gap-2.5 transition-colors ${
                      active
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                        : 'border-[var(--border)] bg-[var(--bg-subtle)] hover:bg-[var(--surface-hover)]'
                    }`}
                  >
                    <input
                      type="radio"
                      name="mix-strategy"
                      value={s.value}
                      checked={active}
                      onChange={(e) => setStrategy(e.target.value as MixStrategy)}
                      className="mt-0.5 accent-[var(--accent)] shrink-0"
                    />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-medium text-[var(--text)]">
                        {t(s.labelKey)}
                      </div>
                      <div className="text-[11.5px] text-[var(--text-secondary)] mt-0.5">
                        {t(s.descKey)}
                      </div>
                    </div>
                  </label>
                );
              })}
            </div>

            <label className="pt-1 flex items-center gap-2 cursor-pointer text-[12.5px] text-[var(--text)]">
              <input
                type="checkbox"
                checked={balanceClasses}
                onChange={(e) => setBalanceClasses(e.target.checked)}
                className="accent-[var(--accent)] shrink-0"
              />
              <span>{t('mix.balanceClasses')}</span>
            </label>
          </div>
        </div>

        <div className="panel flex flex-col overflow-hidden">
          <div className="panel-head">
            <h3 className="text-[13px] font-semibold text-[var(--text)]">
              {t('mix.summaryTitle')}
            </h3>
          </div>

          <div className="p-3.5 space-y-3">
            <div className="rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] divide-y divide-[var(--border)] font-mono text-[12px]">
              <div className="px-3 py-2 flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">{t('mix.summarySources')}</span>
                <span className="tabular-nums font-semibold text-[var(--text)]">
                  {sources.length}
                </span>
              </div>
              <div className="px-3 py-2 flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">{t('dash.info.format')}</span>
                <span className="text-[var(--text)] text-right">
                  {summary.formats.length > 0 ? summary.formats.join(', ') : '—'}
                </span>
              </div>
              <div className="px-3 py-2 flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">{t('mix.summaryEstImages')}</span>
                <span className="tabular-nums text-[var(--text)]">{summary.estImagesText}</span>
              </div>
              <div className="px-3 py-2 flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">
                  {t('mix.summaryEstAnnotations')}
                </span>
                <span className="tabular-nums text-[var(--text)]">
                  {summary.estAnnotationsText}
                </span>
              </div>
              <div className="px-3 py-2 flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">{t('mix.summaryClasses')}</span>
                <span className="tabular-nums text-[var(--text)]">{summary.classesText}</span>
              </div>
            </div>

            {sources.length < 2 && (
              <div className="flex items-start gap-2 text-[12px] text-[var(--text-secondary)]">
                <AlertCircle
                  size={13.5}
                  strokeWidth={1.75}
                  className="text-[var(--text-muted)] shrink-0 mt-0.5"
                />
                <span>{t('mix.minSourcesHint')}</span>
              </div>
            )}
          </div>

          <div className="px-3.5 py-2.5 border-t border-[var(--border)] bg-[var(--bg-subtle)] flex items-center justify-end">
            <button
              type="button"
              onClick={handleMix}
              disabled={mixing || sources.length < 2}
              className="btn-primary"
            >
              <Merge size={13.5} strokeWidth={1.75} />
              <span>{mixing ? t('mix.mixing') : t('mix.run')}</span>
            </button>
          </div>
        </div>
      </div>

      {result && (
        <div className={`font-mono text-[12px] break-words ${result.success ? 'result-ok' : 'result-fail'}`}>
          <div>{result.message}</div>
          {result.outputPath && (
            <div className="mt-1 text-[11.5px] break-all">{result.outputPath}</div>
          )}
        </div>
      )}
    </div>
  );
}

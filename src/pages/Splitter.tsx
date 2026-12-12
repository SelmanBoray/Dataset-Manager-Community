import { useCallback, useEffect, useMemo, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { AlertTriangle, Check, ChevronDown, ChevronRight, Search, ShieldCheck, Split } from 'lucide-react';
import { useDataset } from '../hooks/useDataset';
import { useOperationStatus } from '../hooks/useOperationStatus';
import { useI18n } from '../i18n';
import { OperationResult } from '../types/dataset';

const RATIO_PRESETS = [
  { label: '80/10/10', v: { train: 0.8, val: 0.1, test: 0.1 } },
  { label: '70/20/10', v: { train: 0.7, val: 0.2, test: 0.1 } },
  { label: '70/15/15', v: { train: 0.7, val: 0.15, test: 0.15 } },
] as const;

const RATIO_FIELDS = [
  { key: 'train' as const, dotColor: 'var(--accent)', barClass: 'bg-[var(--accent)]' },
  { key: 'val' as const, dotColor: '#5b8def', barClass: 'bg-[#5b8def]' },
  { key: 'test' as const, dotColor: '#717886', barClass: 'bg-[#717886]' },
];

const STRATEGIES = ['Random', 'Stratified', 'BySource'] as const;
const EXPORT_FORMATS = ['YOLO', 'COCO', 'VOC', 'LabelStudio', 'HuggingFace'] as const;

export default function Splitter() {
  const { dataset } = useDataset();
  const { startOperation, finishOperation } = useOperationStatus();
  const { t } = useI18n();
  const [ratios, setRatios] = useState({ train: 0.7, val: 0.2, test: 0.1 });
  const [strategy, setStrategy] = useState<'Random' | 'Stratified' | 'BySource'>('Stratified');
  const [outputFormats, setOutputFormats] = useState<string[]>(['YOLO', 'COCO']);
  const [seed, setSeed] = useState(42);
  const [similarityAware, setSimilarityAware] = useState(false);
  const [similarityHamming, setSimilarityHamming] = useState(6);
  const [splitting, setSplitting] = useState(false);
  const [result, setResult] = useState<OperationResult | null>(null);
  const [hideEmpty, setHideEmpty] = useState(true);
  const [showEmptyExpanded, setShowEmptyExpanded] = useState(false);
  const [classSearch, setClassSearch] = useState('');

  const handleRatioChange = (key: 'train' | 'val' | 'test', value: number) => {
    const safe = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
    setRatios((prev) => ({ ...prev, [key]: safe }));
  };

  const totalRatio = ratios.train + ratios.val + ratios.test;
  const totalOk = Math.abs(totalRatio - 1) < 0.01;
  const barDenom = Math.max(1, totalRatio);

  const handleSplit = useCallback(async () => {
    if (!dataset || splitting || !totalOk || outputFormats.length === 0) return;
    const validSeed = Number.isFinite(seed) && seed >= 0 ? seed : 42;
    const validHamming = Math.min(
      12,
      Math.max(2, Number.isFinite(similarityHamming) ? Math.round(similarityHamming) : 6),
    );
    setSplitting(true);
    setResult(null);
    startOperation(t('split.splitting'));
    try {
      const res = await invoke<OperationResult>('split_dataset', {
        dataset: null,
        config: {
          ratios: { train: ratios.train, val: ratios.val, test: ratios.test },
          strategy,
          outputFormats: outputFormats.map((f) => ({ type: f })),
          seed: validSeed,
          similarityAware,
          similarityHamming: similarityAware ? validHamming : undefined,
        },
      });
      setResult(res);
      finishOperation(res.message, res.success ? 'success' : 'error');
    } catch (err) {
      const msg = String(err);
      setResult({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setSplitting(false);
    }
  }, [
    dataset,
    splitting,
    totalOk,
    outputFormats,
    seed,
    ratios,
    strategy,
    similarityAware,
    similarityHamming,
    startOperation,
    finishOperation,
    t,
  ]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        if (!splitting && totalOk && outputFormats.length > 0 && dataset) {
          e.preventDefault();
          handleSplit();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [splitting, totalOk, outputFormats.length, dataset, handleSplit]);

  const classRows = useMemo(() => {
    if (!dataset) return [];
    const query = classSearch.trim().toLowerCase();
    return dataset.categories
      .map((cat) => {
        const count = dataset.info.class_distribution[cat.name] || 0;
        return {
          id: cat.id,
          name: cat.name,
          color: cat.color,
          count,
          estTrain: Math.round(count * ratios.train),
          estVal: Math.round(count * ratios.val),
          estTest: Math.round(count * ratios.test),
        };
      })
      .filter((row) => (!query ? true : row.name.toLowerCase().includes(query)));
  }, [dataset, classSearch, ratios]);

  const hasSearchQuery = classSearch.trim().length > 0;
  const activeRows = useMemo(() => classRows.filter((r) => r.count > 0), [classRows]);
  const emptyRows = useMemo(() => classRows.filter((r) => r.count === 0), [classRows]);
  const visibleRows = hasSearchQuery || !hideEmpty ? classRows : activeRows;
  const showCollapsibleEmpty = !hasSearchQuery && hideEmpty && emptyRows.length > 0;

  const totals = useMemo(() => {
    return classRows.reduce(
      (acc, row) => {
        acc.count += row.count;
        acc.train += row.estTrain;
        acc.val += row.estVal;
        acc.test += row.estTest;
        return acc;
      },
      { count: 0, train: 0, val: 0, test: 0 },
    );
  }, [classRows]);

  if (!dataset) {
    return (
      <div className="p-4 max-w-[1360px]">
        <div className="panel py-14 px-6 text-center text-[12.5px] text-[var(--text-muted)]">
          {t('split.noDataset')}
        </div>
      </div>
    );
  }

  const renderRow = (row: (typeof classRows)[number], isEmpty: boolean) => (
    <tr
      key={row.id}
      className={`border-t border-[var(--border)] hover:bg-[var(--surface-hover)] transition-colors ${
        isEmpty ? 'opacity-45' : ''
      }`}
    >
      <td className="px-3.5 py-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className="w-1.5 h-1.5 rounded-full shrink-0"
            style={{ backgroundColor: row.color }}
          />
          <span className="font-mono text-[12.5px] text-[var(--text)] truncate">{row.name}</span>
        </div>
      </td>
      <td className="px-3.5 py-2 text-right font-mono tabular-nums text-[var(--text)]">
        {row.count.toLocaleString()}
      </td>
      <td className="px-3.5 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
        ~{row.estTrain.toLocaleString()}
      </td>
      <td className="px-3.5 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
        ~{row.estVal.toLocaleString()}
      </td>
      <td className="px-3.5 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
        ~{row.estTest.toLocaleString()}
      </td>
    </tr>
  );

  return (
    <div className="p-4 max-w-[1360px]">
      <div className="grid lg:grid-cols-[440px_1fr] gap-4 items-start">
        <div className="panel flex flex-col overflow-hidden">
          <div className="p-3.5 space-y-4">
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <span className="text-[13px] font-semibold text-[var(--text)]">{t('split.ratios')}</span>
                <div className="flex items-center gap-1.5">
                  {RATIO_PRESETS.map((preset) => {
                    const isActive =
                      Math.abs(ratios.train - preset.v.train) < 0.001 &&
                      Math.abs(ratios.val - preset.v.val) < 0.001 &&
                      Math.abs(ratios.test - preset.v.test) < 0.001;
                    return (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() => setRatios({ ...preset.v })}
                        className={`px-1.5 h-[22px] rounded-[3px] border text-[11px] font-mono tabular-nums transition-colors ${
                          isActive
                            ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text)]'
                            : 'border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text)]'
                        }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                  <span
                    className={`inline-flex items-center gap-1 text-[12px] font-mono tabular-nums ${
                      totalOk ? 'text-[var(--success)]' : 'text-[var(--warning)]'
                    }`}
                  >
                    {totalOk ? (
                      <Check size={12} strokeWidth={1.75} />
                    ) : (
                      <AlertTriangle size={12} strokeWidth={1.75} />
                    )}
                    {Math.round(totalRatio * 100)}%
                  </span>
                </div>
              </div>

              <div className="h-[8px] w-full rounded-[4px] bg-[var(--bg-subtle)] overflow-hidden flex">
                {RATIO_FIELDS.map((field) => (
                  <div
                    key={field.key}
                    className={`h-full transition-all ${field.barClass}`}
                    style={{ width: `${(ratios[field.key] / barDenom) * 100}%` }}
                  />
                ))}
              </div>

              <div className="space-y-2 pt-0.5">
                {RATIO_FIELDS.map((field) => (
                  <div key={field.key} className="flex items-center gap-2.5">
                    <label
                      htmlFor={`split-ratio-${field.key}`}
                      className="w-24 flex items-center gap-1.5 text-[12.5px] text-[var(--text-secondary)] truncate"
                      title={t(`split.ratio.${field.key}`)}
                    >
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: field.dotColor }}
                      />
                      <span className="truncate">{t(`split.ratio.${field.key}`)}</span>
                    </label>
                    <input
                      id={`split-ratio-${field.key}`}
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={ratios[field.key]}
                      onChange={(e) => handleRatioChange(field.key, parseFloat(e.target.value))}
                      className="flex-1"
                    />
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.05}
                      value={ratios[field.key]}
                      onChange={(e) => handleRatioChange(field.key, parseFloat(e.target.value))}
                      aria-label={t(`split.ratio.${field.key}`)}
                      className="input h-[26px] w-16 px-1.5 text-right font-mono tabular-nums text-[12px]"
                    />
                    <span className="w-10 text-right font-mono tabular-nums text-[12px] text-[var(--text-secondary)]">
                      {Math.round(ratios[field.key] * 100)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-[12px] font-medium text-[var(--text-secondary)]">
                {t('split.strategy')}
              </div>
              <div className="space-y-1.5">
                {STRATEGIES.map((s) => {
                  const active = strategy === s;
                  return (
                    <label
                      key={s}
                      className={`p-2.5 rounded-[4px] border cursor-pointer flex items-start gap-2.5 transition-colors ${
                        active
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                          : 'border-[var(--border)] bg-[var(--bg-subtle)] hover:bg-[var(--surface-hover)]'
                      }`}
                    >
                      <input
                        type="radio"
                        name="split-strategy"
                        value={s}
                        checked={active}
                        onChange={(e) => setStrategy(e.target.value as 'Random' | 'Stratified' | 'BySource')}
                        className="accent-[var(--accent)] mt-0.5 shrink-0 cursor-pointer"
                      />
                      <div className="min-w-0">
                        <div className="text-[12.5px] font-medium text-[var(--text)]">
                          {t(`split.strat.${s.toLowerCase()}`)}
                        </div>
                        <div className="text-[11.5px] text-[var(--text-secondary)]">
                          {t(`split.strat.${s.toLowerCase()}Desc`)}
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>

            <div
              className={`p-2.5 rounded-[4px] border transition-colors ${
                similarityAware
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                  : 'border-[var(--border)] bg-[var(--bg-subtle)] hover:bg-[var(--surface-hover)]'
              }`}
            >
              <label className="flex items-start gap-2.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={similarityAware}
                  onChange={(e) => setSimilarityAware(e.target.checked)}
                  className="accent-[var(--accent)] mt-0.5 shrink-0 cursor-pointer"
                />
                <div className="min-w-0 flex-1">
                  <div className="text-[12.5px] font-medium text-[var(--text)] flex items-center gap-1.5">
                    <ShieldCheck size={13.5} strokeWidth={1.75} className="text-[var(--accent)] shrink-0" />
                    <span>{t('split.similarityAware')}</span>
                  </div>
                  <div className="text-[11.5px] text-[var(--text-secondary)]">
                    {t('split.similarityAwareDesc')}
                  </div>
                </div>
              </label>
              {similarityAware && (
                <div className="mt-2 pt-2 border-t border-[var(--border)] pl-6 flex items-center justify-between gap-2">
                  <label
                    htmlFor="split-similarity-hamming"
                    className="text-[12px] text-[var(--text-secondary)]"
                  >
                    {t('split.similarityHamming')}
                  </label>
                  <input
                    id="split-similarity-hamming"
                    type="number"
                    min={2}
                    max={12}
                    value={similarityHamming}
                    onChange={(e) => {
                      const v = parseInt(e.target.value, 10);
                      setSimilarityHamming(
                        Number.isFinite(v) ? Math.min(12, Math.max(2, v)) : 6,
                      );
                    }}
                    className="input h-[26px] w-16 px-1.5 text-right font-mono tabular-nums text-[12px]"
                  />
                </div>
              )}
            </div>

            <div className="grid sm:grid-cols-[1fr_110px] gap-3 pt-1">
              <div>
                <div className="text-[12px] font-medium text-[var(--text-secondary)] mb-1.5">
                  {t('split.exportFormats')}
                </div>
                <div className="flex flex-wrap gap-x-3.5 gap-y-1.5">
                  {EXPORT_FORMATS.map((f) => (
                    <label key={f} className="flex items-center gap-1.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={outputFormats.includes(f)}
                        onChange={(e) =>
                          setOutputFormats((prev) =>
                            e.target.checked ? [...prev, f] : prev.filter((x) => x !== f),
                          )
                        }
                        className="accent-[var(--accent)] cursor-pointer"
                      />
                      <span className="font-mono text-[12px] text-[var(--text)]">{f}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div>
                <label
                  htmlFor="split-seed"
                  className="block text-[12px] font-medium text-[var(--text-secondary)] mb-1.5"
                >
                  {t('split.seed')}
                </label>
                <input
                  id="split-seed"
                  type="number"
                  min={0}
                  value={seed}
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    setSeed(Number.isFinite(v) && v >= 0 ? v : 0);
                  }}
                  className="input h-[28px] w-24 font-mono tabular-nums text-[12px]"
                />
              </div>
            </div>
          </div>

          {result && (
            <div className={`${result.success ? 'result-ok' : 'result-fail'} m-3.5 mt-0 font-mono text-[12px] space-y-2`}>
              <div className="break-words">{result.message}</div>
              {result.outputPath && (
                <div className="text-[11px] break-all selectable">{result.outputPath}</div>
              )}
              {result.splitInfo && (
                <div className="pt-1 border-t border-[var(--border)] space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-[11.5px] font-mono tabular-nums">
                    <span className="text-[var(--text-secondary)]">{t('split.actualResult')}</span>
                    <span>
                      {t('split.ratio.train')}: {result.splitInfo.trainCount} / {t('split.ratio.val')}:{' '}
                      {result.splitInfo.valCount} / {t('split.ratio.test')}: {result.splitInfo.testCount}
                    </span>
                  </div>
                  {result.splitInfo.leakagePrevented && (
                    <div>
                      <span className="bg-[var(--success-soft)] text-[var(--success-text-soft)] border border-[var(--success)]/30 rounded-[4px] px-2 py-0.5 inline-flex items-center gap-1.5 text-[11px]">
                        <ShieldCheck size={13} strokeWidth={1.75} />
                        <span>
                          {t('split.leakageBadge', {
                            count: result.splitInfo.preservedClusters ?? 0,
                          })}
                        </span>
                      </span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div className="px-3.5 py-2.5 border-t border-[var(--border)] bg-[var(--bg-subtle)] flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono text-[var(--text-muted)]">Ctrl+Enter</span>
            <button
              type="button"
              onClick={handleSplit}
              disabled={splitting || !totalOk || outputFormats.length === 0}
              className="btn-primary h-[28px] px-3 text-[12px]"
            >
              <Split size={13.5} strokeWidth={1.75} />
              <span>{splitting ? t('split.splitting') : t('split.run')}</span>
            </button>
          </div>
        </div>

        <div className="panel overflow-hidden">
          <div className="px-3.5 py-2.5 border-b border-[var(--border)] flex items-center justify-between gap-2 flex-wrap">
            <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('split.distTitle')}</h3>
            <div className="flex items-center gap-3">
              <label className="text-[12px] text-[var(--text-secondary)] flex items-center gap-1.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={hideEmpty}
                  onChange={(e) => setHideEmpty(e.target.checked)}
                  className="accent-[var(--accent)] cursor-pointer"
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
                  aria-label={t('dash.table.search')}
                  className="input h-[26px] pl-7 w-40 font-mono text-[12px]"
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
                <table className="w-full border-collapse text-[12.5px]">
                  <thead>
                    <tr className="bg-[var(--bg-subtle)] text-[11.5px] font-medium text-[var(--text-muted)]">
                      <th className="px-3.5 py-2 text-left">{t('split.col.class')}</th>
                      <th className="px-3.5 py-2 text-right">{t('split.col.count')}</th>
                      <th className="px-3.5 py-2 text-right">{t('split.col.train')}</th>
                      <th className="px-3.5 py-2 text-right">{t('split.col.val')}</th>
                      <th className="px-3.5 py-2 text-right">{t('split.col.test')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleRows.map((row) => renderRow(row, row.count === 0))}
                    {showCollapsibleEmpty &&
                      showEmptyExpanded &&
                      emptyRows.map((row) => renderRow(row, true))}
                  </tbody>
                  <tfoot>
                    <tr className="border-t border-[var(--border-strong)] bg-[var(--bg-subtle)] font-mono tabular-nums font-semibold text-[12px] text-[var(--text)]">
                      <td className="px-3.5 py-2 text-left">{t('split.total')}</td>
                      <td className="px-3.5 py-2 text-right">{totals.count.toLocaleString()}</td>
                      <td className="px-3.5 py-2 text-right">~{totals.train.toLocaleString()}</td>
                      <td className="px-3.5 py-2 text-right">~{totals.val.toLocaleString()}</td>
                      <td className="px-3.5 py-2 text-right">~{totals.test.toLocaleString()}</td>
                    </tr>
                  </tfoot>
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
        </div>
      </div>
    </div>
  );
}

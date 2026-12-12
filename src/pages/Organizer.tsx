import React, { useMemo, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { useDataset } from '../hooks/useDataset';
import { useOperationStatus } from '../hooks/useOperationStatus';
import { computeNames, fileStem, renderTemplate, splitExtension } from '../utils/namingTemplate';
import { useI18n } from '../i18n';
import { OperationResult, UnifiedImage } from '../types/dataset';
import { readAppSettings } from '../utils/appSettings';

const PRESETS = [
  { nameKey: 'org.preset.classIndex', template: '{class}_{index:06d}{ext}' },
  { nameKey: 'org.preset.classHash', template: '{class}_{hash}{ext}' },
  { nameKey: 'org.preset.dateIndex', template: '{date}_{index:06d}{ext}' },
  { nameKey: 'org.preset.origIndex', template: '{original}_{index:06d}{ext}' },
];

const STEP_KEYS = ['org.step.template', 'org.step.structure', 'org.step.options'];

const VARIABLE_TOKENS = [
  '{class}',
  '{index:06d}',
  '{hash}',
  '{date}',
  '{original}',
  '{ext}',
];

function findPrimaryClass(img: UnifiedImage): number {
  const counts: Record<number, number> = {};
  for (const ann of img.annotations) {
    counts[ann.category_id] = (counts[ann.category_id] || 0) + 1;
  }
  let bestId = 0;
  let bestCount = 0;
  for (const [idStr, count] of Object.entries(counts)) {
    const id = Number(idStr);
    if (count > bestCount) {
      bestCount = count;
      bestId = id;
    }
  }
  return bestId;
}

function hasUnmatchedBraces(template: string): boolean {
  let depth = 0;
  for (let i = 0; i < template.length; i += 1) {
    if (template[i] === '{') {
      if (depth > 0) return true;
      depth = 1;
    } else if (template[i] === '}') {
      if (depth === 0) return true;
      depth = 0;
    }
  }
  return depth !== 0;
}

export default function Organizer() {
  const { dataset } = useDataset();
  const { startOperation, finishOperation } = useOperationStatus();
  const { t } = useI18n();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [step, setStep] = useState(1);
  const [namingTemplate, setNamingTemplate] = useState(() => readAppSettings().organizerTemplate);
  const [createClassFolders, setCreateClassFolders] = useState(() => readAppSettings().organizerClassFolders);
  const [conflictStrategy, setConflictStrategy] = useState<'Skip' | 'Overwrite' | 'AutoRename'>('AutoRename');
  const [dryRun, setDryRun] = useState(true);
  const [organizing, setOrganizing] = useState(false);
  const [result, setResult] = useState<OperationResult | null>(null);

  const hasSyntaxError = useMemo(
    () => hasUnmatchedBraces(namingTemplate),
    [namingTemplate]
  );

  const hasCollisionWarning = useMemo(() => {
    if (!dataset || dataset.images.length <= 1) return false;
    return (
      !namingTemplate.includes('{index') &&
      !namingTemplate.includes('{hash') &&
      !namingTemplate.includes('{original')
    );
  }, [dataset, namingTemplate]);

  const preview = useMemo(() => {
    if (!dataset) return [];
    const samples = dataset.images.slice(0, 8);
    const classCounters: Record<number, number> = {};
    const today = new Date().toISOString().split('T')[0].replace(/-/g, '');
    return samples.map((img) => {
      const primaryClass = findPrimaryClass(img);
      const cat = dataset.categories.find((c) => c.id === primaryClass);
      const className = cat?.name || `class_${primaryClass}`;
      const counter = (classCounters[primaryClass] = (classCounters[primaryClass] || 0) + 1);
      const ext = splitExtension(img.file_name) || '';
      const rendered = renderTemplate(namingTemplate, {
        class: className,
        index: counter,
        hash: 'abc123ef',
        date: today,
        original: fileStem(img.file_name),
        ext: ext ? `.${ext}` : '',
      });
      const names = computeNames(rendered, ext);
      return {
        old: img.file_name,
        new: createClassFolders ? `${className}/${names.imageName}` : names.imageName,
      };
    });
  }, [createClassFolders, dataset, namingTemplate]);

  const insertVariable = (token: string) => {
    const el = inputRef.current;
    const start = el?.selectionStart ?? namingTemplate.length;
    const end = el?.selectionEnd ?? start;
    const next = namingTemplate.slice(0, start) + token + namingTemplate.slice(end);
    setNamingTemplate(next);
    requestAnimationFrame(() => {
      if (inputRef.current) {
        inputRef.current.focus();
        const pos = start + token.length;
        inputRef.current.setSelectionRange(pos, pos);
      }
    });
  };

  const handleOrganize = async () => {
    if (!dataset || hasSyntaxError) return;
    setOrganizing(true);
    setResult(null);
    startOperation(dryRun ? t('org.previewChanges') : t('org.applyChanges'), {
      totalFiles: dataset.info.total_images,
    });
    try {
      const res = await invoke<OperationResult>('organize_files', {
        dataset: null,
        config: { namingTemplate, createClassFolders, conflictStrategy, dryRun },
      });
      setResult(res);
      const summary = res.outputPath ? `${res.message} (${res.outputPath})` : res.message;
      finishOperation(summary, res.success ? 'success' : 'error');
    } catch (err) {
      const msg = String(err);
      setResult({ success: false, message: msg });
      finishOperation(msg, 'error');
    } finally {
      setOrganizing(false);
    }
  };

  if (!dataset) {
    return (
      <div className="p-4 max-w-[1320px]">
        <div className="panel p-8 text-center text-[13px] text-[var(--text-muted)]">
          {t('org.noDataset')}
        </div>
      </div>
    );
  }

  const folderTreePreview = createClassFolders
    ? [
        'images/',
        '├── class_a/',
        '│   ├── sample_000001.jpg',
        '│   └── sample_000002.jpg',
        '└── class_b/',
        'labels/',
        '├── class_a/',
        '│   └── sample_000001.txt',
        '└── class_b/',
      ].join('\n')
    : [
        'images/',
        '├── class_a_000001.jpg',
        '└── class_b_000002.jpg',
        'labels/',
        '├── class_a_000001.txt',
        '└── class_b_000002.txt',
      ].join('\n');

  return (
    <div className="p-4 max-w-[1320px] space-y-3">
      <div className="panel h-[38px] px-3 flex items-center gap-1.5 overflow-x-auto">
        {STEP_KEYS.map((key, idx) => {
          const s = idx + 1;
          const isActive = step === s;
          const isCompleted = step > s;
          const blocked = hasSyntaxError && s > 1;
          return (
            <React.Fragment key={key}>
              <button
                type="button"
                disabled={blocked}
                onClick={() => setStep(s)}
                className={`relative h-[28px] px-2.5 rounded-[4px] flex items-center gap-1.5 text-[12.5px] transition-colors whitespace-nowrap disabled:opacity-50 disabled:pointer-events-none ${
                  isActive
                    ? 'bg-[var(--surface-hover)] text-[var(--text)] font-semibold'
                    : isCompleted
                    ? 'text-[var(--text-secondary)] hover:bg-[var(--surface-hover)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                }`}
              >
                {isCompleted ? (
                  <Check size={13} strokeWidth={1.75} className="text-[var(--success)]" />
                ) : (
                  <span className="font-mono text-[11.5px]">{s}</span>
                )}
                <span>{t(key)}</span>
                {isActive && (
                  <span className="absolute left-2 right-2 bottom-0 h-[2px] bg-[var(--accent)]" />
                )}
              </button>
              {s < 3 && (
                <ChevronRight
                  size={13}
                  strokeWidth={1.75}
                  className="text-[var(--text-muted)] shrink-0"
                />
              )}
            </React.Fragment>
          );
        })}
      </div>

      <div className="grid lg:grid-cols-[1.2fr_1fr] gap-4 items-start">
        <div className="panel flex flex-col overflow-hidden">
          <div className="p-3.5 space-y-4">
            {step === 1 && (
              <>
                <div className="space-y-2">
                  <div className="text-[12px] font-medium text-[var(--text-secondary)]">
                    {t('org.presets')}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {PRESETS.map((p) => {
                      const active = namingTemplate === p.template;
                      return (
                        <button
                          key={p.nameKey}
                          type="button"
                          onClick={() => setNamingTemplate(p.template)}
                          className={`h-[28px] px-2.5 rounded-[4px] border text-[12px] transition-colors ${
                            active
                              ? 'bg-[var(--surface-active)] border-[var(--accent)] text-[var(--text)] font-medium'
                              : 'bg-[var(--bg-subtle)] border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text)]'
                          }`}
                        >
                          {t(p.nameKey)}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-1.5">
                  <label
                    htmlFor="org-custom"
                    className="block text-[12px] font-medium text-[var(--text-secondary)]"
                  >
                    {t('org.customTemplate')}
                  </label>
                  <input
                    ref={inputRef}
                    id="org-custom"
                    type="text"
                    value={namingTemplate}
                    onChange={(e) => setNamingTemplate(e.target.value)}
                    className="input w-full font-mono text-[12.5px]"
                    placeholder="{class}_{index:06d}{ext}"
                  />
                  <div className="pt-1 flex flex-wrap items-center gap-1.5">
                    <span className="text-[11.5px] text-[var(--text-muted)]">
                      {t('org.variablesHint')}
                    </span>
                    {VARIABLE_TOKENS.map((token) => (
                      <button
                        key={token}
                        type="button"
                        onClick={() => insertVariable(token)}
                        className="px-1.5 py-0.5 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] hover:border-[var(--accent)] hover:text-[var(--text)] font-mono text-[11.5px] text-[var(--text-secondary)] transition-colors"
                      >
                        {token}
                      </button>
                    ))}
                  </div>
                </div>
              </>
            )}

            {step === 2 && (
              <>
                <label className="flex items-start gap-2.5 cursor-pointer p-2.5 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)]">
                  <input
                    type="checkbox"
                    checked={createClassFolders}
                    onChange={(e) => setCreateClassFolders(e.target.checked)}
                    className="mt-0.5 accent-[var(--accent)] shrink-0"
                  />
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[var(--text)]">
                      {t('org.classFolders')}
                    </div>
                    <div className="text-[12px] text-[var(--text-secondary)] mt-0.5 break-words">
                      {t('org.classFoldersDesc')}
                    </div>
                  </div>
                </label>

                <div className="space-y-1.5">
                  <div className="text-[12px] font-medium text-[var(--text-secondary)]">
                    {t('org.treePreview')}
                  </div>
                  <pre className="p-3 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] font-mono text-[12px] text-[var(--text-secondary)] overflow-x-auto leading-relaxed">
                    {folderTreePreview}
                  </pre>
                </div>
              </>
            )}

            {step === 3 && (
              <>
                <div className="space-y-1.5">
                  <label
                    htmlFor="org-conflict"
                    className="block text-[12px] font-medium text-[var(--text-secondary)]"
                  >
                    {t('org.conflict')}
                  </label>
                  <select
                    id="org-conflict"
                    value={conflictStrategy}
                    onChange={(e) =>
                      setConflictStrategy(e.target.value as 'Skip' | 'Overwrite' | 'AutoRename')
                    }
                    className="input w-full max-w-xs"
                  >
                    <option value="Skip">{t('org.conflict.skip')}</option>
                    <option value="Overwrite">{t('org.conflict.overwrite')}</option>
                    <option value="AutoRename">{t('org.conflict.autoRename')}</option>
                  </select>
                </div>

                <label className="flex items-center gap-2.5 cursor-pointer p-2.5 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)]">
                  <input
                    type="checkbox"
                    checked={dryRun}
                    onChange={(e) => setDryRun(e.target.checked)}
                    className="accent-[var(--accent)] shrink-0"
                  />
                  <span className="text-[12.5px] text-[var(--text)] break-words">
                    {t('org.dryRun')}
                  </span>
                </label>
              </>
            )}
          </div>

          <div className="px-3.5 py-2.5 border-t border-[var(--border)] bg-[var(--bg-subtle)] flex items-center justify-between gap-2">
            {step > 1 ? (
              <button
                type="button"
                onClick={() => setStep(step - 1)}
                className="btn-secondary"
              >
                <ChevronLeft size={13.5} strokeWidth={1.75} />
                <span>{t('org.back')}</span>
              </button>
            ) : (
              <div />
            )}

            {step < 3 ? (
              <button
                type="button"
                onClick={() => setStep(step + 1)}
                disabled={hasSyntaxError}
                className="btn-primary"
              >
                <span>{t('org.next')}</span>
                <ChevronRight size={13.5} strokeWidth={1.75} />
              </button>
            ) : (
              <button
                type="button"
                onClick={handleOrganize}
                disabled={organizing || hasSyntaxError}
                className="btn-primary"
              >
                {organizing
                  ? t('org.organizing')
                  : dryRun
                  ? t('org.previewChanges')
                  : t('org.applyChanges')}
              </button>
            )}
          </div>
        </div>

        <div className="panel overflow-hidden">
          <div className="panel-head">
            <span className="text-[13px] font-semibold text-[var(--text)]">
              {t('org.livePreview')}
            </span>
            <span className="chip">{preview.length}</span>
          </div>

          {hasSyntaxError && (
            <div className="mx-3.5 mt-3 result-fail text-[12px] flex items-center gap-2">
              <AlertCircle size={14} strokeWidth={1.75} className="shrink-0" />
              <span>{t('org.templateSyntaxError')}</span>
            </div>
          )}

          {!hasSyntaxError && hasCollisionWarning && (
            <div className="mx-3.5 mt-3 px-3 py-2 rounded-[4px] bg-[var(--warning-bg)] border border-[var(--warning-border)] text-[12px] text-[var(--warning)] flex items-start gap-2">
              <AlertTriangle size={14} strokeWidth={1.75} className="shrink-0 mt-0.5" />
              <span>{t('org.templateCollisionWarn')}</span>
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full text-[12px] table-auto">
              <thead>
                <tr className="text-left text-[11.5px] text-[var(--text-muted)] bg-[var(--bg-subtle)] border-b border-[var(--border)]">
                  <th className="px-3 py-2 font-medium">{t('org.original')}</th>
                  <th className="w-6 px-1 py-2" />
                  <th className="px-3 py-2 font-medium">{t('org.newName')}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {preview.map((p, i) => (
                  <tr key={i} className="hover:bg-[var(--surface-hover)]">
                    <td className="px-3 py-2 font-mono text-[var(--text-secondary)] break-all">
                      {p.old}
                    </td>
                    <td className="px-1 py-2 text-[var(--text-muted)]">
                      <ArrowRight size={12} strokeWidth={1.75} />
                    </td>
                    <td className="px-3 py-2 font-mono text-[var(--accent-text-soft)] break-all">
                      {p.new}
                    </td>
                  </tr>
                ))}
                {preview.length === 0 && (
                  <tr>
                    <td
                      colSpan={3}
                      className="px-3 py-6 text-center text-[var(--text-muted)] font-mono"
                    >
                      —
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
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

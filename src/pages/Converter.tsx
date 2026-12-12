import { useMemo, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import {
  ArrowLeftRight,
  ArrowRight,
  Database,
  FileCode2,
  FileJson,
  FolderOpen,
  FileArchive,
  FolderTree,
  Info,
  Layers,
  Tags,
} from 'lucide-react';
import { useDataset } from '../hooks/useDataset';
import { useWorkspace } from '../hooks/useWorkspace';
import { useOperationStatus } from '../hooks/useOperationStatus';
import { DetectedFormat, OperationResult } from '../types/dataset';
import { useI18n } from '../i18n';
import { readAppSettings } from '../utils/appSettings';

type TargetFormatValue = 'YOLO' | 'COCO' | 'VOC' | 'LabelStudio' | 'TFRecord' | 'HuggingFace';

interface FormatOption {
  value: TargetFormatValue;
  label: string;
  descKey: string;
  noteKey: string;
  writeOnly?: boolean;
  icon: typeof FolderTree;
}

const FORMATS: FormatOption[] = [
  {
    value: 'YOLO',
    label: 'YOLO',
    descKey: 'conv.fmt.yolo',
    noteKey: 'conv.note.yolo',
    icon: FolderTree,
  },
  {
    value: 'COCO',
    label: 'COCO JSON',
    descKey: 'conv.fmt.coco',
    noteKey: 'conv.note.coco',
    icon: FileJson,
  },
  {
    value: 'VOC',
    label: 'Pascal VOC',
    descKey: 'conv.fmt.voc',
    noteKey: 'conv.note.voc',
    icon: FileCode2,
  },
  {
    value: 'LabelStudio',
    label: 'Label Studio',
    descKey: 'conv.fmt.ls',
    noteKey: 'conv.note.ls',
    icon: Tags,
  },
  {
    value: 'TFRecord',
    label: 'TFRecord',
    descKey: 'conv.fmt.tfrecord',
    noteKey: 'conv.note.tfrecord',
    icon: Database,
  },
  {
    value: 'HuggingFace',
    label: 'Hugging Face (Parquet)',
    descKey: 'conv.fmt.hf',
    noteKey: 'conv.note.hf',
    icon: Layers,
  },
];

function buildOutputTree(target: TargetFormatValue, filesLabel: string): string {
  switch (target) {
    case 'YOLO':
      return [
        'output/',
        '├── classes.txt',
        '├── images/',
        `│   └── *.jpg  ${filesLabel}`,
        '└── labels/',
        `    └── *.txt  ${filesLabel}`,
      ].join('\n');
    case 'COCO':
      return [
        'output/',
        '├── annotations/',
        '│   └── instances.json',
        '└── images/',
        `    └── *.jpg  ${filesLabel}`,
      ].join('\n');
    case 'VOC':
      return [
        'output/',
        '├── Annotations/',
        `│   └── *.xml  ${filesLabel}`,
        '└── JPEGImages/',
        `    └── *.jpg  ${filesLabel}`,
      ].join('\n');
    case 'LabelStudio':
      return [
        'output/',
        `└── label_studio_*.json  ${filesLabel}`,
      ].join('\n');
    case 'TFRecord':
      return [
        'output/',
        '├── label_map.pbtxt',
        `└── dataset.tfrecord  ${filesLabel}`,
      ].join('\n');
    case 'HuggingFace':
      return [
        'output/',
        '├── dataset_info.json',
        '└── data/',
        `    └── train-00000-of-00001.parquet  ${filesLabel}`,
      ].join('\n');
  }
}

export default function Converter() {
  const { dataset } = useDataset();
  const { currentWorkspace } = useWorkspace();
  const { startOperation, finishOperation } = useOperationStatus();
  const { t } = useI18n();
  const [targetFormat, setTargetFormat] = useState<TargetFormatValue>('COCO');
  const [outputDir, setOutputDir] = useState(() => readAppSettings().defaultExportDir);
  const [exportZip, setExportZip] = useState(false);
  const [converting, setConverting] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [isError, setIsError] = useState(false);

  const selectedFormat = useMemo(
    () => FORMATS.find((f) => f.value === targetFormat) ?? FORMATS[1],
    [targetFormat]
  );

  const sourceFormat = useMemo(() => {
    if (dataset?.images[0]?.source_format?.type) {
      return dataset.images[0].source_format.type;
    }
    if (currentWorkspace?.detected_format?.type && currentWorkspace.detected_format.type !== 'Unknown') {
      return currentWorkspace.detected_format.type;
    }
    return t('conv.unknown');
  }, [currentWorkspace, dataset, t]);

  const handleBrowse = async () => {
    const dir = await open({ directory: true, title: t('conv.selectOutputTitle') });
    if (dir && typeof dir === 'string') {
      setOutputDir(dir);
    }
  };

  const handleConvert = async () => {
    if (!dataset || !outputDir) return;
    setConverting(true);
    setResult(null);
    startOperation(`${t('conv.convert')} (${selectedFormat.label})`, {
      totalFiles: dataset.info.total_images,
    });
    try {
      const target = { type: targetFormat } as DetectedFormat;
      const res = await invoke<OperationResult>('convert_format', {
        source: null,
        targetFormat: target,
        options: { outputDir, exportZip },
      });
      if (res.success === false) {
        const msg = t('conv.error', { error: res.message });
        setResult(msg);
        setIsError(true);
        finishOperation(msg, 'error');
      } else {
        const msg = t('conv.success', {
          path: res.outputPath ?? outputDir,
          count: res.affectedFiles ?? 0,
        });
        setResult(msg);
        setIsError(false);
        finishOperation(msg, 'success');
      }
    } catch (err) {
      const msg = t('conv.error', { error: String(err) });
      setResult(msg);
      setIsError(true);
      finishOperation(msg, 'error');
    } finally {
      setConverting(false);
    }
  };

  if (!dataset) {
    return (
      <div className="p-4 max-w-[1320px]">
        <div className="panel p-8 text-center text-[13px] text-[var(--text-muted)]">
          {t('conv.noDataset')}
        </div>
      </div>
    );
  }

  const filesCountText = t('conv.filesCount', {
    count: dataset.info.total_images.toLocaleString(),
  });
  const outputTree = buildOutputTree(targetFormat, filesCountText);

  return (
    <div className="p-4 max-w-[1320px] space-y-4">
      <div className="grid lg:grid-cols-[1.35fr_1fr] gap-4 items-start">
        <div className="panel flex flex-col overflow-hidden">
          <div className="px-3.5 py-2.5 border-b border-[var(--border)] flex items-center justify-between gap-2 flex-wrap">
            <span className="text-[12px] text-[var(--text-secondary)]">
              {t('conv.detectedSource')}
            </span>
            <div className="flex items-center gap-2 font-mono text-[12px] tabular-nums">
              <span className="chip text-[var(--text)] font-semibold">{sourceFormat}</span>
              <span className="text-[var(--text-secondary)]">
                {dataset.info.total_images.toLocaleString()} {t('status.imagesShort')},{' '}
                {dataset.info.total_annotations.toLocaleString()} {t('status.annotationsShort')}
              </span>
            </div>
          </div>

          <div className="p-3.5 space-y-2.5">
            <div className="text-[12px] font-medium text-[var(--text-secondary)]">
              {t('conv.targetFormat')}
            </div>
            <div className="grid sm:grid-cols-2 gap-2">
              {FORMATS.map((fmt) => {
                const Icon = fmt.icon;
                const active = targetFormat === fmt.value;
                return (
                  <button
                    key={fmt.value}
                    type="button"
                    onClick={() => setTargetFormat(fmt.value)}
                    className={`rounded-[4px] p-2.5 border text-left transition-colors flex items-start gap-2.5 ${
                      active
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                        : 'border-[var(--border)] bg-[var(--bg-subtle)] hover:bg-[var(--surface-hover)]'
                    }`}
                  >
                    <Icon
                      size={15}
                      strokeWidth={1.75}
                      className={`shrink-0 mt-0.5 ${
                        active ? 'text-[var(--accent)]' : 'text-[var(--text-muted)]'
                      }`}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="text-[13px] font-medium text-[var(--text)]">
                          {fmt.label}
                        </span>
                        {fmt.writeOnly && (
                          <span className="chip text-[10.5px] px-1 py-0">
                            {t('conv.writeOnly')}
                          </span>
                        )}
                      </div>
                      <div className="text-[11.5px] font-mono text-[var(--text-muted)] mt-0.5 break-words">
                        {t(fmt.descKey)}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="px-3.5 pb-3.5 space-y-1.5">
            <label
              htmlFor="conv-output"
              className="block text-[12px] font-medium text-[var(--text-secondary)]"
            >
              {t('conv.outputDir')}
            </label>
            <div className="flex items-center gap-2">
              <input
                id="conv-output"
                type="text"
                value={outputDir}
                onChange={(e) => setOutputDir(e.target.value)}
                placeholder={t('conv.selectOutput')}
                className="input flex-1 min-w-0 font-mono text-[12px]"
              />
              <button
                type="button"
                onClick={handleBrowse}
                className="btn-secondary"
              >
                <FolderOpen size={13.5} strokeWidth={1.75} />
                <span>{t('conv.browse')}</span>
              </button>
            </div>
          </div>

          <div className="px-3.5 pb-3">
            <label className="flex items-center gap-2 text-[12px] text-[var(--text-secondary)] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={exportZip}
                onChange={(e) => setExportZip(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <FileArchive size={13.5} strokeWidth={1.75} className="text-[var(--text-muted)]" />
              <span className="font-medium text-[var(--text)]">{t('conv.exportZip')}</span>
              <span className="text-[11.5px] text-[var(--text-muted)]">{t('conv.exportZipDesc')}</span>
            </label>
          </div>

          <div className="px-3.5 py-2.5 border-t border-[var(--border)] bg-[var(--bg-subtle)] flex items-center justify-end gap-3">
            <button
              type="button"
              onClick={handleConvert}
              disabled={converting || !outputDir}
              className="btn-primary"
            >
              <ArrowLeftRight size={13.5} strokeWidth={1.75} />
              <span>{converting ? t('conv.converting') : t('conv.convert')}</span>
            </button>
          </div>
        </div>

        <div className="panel p-3.5 space-y-3">
          <h3 className="text-[13px] font-semibold text-[var(--text)]">
            {t('conv.previewTitle')}
          </h3>

          <div className="px-2.5 py-2 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] flex items-center gap-2 font-mono text-[12.5px]">
            <span className="text-[var(--text-secondary)]">{sourceFormat}</span>
            <ArrowRight size={13} strokeWidth={1.75} className="text-[var(--accent)] shrink-0" />
            <span className="font-semibold text-[var(--text)]">{selectedFormat.label}</span>
          </div>

          <pre className="p-3 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] font-mono text-[12px] text-[var(--text-secondary)] overflow-x-auto leading-relaxed">
            {outputTree}
          </pre>

          <div className="flex items-start gap-2 text-[12px] text-[var(--text-secondary)]">
            <Info size={14} strokeWidth={1.75} className="text-[var(--text-muted)] shrink-0 mt-0.5" />
            <span>{t(selectedFormat.noteKey)}</span>
          </div>
        </div>
      </div>

      {result && (
        <div className={`font-mono text-[12px] break-words ${isError ? 'result-fail' : 'result-ok'}`}>
          {result}
        </div>
      )}
    </div>
  );
}

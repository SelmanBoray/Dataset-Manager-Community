import { useNavigate } from 'react-router-dom';
import { FileArchive, Folder, FolderOpen, Images } from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { useShellHeader } from '../hooks/useShellHeader';
import { useI18n } from '../i18n';

const SUPPORTED_FORMATS = [
  'YOLO (Det/Seg/OBB/Pose)',
  'data.yaml',
  'Roboflow ZIP',
  'COCO',
  'Hugging Face Parquet/Arrow',
  'Pascal VOC',
  'Label Studio',
  'TFRecord',
];

export default function Home() {
  const { workspaces, setCurrentWorkspace } = useWorkspace();
  const { openDatasetFolder, openDatasetFile } = useShellHeader();
  const { t } = useI18n();
  const navigate = useNavigate();

  return (
    <div className="h-full w-full flex items-center justify-center p-6 overflow-auto">
      <div className="max-w-3xl w-full space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 max-w-3xl w-full">
          {/* Card 1 — Existing Dataset */}
          <div className="panel p-5 flex flex-col justify-between transition-colors">
            <div>
              <div className="flex items-center gap-2.5">
                <div className="h-8 w-8 rounded-[6px] bg-[var(--bg-subtle)] border border-[var(--border)] flex items-center justify-center text-[var(--accent)] shrink-0">
                  <FolderOpen size={17} strokeWidth={1.75} />
                </div>
                <h2 className="text-[14.5px] font-semibold text-[var(--text)]">
                  {t('home.existingTitle')}
                </h2>
              </div>
              <p className="mt-2.5 text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                {t('home.existingDesc')}
              </p>
              <div className="mt-4 flex flex-wrap items-center gap-2">
                <button type="button" onClick={openDatasetFolder} className="btn-primary">
                  <FolderOpen size={14} strokeWidth={1.85} />
                  <span>{t('ws.openDataset')}</span>
                  <span className="ml-1 text-[11px] font-mono opacity-75">Ctrl+O</span>
                </button>
                <button type="button" onClick={openDatasetFile} className="btn-secondary">
                  <FileArchive size={14} strokeWidth={1.75} />
                  <span>{t('ws.openFile')}</span>
                </button>
              </div>
            </div>

            <div className="mt-4 pt-3 border-t border-[var(--border)] flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
              {SUPPORTED_FORMATS.map((fmt) => (
                <span key={fmt} className="chip">
                  {fmt}
                </span>
              ))}
            </div>
          </div>

          {/* Card 2 — Start from Raw Media */}
          <div className="panel p-5 flex flex-col justify-between transition-colors">
            <div>
              <div className="flex items-center gap-2.5">
                <div className="h-8 w-8 rounded-[6px] bg-[var(--bg-subtle)] border border-[var(--border)] flex items-center justify-center text-[var(--accent)] shrink-0">
                  <Images size={17} strokeWidth={1.75} />
                </div>
                <h2 className="text-[14.5px] font-semibold text-[var(--text)]">
                  {t('home.rawTitle')}
                </h2>
              </div>
              <p className="mt-2.5 text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                {t('home.rawDesc')}
              </p>
              <div className="mt-4 flex flex-col gap-2">
                <button
                  type="button"
                  onClick={openDatasetFolder}
                  className="btn-secondary justify-start w-full"
                >
                  <Images size={14} strokeWidth={1.75} className="text-[var(--text-secondary)]" />
                  <span>{t('home.openRawFolder')}</span>
                </button>
              </div>
            </div>

            <div className="mt-4 pt-3 border-t border-[var(--border)] flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
              <span className="chip">JPG / PNG / WebP</span>
            </div>
          </div>
        </div>

        {workspaces.length > 0 && (
          <div>
            <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)] mb-1.5 px-0.5">
              {t('home.recentWorkspaces')}
            </div>
            <div className="panel divide-y divide-[var(--border)] overflow-hidden">
              {workspaces.slice(0, 5).map((ws) => (
                <button
                  key={ws.id}
                  type="button"
                  onClick={() => {
                    setCurrentWorkspace(ws);
                    navigate(ws.detected_format?.type === 'RawImages' ? '/explorer' : '/dashboard');
                  }}
                  className="w-full px-3 py-2 text-left hover:bg-[var(--surface-hover)] transition-colors flex items-center justify-between gap-3"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Folder size={14} className="text-[var(--text-muted)] shrink-0" />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-medium text-[var(--text)] truncate">
                        {ws.name}
                      </div>
                      <div className="text-[11.5px] font-mono text-[var(--text-muted)] truncate file-path">
                        {ws.path}
                      </div>
                    </div>
                  </div>
                  <span className="chip shrink-0">
                    {ws.detected_format?.type || t('home.unknown')}
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

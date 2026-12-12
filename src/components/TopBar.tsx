import { useLocation } from 'react-router-dom';
import { FileArchive, FolderOpen, RefreshCw } from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { useDataset } from '../hooks/useDataset';
import { useShellHeader } from '../hooks/useShellHeader';
import { useI18n } from '../i18n';

function resolveTitleKey(pathname: string): string {
  switch (pathname) {
    case '/dashboard':
      return 'nav.dashboard';
    case '/explorer':
      return 'nav.explorer';
    case '/converter':
      return 'conv.title';
    case '/organizer':
      return 'nav.organizer';
    case '/mixer':
      return 'mix.title';
    case '/augment':
      return 'aug.title';
    case '/splitter':
      return 'split.title';
    case '/settings':
      return 'set.title';
    default:
      return 'app.title';
  }
}

export default function TopBar() {
  const location = useLocation();
  const { currentWorkspace } = useWorkspace();
  const { loading: datasetLoading, scanWorkspace } = useDataset();
  const { headerActions, openDatasetFolder, openDatasetFile } = useShellHeader();
  const { t } = useI18n();

  const title = t(resolveTitleKey(location.pathname));

  return (
    <header className="h-[44px] shrink-0 border-b border-[var(--border)] bg-[var(--bg)] px-4 flex items-center justify-between gap-3">
      <h1 className="text-[15px] font-semibold text-[var(--text)] truncate">{title}</h1>
      <div className="flex items-center gap-2 shrink-0">
        {headerActions}
        {currentWorkspace && (
          <>
            <button
              type="button"
              onClick={() => scanWorkspace(currentWorkspace.path, { emitProgress: true })}
              title={`${t('ws.rescan')} (F5)`}
              aria-label={t('ws.rescan')}
              className="icon-btn h-[28px] w-[28px]"
            >
              <RefreshCw
                size={14}
                strokeWidth={1.75}
                className={datasetLoading ? 'animate-spin' : ''}
              />
            </button>
            <button
              type="button"
              onClick={openDatasetFile}
              title={t('ws.openFile')}
              className="btn-secondary h-[28px] px-2.5 text-[12px]"
            >
              <FileArchive size={13.5} strokeWidth={1.75} />
              <span>{t('ws.openFile')}</span>
            </button>
            <button
              type="button"
              onClick={openDatasetFolder}
              className="btn-secondary h-[28px] px-2.5 text-[12px]"
            >
              <FolderOpen size={13.5} strokeWidth={1.75} />
              <span>{t('ws.openDataset')}</span>
              <kbd className="ml-1 text-[11px] font-mono text-[var(--text-muted)]">Ctrl+O</kbd>
            </button>
          </>
        )}
      </div>
    </header>
  );
}

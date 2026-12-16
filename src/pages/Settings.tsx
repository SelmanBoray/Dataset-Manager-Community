import { useEffect, useRef, useState } from 'react';
import { getVersion } from '@tauri-apps/api/app';
import { isTauri } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { relaunch } from '@tauri-apps/plugin-process';
import { check, type DownloadEvent, type Update } from '@tauri-apps/plugin-updater';
import {
  AlertCircle,
  ArrowUpCircle,
  CheckCircle2,
  Download,
  FolderOpen,
  Monitor,
  Moon,
  RefreshCw,
  RotateCcw,
  Save,
  Sun,
  Trash2,
} from 'lucide-react';
import { useI18n, LANGUAGES, Lang } from '../i18n';
import { ThemeMode, useTheme } from '../hooks/useTheme';

type UpdateStatus =
  | 'idle'
  | 'checking'
  | 'up-to-date'
  | 'available'
  | 'downloading'
  | 'ready'
  | 'not-tauri'
  | 'not-configured'
  | 'error';

interface DownloadProgress {
  downloaded: number;
  total: number | null;
  percent: number | null;
}

function extractErrorMessage(err: unknown): string {
  if (typeof err === 'string') return err;
  if (err instanceof Error) return err.message;
  if (err && typeof err === 'object' && 'message' in err) {
    return String((err as { message: unknown }).message);
  }
  return String(err ?? 'Unknown error');
}

function isUnconfiguredPubkeyError(msg: string): boolean {
  // "not allowed" = the updater permission is withheld until a signing pubkey is configured.
  return /pubkey|public\s*key|minisign|not configured|empty.*key|not allowed|permissions associated/i.test(msg);
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  return `${mb.toFixed(1)} MB`;
}

export default function Settings() {
  const { t, lang, setLang } = useI18n();
  const { mode, setMode } = useTheme();
  const [defaultExportDir, setDefaultExportDir] = useState('');
  const [lsFromName, setLsFromName] = useState('label');
  const [lsToName, setLsToName] = useState('image');
  const [organizerTemplate, setOrganizerTemplate] = useState('{class}_{index:06d}{ext}');
  const [organizerClassFolders, setOrganizerClassFolders] = useState(true);
  const [augmentSeed, setAugmentSeed] = useState(42);
  const [saved, setSaved] = useState(false);

  const [appVersion, setAppVersion] = useState('0.1.0');
  const [updateStatus, setUpdateStatus] = useState<UpdateStatus>('idle');
  const [availableUpdate, setAvailableUpdate] = useState<Update | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [updateError, setUpdateError] = useState('');
  const updateRef = useRef<Update | null>(null);

  useEffect(() => {
    let active = true;
    if (isTauri()) {
      getVersion()
        .then((ver) => {
          if (active && ver) setAppVersion(ver);
        })
        .catch(() => {
          if (active) setAppVersion('0.1.0');
        });
    }
    return () => {
      active = false;
      if (updateRef.current) {
        void updateRef.current.close().catch(() => {});
        updateRef.current = null;
      }
    };
  }, []);

  const handleCheckForUpdates = async () => {
    if (!isTauri()) {
      setUpdateStatus('not-tauri');
      setUpdateError('');
      return;
    }

    if (updateRef.current) {
      void updateRef.current.close().catch(() => {});
      updateRef.current = null;
    }

    setAvailableUpdate(null);
    setUpdateError('');
    setDownloadProgress(null);
    setUpdateStatus('checking');

    try {
      const update = await check();
      if (update) {
        updateRef.current = update;
        setAvailableUpdate(update);
        setUpdateStatus('available');
      } else {
        setUpdateStatus('up-to-date');
      }
    } catch (err) {
      const msg = extractErrorMessage(err);
      if (isUnconfiguredPubkeyError(msg)) {
        setUpdateStatus('not-configured');
      } else {
        setUpdateError(msg);
        setUpdateStatus('error');
      }
    }
  };

  const handleDownloadAndInstall = async () => {
    if (!availableUpdate) return;
    setUpdateError('');
    setUpdateStatus('downloading');
    let downloaded = 0;
    let total = 0;
    setDownloadProgress({ downloaded: 0, total: null, percent: null });

    try {
      await availableUpdate.downloadAndInstall((event: DownloadEvent) => {
        if (event.event === 'Started') {
          total = event.data.contentLength ?? 0;
          setDownloadProgress({
            downloaded: 0,
            total: total > 0 ? total : null,
            percent: total > 0 ? 0 : null,
          });
        } else if (event.event === 'Progress') {
          downloaded += event.data.chunkLength;
          setDownloadProgress({
            downloaded,
            total: total > 0 ? total : null,
            percent: total > 0 ? Math.min(100, Math.round((downloaded / total) * 100)) : null,
          });
        } else if (event.event === 'Finished') {
          setDownloadProgress({
            downloaded,
            total: total > 0 ? total : downloaded || null,
            percent: 100,
          });
        }
      });
      updateRef.current = null;
      setUpdateStatus('ready');
    } catch (err) {
      const msg = extractErrorMessage(err);
      if (isUnconfiguredPubkeyError(msg)) {
        setUpdateStatus('not-configured');
      } else {
        setUpdateError(msg);
        setUpdateStatus('error');
      }
    }
  };

  const handleRelaunch = async () => {
    if (!isTauri()) {
      setUpdateStatus('not-tauri');
      return;
    }
    try {
      await relaunch();
    } catch (err) {
      setUpdateError(extractErrorMessage(err));
      setUpdateStatus('error');
    }
  };

  useEffect(() => {
    try {
      const stored = localStorage.getItem('dataset-manager-settings');
      if (stored) {
        const settings = JSON.parse(stored);
        setDefaultExportDir(settings.defaultExportDir || '');
        setLsFromName(settings.lsFromName || 'label');
        setLsToName(settings.lsToName || 'image');
        setOrganizerTemplate(settings.organizerTemplate || '{class}_{index:06d}{ext}');
        setOrganizerClassFolders(settings.organizerClassFolders ?? true);
        setAugmentSeed(settings.augmentSeed ?? 42);
      }
    } catch (e) {
      console.error('Failed to load settings:', e);
    }
  }, []);

  const saveSettings = () => {
    const settings = {
      theme: mode,
      language: lang,
      defaultExportDir,
      lsFromName,
      lsToName,
      organizerTemplate,
      organizerClassFolders,
      augmentSeed,
    };
    localStorage.setItem('dataset-manager-settings', JSON.stringify(settings));
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const clearLocalData = () => {
    localStorage.removeItem('dataset-manager-workspaces');
    localStorage.removeItem('dataset-manager-settings');
    localStorage.removeItem('dataset-manager-language');
    localStorage.removeItem('dataset-manager-sidebar-collapsed');
    window.location.reload();
  };

  const themeOptions: { value: ThemeMode; labelKey: string; icon: typeof Monitor }[] = [
    { value: 'system', labelKey: 'set.theme.system', icon: Monitor },
    { value: 'light', labelKey: 'set.theme.light', icon: Sun },
    { value: 'dark', labelKey: 'set.theme.dark', icon: Moon },
  ];

  return (
    <div className="p-4 max-w-[780px] space-y-4">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-[15px] font-semibold text-[var(--text)]">{t('set.title')}</h2>
        {saved && <div className="result-ok py-1 px-2.5 text-[12px]">{t('set.saved')}</div>}
      </div>

      <section className="panel p-4 space-y-4">
        <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('set.appearance')}</h3>
        <div className="grid sm:grid-cols-2 gap-4 items-start">
          <div className="space-y-1.5">
            <label className="block text-[12px] font-medium text-[var(--text-secondary)]">
              {t('set.theme')}
            </label>
            <div className="rounded-[4px] p-0.5 bg-[var(--bg-subtle)] border border-[var(--border)] inline-flex items-center gap-0.5">
              {themeOptions.map((opt) => {
                const Icon = opt.icon;
                const active = opt.value === mode;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setMode(opt.value)}
                    aria-pressed={active}
                    className={`h-[26px] px-2.5 rounded-[3px] text-[12px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap transition-colors ${
                      active
                        ? 'bg-[var(--surface-active)] text-[var(--text)]'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text)]'
                    }`}
                  >
                    <Icon size={14} strokeWidth={1.75} />
                    <span>{t(opt.labelKey)}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="lang-select"
              className="block text-[12px] font-medium text-[var(--text-secondary)]"
            >
              {t('set.language')}
            </label>
            <select
              id="lang-select"
              value={lang}
              onChange={(e) => setLang(e.target.value as Lang)}
              className="input w-full h-[30px] text-[12.5px]"
            >
              {LANGUAGES.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      <section className="panel p-4 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 min-w-0">
            <RefreshCw
              size={14}
              strokeWidth={1.75}
              className={`text-[var(--text-secondary)] shrink-0 ${
                updateStatus === 'checking' ? 'animate-spin' : ''
              }`}
            />
            <h3 className="text-[13px] font-semibold text-[var(--text)] truncate">
              {t('settings.updates.title')}
            </h3>
          </div>
          <span className="chip font-mono">v{appVersion}</span>
        </div>

        <div className="divide-y divide-[var(--border)] border border-[var(--border)] rounded-[4px] bg-[var(--bg-subtle)] text-[12px]">
          <div className="px-3 py-2 flex items-center justify-between gap-3">
            <span className="text-[var(--text-secondary)] shrink-0">
              {t('settings.updates.currentVersion')}
            </span>
            <span className="font-mono text-[var(--text)]">v{appVersion}</span>
          </div>
        </div>

        {updateStatus === 'up-to-date' && (
          <div className="result-ok flex items-center gap-2 text-[12px]">
            <CheckCircle2 size={14} strokeWidth={1.75} className="shrink-0" />
            <span>{t('settings.updates.upToDate', { version: appVersion })}</span>
          </div>
        )}

        {(updateStatus === 'available' || updateStatus === 'downloading') && availableUpdate && (
          <div className="p-3 rounded-[4px] border border-[var(--accent-soft-border)] bg-[var(--accent-soft)] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <ArrowUpCircle size={14} strokeWidth={1.75} className="text-[var(--accent-text-soft)] shrink-0" />
                <span className="text-[12.5px] font-semibold text-[var(--text)] truncate">
                  {t('settings.updates.available', { version: availableUpdate.version })}
                </span>
              </div>
              <span className="chip font-mono">v{availableUpdate.version}</span>
            </div>

            {availableUpdate.body && (
              <div className="space-y-1">
                <p className="text-[11.5px] font-medium text-[var(--text-secondary)]">
                  {t('settings.updates.releaseNotes')}
                </p>
                <p className="text-[12px] text-[var(--text-secondary)] whitespace-pre-wrap break-words selectable">
                  {availableUpdate.body}
                </p>
              </div>
            )}

            {updateStatus === 'downloading' && downloadProgress && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2 text-[11.5px] text-[var(--text-secondary)]">
                  <span>
                    {downloadProgress.percent !== null
                      ? t('settings.updates.downloadingPct', { percent: downloadProgress.percent })
                      : t('settings.updates.downloading')}
                  </span>
                  <span className="font-mono tabular-nums">
                    {downloadProgress.total !== null
                      ? `${formatBytes(downloadProgress.downloaded)} / ${formatBytes(downloadProgress.total)}`
                      : formatBytes(downloadProgress.downloaded)}
                  </span>
                </div>
                <div className="w-full h-1.5 rounded-[4px] bg-[var(--bg-subtle)] border border-[var(--border)] overflow-hidden">
                  <div
                    className="h-full bg-[var(--accent)] transition-all duration-150"
                    style={{
                      width: `${downloadProgress.percent !== null ? downloadProgress.percent : 100}%`,
                      opacity: downloadProgress.percent !== null ? 1 : 0.6,
                    }}
                  />
                </div>
              </div>
            )}

            {updateStatus === 'available' && (
              <div>
                <button
                  type="button"
                  onClick={handleDownloadAndInstall}
                  className="btn-primary"
                >
                  <Download size={14} strokeWidth={1.75} />
                  <span>{t('settings.updates.downloadInstall')}</span>
                </button>
              </div>
            )}
          </div>
        )}

        {updateStatus === 'ready' && (
          <div className="result-ok space-y-2.5">
            <div className="flex items-center gap-2 text-[12px]">
              <CheckCircle2 size={14} strokeWidth={1.75} className="shrink-0" />
              <span>{t('settings.updates.ready')}</span>
            </div>
            <div>
              <button type="button" onClick={handleRelaunch} className="btn-primary">
                <RotateCcw size={14} strokeWidth={1.75} />
                <span>{t('settings.updates.restart')}</span>
              </button>
            </div>
          </div>
        )}

        {(updateStatus === 'not-tauri' || updateStatus === 'not-configured') && (
          <div className="px-3 py-2 border-l-2 rounded-[4px] text-[12px] bg-[var(--warning-bg)] border-[var(--warning)] text-[var(--text)] flex items-center gap-2">
            <AlertCircle size={14} strokeWidth={1.75} className="text-[var(--warning)] shrink-0" />
            <span>
              {updateStatus === 'not-tauri'
                ? t('settings.updates.notTauri')
                : t('settings.updates.notConfigured')}
            </span>
          </div>
        )}

        {updateStatus === 'error' && (
          <div className="result-fail flex items-center gap-2 text-[12px]">
            <AlertCircle size={14} strokeWidth={1.75} className="shrink-0" />
            <span className="break-words">{t('settings.updates.error', { message: updateError })}</span>
          </div>
        )}

        <div>
          <button
            type="button"
            onClick={handleCheckForUpdates}
            disabled={updateStatus === 'checking' || updateStatus === 'downloading'}
            className="btn-secondary"
          >
            <RefreshCw
              size={14}
              strokeWidth={1.75}
              className={updateStatus === 'checking' ? 'animate-spin' : ''}
            />
            <span>
              {updateStatus === 'checking'
                ? t('settings.updates.checking')
                : t('settings.updates.check')}
            </span>
          </button>
        </div>
      </section>

      <section className="panel p-4 space-y-4">
        <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('set.defaultPaths')}</h3>
        <div className="space-y-1.5">
          <label
            htmlFor="set-export-dir"
            className="block text-[12px] font-medium text-[var(--text-secondary)]"
          >
            {t('set.defaultExportDir')}
          </label>
          <div className="flex items-center gap-2">
            <input
              id="set-export-dir"
              type="text"
              value={defaultExportDir}
              onChange={(e) => setDefaultExportDir(e.target.value)}
              placeholder={t('set.exportPlaceholder')}
              className="input flex-1 min-w-0 font-mono text-[12.5px]"
            />
            <button
              type="button"
              onClick={async () => {
                const dir = await open({ directory: true, title: t('set.selectExportTitle') });
                if (dir && typeof dir === 'string') setDefaultExportDir(dir);
              }}
              className="btn-secondary"
            >
              <FolderOpen size={14} strokeWidth={1.75} />
              <span>{t('set.browse')}</span>
            </button>
          </div>
        </div>
      </section>

      <section className="panel p-4 space-y-4">
        <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('set.lsDefaults')}</h3>
        <div className="grid sm:grid-cols-2 gap-4">
          <div className="space-y-1.5">
            <label
              htmlFor="ls-from"
              className="block text-[12px] font-medium text-[var(--text-secondary)]"
            >
              {t('set.fromName')}
            </label>
            <input
              id="ls-from"
              type="text"
              value={lsFromName}
              onChange={(e) => setLsFromName(e.target.value)}
              className="input w-full font-mono text-[12.5px]"
            />
          </div>
          <div className="space-y-1.5">
            <label
              htmlFor="ls-to"
              className="block text-[12px] font-medium text-[var(--text-secondary)]"
            >
              {t('set.toName')}
            </label>
            <input
              id="ls-to"
              type="text"
              value={lsToName}
              onChange={(e) => setLsToName(e.target.value)}
              className="input w-full font-mono text-[12.5px]"
            />
          </div>
        </div>
      </section>

      <section className="panel p-4 space-y-4">
        <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('set.organizerDefaults')}</h3>
        <div className="space-y-1.5">
          <label
            htmlFor="org-template"
            className="block text-[12px] font-medium text-[var(--text-secondary)]"
          >
            {t('set.namingTemplate')}
          </label>
          <input
            id="org-template"
            type="text"
            value={organizerTemplate}
            onChange={(e) => setOrganizerTemplate(e.target.value)}
            className="input w-full font-mono text-[12.5px]"
          />
          <p className="text-[11.5px] font-mono text-[var(--text-muted)]">{t('org.variables')}</p>
        </div>
        <label className="flex items-center gap-2 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={organizerClassFolders}
            onChange={(e) => setOrganizerClassFolders(e.target.checked)}
            className="accent-[var(--accent)] cursor-pointer"
          />
          <span className="text-[12.5px] text-[var(--text)]">{t('set.classFolders')}</span>
        </label>
      </section>

      <section className="panel p-4 space-y-4">
        <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('set.augDefaults')}</h3>
        <div className="space-y-1.5">
          <label
            htmlFor="aug-seed"
            className="block text-[12px] font-medium text-[var(--text-secondary)]"
          >
            {t('set.defaultSeed')}
          </label>
          <input
            id="aug-seed"
            type="number"
            min={0}
            value={augmentSeed}
            onChange={(e) => {
              const v = parseInt(e.target.value, 10);
              setAugmentSeed(Number.isFinite(v) && v >= 0 ? v : 42);
            }}
            className="input w-28 font-mono tabular-nums text-[12.5px]"
          />
        </div>
      </section>

      <section className="panel p-4 space-y-3">
        <h3 className="text-[13px] font-semibold text-[var(--text)]">{t('set.dataMgmt')}</h3>
        <div>
          <button type="button" onClick={clearLocalData} className="btn-danger">
            <Trash2 size={14} strokeWidth={1.75} />
            <span>{t('set.clearData')}</span>
          </button>
        </div>
      </section>

      <div className="flex items-center justify-end">
        <button type="button" onClick={saveSettings} className="btn-primary">
          <Save size={13.5} strokeWidth={1.75} />
          <span>{t('set.save')}</span>
        </button>
      </div>

      <p className="text-[11.5px] font-mono text-[var(--text-muted)]">
        Dataset Manager v{appVersion} · {t('set.aboutBuilt')} · {t('set.aboutSupport')}
      </p>
    </div>
  );
}

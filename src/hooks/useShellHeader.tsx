import { createContext, useCallback, useContext, useEffect, useMemo, useState, ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { buildWorkspaceInfo, useWorkspace } from './useWorkspace';
import { useI18n } from '../i18n';
import { useOperationStatus } from './useOperationStatus';
import { DetectedFormat, PrepareWorkspaceResult } from '../types/dataset';

interface ShellHeaderContextValue {
  headerActions: ReactNode;
  setHeaderActions: (node: ReactNode) => void;
  openDatasetFolder: () => Promise<void>;
  openDatasetFile: () => Promise<void>;
  openDatasetPath: (folderPath: string) => Promise<void>;
}

const ShellHeaderContext = createContext<ShellHeaderContextValue | undefined>(undefined);

export function ShellHeaderProvider({ children }: { children: ReactNode }) {
  const [headerActions, setHeaderActions] = useState<ReactNode>(null);
  const { addWorkspace } = useWorkspace();
  const { t } = useI18n();
  const navigate = useNavigate();
  const { pushLog, setDrawerOpen } = useOperationStatus();

  // Opening a dataset is triggered from many places (Home, Ctrl+O, drag-drop,
  // "open output" buttons). Failures used to go only to the console, so the
  // user clicked and nothing happened. Report them in the status log and open
  // the drawer so the reason is visible.
  const reportOpenError = useCallback((target: string, err: unknown) => {
    const detail = typeof err === 'string' ? err : (err as { message?: string })?.message ?? String(err);
    pushLog(t('ws.openFailed', { error: target ? `${target} — ${detail}` : detail }), 'error');
    setDrawerOpen(true);
  }, [pushLog, setDrawerOpen, t]);

  const openDatasetPath = useCallback(async (inputPath: string) => {
    try {
      const prepared = await invoke<PrepareWorkspaceResult>('prepare_workspace', { path: inputPath });
      addWorkspace(buildWorkspaceInfo(prepared.resolvedPath, prepared.detectedFormat, prepared.displayName));
      navigate(prepared.detectedFormat.type === 'RawImages' ? '/explorer' : '/dashboard');
    } catch (prepareErr) {
      try {
        const fmt = await invoke<DetectedFormat>('detect_workspace_format', { path: inputPath });
        addWorkspace(buildWorkspaceInfo(inputPath, fmt));
        navigate(fmt.type === 'RawImages' ? '/explorer' : '/dashboard');
      } catch {
        // prepare_workspace's message is the more specific one (bad ZIP,
        // unreadable file, missing folder), so surface that.
        reportOpenError(inputPath, prepareErr);
      }
    }
  }, [addWorkspace, navigate, reportOpenError]);

  const openDatasetFolder = useCallback(async () => {
    try {
      const selected = await open({
        directory: true,
        title: t('ws.selectFolderTitle'),
      });
      if (typeof selected === 'string' && selected) {
        await openDatasetPath(selected);
      }
    } catch (err) {
      reportOpenError('', err);
    }
  }, [openDatasetPath, reportOpenError, t]);

  const openDatasetFile = useCallback(async () => {
    try {
      const selected = await open({
        directory: false,
        multiple: false,
        title: t('ws.selectFileTitle'),
        filters: [
          {
            name: 'Dataset Files (ZIP, YAML, Parquet, Arrow, JSON)',
            extensions: ['zip', 'yaml', 'yml', 'parquet', 'arrow', 'json'],
          },
        ],
      });
      if (typeof selected === 'string' && selected) {
        await openDatasetPath(selected);
      }
    } catch (err) {
      reportOpenError('', err);
    }
  }, [openDatasetPath, reportOpenError, t]);

  const value = useMemo<ShellHeaderContextValue>(() => ({
    headerActions,
    setHeaderActions,
    openDatasetFolder,
    openDatasetFile,
    openDatasetPath,
  }), [headerActions, openDatasetFolder, openDatasetFile, openDatasetPath]);

  return (
    <ShellHeaderContext.Provider value={value}>
      {children}
    </ShellHeaderContext.Provider>
  );
}

export function useShellHeader(): ShellHeaderContextValue {
  const ctx = useContext(ShellHeaderContext);
  if (!ctx) {
    throw new Error('useShellHeader must be used within a ShellHeaderProvider');
  }
  return ctx;
}

export function usePageHeaderActions(node: ReactNode) {
  const { setHeaderActions } = useShellHeader();

  useEffect(() => {
    setHeaderActions(node);
  }, [node, setHeaderActions]);

  useEffect(() => {
    return () => {
      setHeaderActions(null);
    };
  }, [setHeaderActions]);
}

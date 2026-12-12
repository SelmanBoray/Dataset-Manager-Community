import { createContext, useCallback, useContext, useEffect, useMemo, useState, ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { buildWorkspaceInfo, useWorkspace } from './useWorkspace';
import { useI18n } from '../i18n';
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

  const openDatasetPath = useCallback(async (inputPath: string) => {
    try {
      const prepared = await invoke<PrepareWorkspaceResult>('prepare_workspace', { path: inputPath });
      addWorkspace(buildWorkspaceInfo(prepared.resolvedPath, prepared.detectedFormat, prepared.displayName));
      navigate(prepared.detectedFormat.type === 'RawImages' ? '/explorer' : '/dashboard');
    } catch {
      const fmt = await invoke<DetectedFormat>('detect_workspace_format', { path: inputPath });
      addWorkspace(buildWorkspaceInfo(inputPath, fmt));
      navigate(fmt.type === 'RawImages' ? '/explorer' : '/dashboard');
    }
  }, [addWorkspace, navigate]);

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
      console.error('Failed to pick workspace:', err);
    }
  }, [openDatasetPath, t]);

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
      console.error('Failed to pick dataset file:', err);
    }
  }, [openDatasetPath, t]);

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

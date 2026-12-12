import { createContext, useContext, useState, ReactNode } from 'react';
import { DetectedFormat, WorkspaceInfo } from '../types/dataset';

export function buildWorkspaceInfo(path: string, detectedFormat: DetectedFormat, displayName?: string): WorkspaceInfo {
  const normalized = path.replace(/[\\/]+$/, '');
  const name = displayName || normalized.split(/[\\/]/).filter(Boolean).pop() || normalized;
  return {
    id: normalized,
    path,
    name,
    detected_format: detectedFormat,
    last_opened: new Date().toISOString(),
  };
}

interface WorkspaceContextType {
  currentWorkspace: WorkspaceInfo | null;
  workspaces: WorkspaceInfo[];
  loading: boolean;
  setCurrentWorkspace: (ws: WorkspaceInfo) => void;
  addWorkspace: (ws: WorkspaceInfo) => void;
  removeWorkspace: (id: string) => void;
}

const WorkspaceContext = createContext<WorkspaceContextType | undefined>(undefined);

const WORKSPACES_KEY = 'dataset-manager-workspaces';

function loadStoredWorkspaces(): WorkspaceInfo[] {
  try {
    const raw = localStorage.getItem(WORKSPACES_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveStoredWorkspaces(list: WorkspaceInfo[]) {
  try {
    localStorage.setItem(WORKSPACES_KEY, JSON.stringify(list));
  } catch {
    return;
  }
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [currentWorkspace, setCurrentWorkspaceState] = useState<WorkspaceInfo | null>(null);
  const [workspaces, setWorkspaces] = useState<WorkspaceInfo[]>(loadStoredWorkspaces);
  const [loading] = useState(false);

  const setCurrentWorkspace = (ws: WorkspaceInfo) => {
    setCurrentWorkspaceState(ws);
  };

  const addWorkspace = (ws: WorkspaceInfo) => {
    setWorkspaces((prev) => {
      const updated: WorkspaceInfo = {
        ...ws,
        last_opened: new Date().toISOString(),
      };
      const filtered = prev.filter((w) => w.id !== ws.id);
      const next = [updated, ...filtered];
      saveStoredWorkspaces(next);
      setCurrentWorkspaceState(updated);
      return next;
    });
  };

  const removeWorkspace = (id: string) => {
    setWorkspaces((prev) => {
      const next = prev.filter((w) => w.id !== id);
      saveStoredWorkspaces(next);
      if (currentWorkspace?.id === id) {
        setCurrentWorkspaceState(next[0] || null);
      }
      return next;
    });
  };

  return (
    <WorkspaceContext.Provider value={{
      currentWorkspace,
      workspaces,
      loading,
      setCurrentWorkspace,
      addWorkspace,
      removeWorkspace,
    }}>
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace() {
  const context = useContext(WorkspaceContext);
  if (!context) {
    throw new Error('useWorkspace must be used within a WorkspaceProvider');
  }
  return context;
}
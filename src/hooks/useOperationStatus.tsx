import { createContext, useCallback, useContext, useMemo, useRef, useState, ReactNode } from 'react';
import { useI18n } from '../i18n';

export interface OperationLogEntry {
  id: string;
  time: string;
  level: 'info' | 'success' | 'warn' | 'error';
  text: string;
}

export interface ActiveOperation {
  label: string;
  progress?: number;
  processedFiles?: number;
  totalFiles?: number;
  cancellable: boolean;
}

interface StartOperationOptions {
  totalFiles?: number;
  onCancel?: () => void;
}

interface OperationStatusContextValue {
  activeOp: ActiveOperation | null;
  logs: OperationLogEntry[];
  drawerOpen: boolean;
  setDrawerOpen: (v: boolean | ((prev: boolean) => boolean)) => void;
  startOperation: (label: string, opts?: StartOperationOptions) => void;
  updateOperation: (patch: Partial<Omit<ActiveOperation, 'cancellable'>>) => void;
  finishOperation: (summary?: string, level?: 'success' | 'error') => void;
  cancelOperation: () => void;
  pushLog: (text: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
  clearLogs: () => void;
}

const OperationStatusContext = createContext<OperationStatusContextValue | undefined>(undefined);

function formatLogTime(): string {
  return new Date().toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function OperationStatusProvider({ children }: { children: ReactNode }) {
  const [activeOp, setActiveOpState] = useState<ActiveOperation | null>(null);
  const [logs, setLogs] = useState<OperationLogEntry[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const onCancelRef = useRef<(() => void) | null>(null);
  const activeOpRef = useRef<ActiveOperation | null>(null);
  const seqRef = useRef(0);
  const { t } = useI18n();

  const setActiveOp = useCallback((next: ActiveOperation | null | ((prev: ActiveOperation | null) => ActiveOperation | null)) => {
    setActiveOpState((prev) => {
      const resolved = typeof next === 'function' ? next(prev) : next;
      activeOpRef.current = resolved;
      return resolved;
    });
  }, []);

  const pushLog = useCallback((text: string, level: 'info' | 'success' | 'warn' | 'error' = 'info') => {
    const id = `${Date.now()}-${++seqRef.current}`;
    const entry: OperationLogEntry = {
      id,
      time: formatLogTime(),
      level,
      text,
    };
    setLogs((prev) => [...prev.slice(-199), entry]);
  }, []);

  const clearLogs = useCallback(() => {
    setLogs([]);
  }, []);

  const startOperation = useCallback((label: string, opts?: StartOperationOptions) => {
    onCancelRef.current = opts?.onCancel ?? null;
    setActiveOp({
      label,
      totalFiles: opts?.totalFiles,
      processedFiles: opts?.totalFiles !== undefined ? 0 : undefined,
      cancellable: Boolean(opts?.onCancel),
    });
    pushLog(label, 'info');
  }, [pushLog, setActiveOp]);

  const updateOperation = useCallback((patch: Partial<Omit<ActiveOperation, 'cancellable'>>) => {
    setActiveOp((prev) => (prev ? { ...prev, ...patch } : prev));
  }, [setActiveOp]);

  const finishOperation = useCallback((summary?: string, level: 'success' | 'error' = 'success') => {
    onCancelRef.current = null;
    setActiveOp(null);
    if (summary) {
      pushLog(summary, level);
    }
  }, [pushLog, setActiveOp]);

  const cancelOperation = useCallback(() => {
    const cancelFn = onCancelRef.current;
    onCancelRef.current = null;
    const current = activeOpRef.current;
    if (cancelFn) {
      cancelFn();
    }
    if (current) {
      pushLog(t('op.cancelledLabel', { label: current.label }), 'warn');
    } else {
      pushLog(t('op.cancelled'), 'warn');
    }
    setActiveOp(null);
  }, [pushLog, setActiveOp, t]);

  const value = useMemo<OperationStatusContextValue>(() => ({
    activeOp,
    logs,
    drawerOpen,
    setDrawerOpen,
    startOperation,
    updateOperation,
    finishOperation,
    cancelOperation,
    pushLog,
    clearLogs,
  }), [
    activeOp,
    logs,
    drawerOpen,
    startOperation,
    updateOperation,
    finishOperation,
    cancelOperation,
    pushLog,
    clearLogs,
  ]);

  return (
    <OperationStatusContext.Provider value={value}>
      {children}
    </OperationStatusContext.Provider>
  );
}

export function useOperationStatus(): OperationStatusContextValue {
  const ctx = useContext(OperationStatusContext);
  if (!ctx) {
    throw new Error('useOperationStatus must be used within an OperationStatusProvider');
  }
  return ctx;
}

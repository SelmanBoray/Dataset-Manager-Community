import { useEffect, useRef, useState } from 'react';
import { HashRouter, Routes, Route, Navigate, useLocation, useNavigate } from 'react-router-dom';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { FolderOpen } from 'lucide-react';
import Home from './pages/Home';
import Dashboard from './pages/Dashboard';
import Explorer from './pages/Explorer';
import Converter from './pages/Converter';
import Organizer from './pages/Organizer';
import Mixer from './pages/Mixer';
import Augment from './pages/Augment';
import Splitter from './pages/Splitter';
import Settings from './pages/Settings';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import StatusBar from './components/StatusBar';
import { ThemeProvider } from './hooks/useTheme';
import { WorkspaceProvider, useWorkspace } from './hooks/useWorkspace';
import { DatasetProvider, useDataset } from './hooks/useDataset';
import { OperationStatusProvider } from './hooks/useOperationStatus';
import { ShellHeaderProvider, useShellHeader } from './hooks/useShellHeader';
import { I18nProvider, useI18n } from './i18n';

const TAB_ROUTES = [
  '/dashboard',
  '/explorer',
  '/converter',
  '/organizer',
  '/mixer',
  '/augment',
  '/splitter',
];

function AppShell() {
  const { currentWorkspace } = useWorkspace();
  const { scanWorkspace } = useDataset();
  const { openDatasetFolder, openDatasetPath } = useShellHeader();
  const { t } = useI18n();
  const location = useLocation();
  const navigate = useNavigate();
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const pathnameRef = useRef(location.pathname);

  useEffect(() => {
    pathnameRef.current = location.pathname;
  }, [location.pathname]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        window.dispatchEvent(new CustomEvent('dm:escape'));
        return;
      }

      const hasMod = e.ctrlKey || e.metaKey;
      if (hasMod && !e.shiftKey && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        openDatasetFolder();
        return;
      }

      if (e.key === 'F5' || (hasMod && !e.shiftKey && e.key.toLowerCase() === 'r')) {
        e.preventDefault();
        if (currentWorkspace) {
          scanWorkspace(currentWorkspace.path, { emitProgress: true });
        }
        return;
      }

      if ((hasMod || e.altKey) && !e.shiftKey && e.key >= '1' && e.key <= '7') {
        e.preventDefault();
        const idx = Number(e.key) - 1;
        if (TAB_ROUTES[idx]) {
          navigate(TAB_ROUTES[idx]);
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [currentWorkspace, navigate, openDatasetFolder, scanWorkspace]);

  useEffect(() => {
    let disposed = false;
    const unlisteners: (() => void)[] = [];

    const registerTauriListeners = async () => {
      try {
        const unlisten = await getCurrentWebview().onDragDropEvent((event) => {
          if (event.payload.type === 'enter' || event.payload.type === 'over') {
            setIsDraggingOver(true);
          } else if (event.payload.type === 'leave') {
            setIsDraggingOver(false);
          } else if (event.payload.type === 'drop') {
            setIsDraggingOver(false);
            const paths = Array.isArray(event.payload.paths) ? event.payload.paths : [];
            if (paths.length === 0) return;
            if (pathnameRef.current === '/mixer') {
              window.dispatchEvent(new CustomEvent('dm:mixer-drop', { detail: { paths } }));
            } else {
              openDatasetPath(paths[0]).catch((err) => {
                console.error('Failed to open dropped path:', err);
              });
            }
          }
        });
        if (disposed) {
          unlisten();
        } else {
          unlisteners.push(unlisten);
        }
      } catch {
        return;
      }
    };

    registerTauriListeners();

    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
      setIsDraggingOver(true);
    };

    const onDragLeave = (e: DragEvent) => {
      if (e.relatedTarget === null) {
        setIsDraggingOver(false);
      }
    };

    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      setIsDraggingOver(false);
    };

    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);

    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [openDatasetPath]);

  return (
    <div className="h-full w-full flex flex-col overflow-hidden bg-[var(--bg)] text-[var(--text)]">
      {isDraggingOver && (
        <div className="fixed inset-2 z-50 pointer-events-none border-2 border-dashed border-[var(--accent)] rounded-[6px] bg-bg/85 flex items-center justify-center">
          <div className="flex flex-col items-center gap-2 text-center px-6">
            <FolderOpen size={22} className="text-[var(--accent)]" />
            <span className="text-[13px] font-medium text-[var(--text)]">
              {location.pathname === '/mixer' ? t('ws.dropOverlayMixer') : t('ws.dropOverlay')}
            </span>
          </div>
        </div>
      )}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <Sidebar />
        <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
          <TopBar />
          <main className="flex-1 min-h-0 overflow-auto">
            <Routes>
              <Route path="/mixer" element={<Mixer />} />
              <Route path="/settings" element={<Settings />} />
              <Route path="/home" element={<Home />} />
              {currentWorkspace ? (
                <>
                  <Route path="/dashboard" element={<Dashboard />} />
                  <Route path="/explorer" element={<Explorer />} />
                  <Route path="/converter" element={<Converter />} />
                  <Route path="/organizer" element={<Organizer />} />
                  <Route path="/augment" element={<Augment />} />
                  <Route path="/splitter" element={<Splitter />} />
                  <Route path="*" element={<Navigate to="/dashboard" replace />} />
                </>
              ) : (
                <Route path="*" element={<Home />} />
              )}
            </Routes>
          </main>
        </div>
      </div>
      <StatusBar />
    </div>
  );
}

function App() {
  return (
    <ThemeProvider>
      <I18nProvider>
        <WorkspaceProvider>
          <DatasetProvider>
            <OperationStatusProvider>
              <HashRouter>
                <ShellHeaderProvider>
                  <AppShell />
                </ShellHeaderProvider>
              </HashRouter>
            </OperationStatusProvider>
          </DatasetProvider>
        </WorkspaceProvider>
      </I18nProvider>
    </ThemeProvider>
  );
}

export default App;

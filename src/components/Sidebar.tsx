import { useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  ArrowLeftRight,
  Database,
  FolderPen,
  FolderPlus,
  Images,
  LayoutDashboard,
  LucideIcon,
  Merge,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Settings,
  SlidersHorizontal,
  Split,
} from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { useShellHeader } from '../hooks/useShellHeader';
import { useI18n } from '../i18n';
import ThemeToggle from './ThemeToggle';
import LanguageSwitcher from './LanguageSwitcher';

const SIDEBAR_COLLAPSED_KEY = 'dataset-manager-sidebar-collapsed';

interface NavItem {
  to: string;
  key: string;
  icon: LucideIcon;
  shortcut: string;
}

interface NavGroup {
  labelKey: string;
  items: NavItem[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    labelKey: 'nav.group.inspect',
    items: [
      { to: '/dashboard', key: 'nav.dashboard', icon: LayoutDashboard, shortcut: 'Ctrl+1' },
      { to: '/explorer', key: 'nav.explorer', icon: Images, shortcut: 'Ctrl+2' },
    ],
  },
  {
    labelKey: 'nav.group.prepare',
    items: [
      { to: '/converter', key: 'nav.converter', icon: ArrowLeftRight, shortcut: 'Ctrl+3' },
      { to: '/splitter', key: 'nav.splitter', icon: Split, shortcut: 'Ctrl+7' },
      { to: '/augment', key: 'nav.augment', icon: SlidersHorizontal, shortcut: 'Ctrl+6' },
      { to: '/organizer', key: 'nav.organizer', icon: FolderPen, shortcut: 'Ctrl+4' },
      { to: '/mixer', key: 'nav.mixer', icon: Merge, shortcut: 'Ctrl+5' },
    ],
  },
];

function readInitialCollapsed(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === 'true';
  } catch {
    return false;
  }
}

export default function Sidebar() {
  const location = useLocation();
  const navigate = useNavigate();
  const { currentWorkspace, workspaces, setCurrentWorkspace } = useWorkspace();
  const { openDatasetFolder } = useShellHeader();
  const { t } = useI18n();
  const [collapsed, setCollapsed] = useState<boolean>(readInitialCollapsed);

  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(SIDEBAR_COLLAPSED_KEY, String(next));
      } catch {
        return next;
      }
      return next;
    });
  };

  return (
    <aside
      className={`${
        collapsed ? 'w-[52px]' : 'w-[210px]'
      } h-full shrink-0 bg-[var(--bg-subtle)] border-r border-[var(--border)] flex flex-col select-none transition-[width] duration-150`}
    >
      <div
        className={`h-[44px] flex items-center border-b border-[var(--border)] ${
          collapsed ? 'px-1 justify-center gap-0.5' : 'px-3 justify-between gap-2'
        }`}
      >
        <button
          type="button"
          onClick={() => navigate('/dashboard')}
          title={t('app.title')}
          className="flex items-center gap-2 min-w-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/50 rounded-[4px] p-0.5"
        >
          <Database size={16} strokeWidth={1.85} className="text-[var(--accent)] shrink-0" />
          {!collapsed && (
            <span className="text-[13.5px] font-semibold text-[var(--text)] truncate">
              Dataset Manager
            </span>
          )}
        </button>
        <button
          type="button"
          onClick={toggleCollapsed}
          title={collapsed ? t('nav.expand') : t('nav.collapse')}
          aria-label={collapsed ? t('nav.expand') : t('nav.collapse')}
          className={`icon-btn shrink-0 ${collapsed ? 'h-[26px] w-[26px]' : 'h-[28px] w-[28px]'}`}
        >
          {collapsed ? (
            <PanelLeftOpen size={15} strokeWidth={1.75} />
          ) : (
            <PanelLeftClose size={15} strokeWidth={1.75} />
          )}
        </button>
      </div>

      <div className="px-2.5 py-2 border-b border-[var(--border)]">
        {collapsed ? (
          <button
            type="button"
            onClick={openDatasetFolder}
            title={
              currentWorkspace
                ? `${currentWorkspace.name} (${currentWorkspace.detected_format.type}) — ${t('ws.new')} (Ctrl+O)`
                : `${t('ws.openDataset')} (Ctrl+O)`
            }
            aria-label={t('ws.openDataset')}
            className="icon-btn w-full h-[28px] flex items-center justify-center"
          >
            <FolderPlus size={15} strokeWidth={1.75} />
          </button>
        ) : (
          <div className="flex items-center gap-1.5">
            <select
              value={currentWorkspace?.id || ''}
              onChange={(e) => {
                const ws = workspaces.find((w) => w.id === e.target.value);
                if (ws) {
                  setCurrentWorkspace(ws);
                }
              }}
              title={t('ws.select')}
              className="h-[28px] flex-1 min-w-0 px-2 bg-[var(--surface)] text-[var(--text)] border border-[var(--border)] rounded-[4px] text-[12px] font-mono truncate focus:outline-none focus:border-[var(--accent)]"
            >
              <option value="">{t('ws.select')}</option>
              {workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  {ws.name} ({ws.detected_format?.type || '?'})
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={openDatasetFolder}
              title={`${t('ws.new')} (Ctrl+O)`}
              aria-label={t('ws.new')}
              className="h-[28px] w-[28px] shrink-0 inline-flex items-center justify-center rounded-[4px] bg-[var(--surface)] border border-[var(--border-strong)] text-[var(--text-secondary)] hover:text-[var(--text)] hover:bg-[var(--surface-hover)] transition-colors"
            >
              <Plus size={14} strokeWidth={1.75} />
            </button>
          </div>
        )}
      </div>

      <nav aria-label="Main navigation" className="flex-1 overflow-y-auto py-2 px-1.5 space-y-3">
        {NAV_GROUPS.map((group) => (
          <div key={group.labelKey}>
            {!collapsed && (
              <div className="px-2 pb-1 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">
                {t(group.labelKey)}
              </div>
            )}
            <div className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = location.pathname === item.to;
                return (
                  <button
                    key={item.to}
                    type="button"
                    onClick={() => navigate(item.to)}
                    title={`${t(item.key)} (${item.shortcut})`}
                    aria-current={isActive ? 'page' : undefined}
                    className={`relative w-full h-[30px] ${
                      collapsed ? 'justify-center px-0' : 'px-2.5'
                    } rounded-[4px] flex items-center gap-2.5 text-[13px] transition-colors ${
                      isActive
                        ? 'bg-[var(--surface-hover)] text-[var(--text)] font-medium'
                        : 'text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] hover:text-[var(--text)]'
                    }`}
                  >
                    {isActive && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] bg-[var(--accent)] rounded-r-[2px]" />
                    )}
                    <Icon size={15} strokeWidth={1.75} className="shrink-0" />
                    {!collapsed && <span className="truncate">{t(item.key)}</span>}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div
        className={`mt-auto border-t border-[var(--border)] p-2 flex flex-col ${
          collapsed ? 'items-center gap-1' : 'gap-1.5'
        }`}
      >
        <div
          className={`flex ${
            collapsed ? 'flex-col items-center gap-1' : 'items-center justify-between'
          }`}
        >
          <div className={`flex ${collapsed ? 'flex-col items-center' : 'items-center'} gap-1`}>
            <LanguageSwitcher compact placement="top" />
            <ThemeToggle placement="top" />
            <button
              type="button"
              onClick={() => navigate('/settings')}
              title={t('nav.settings')}
              aria-label={t('nav.settings')}
              className={`h-[28px] w-[28px] ${
                location.pathname === '/settings' ? 'icon-btn-active' : 'icon-btn'
              }`}
            >
              <Settings size={15} strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}

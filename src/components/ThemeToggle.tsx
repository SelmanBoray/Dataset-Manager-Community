import { ReactNode, useEffect, useRef, useState } from 'react';
import { Check, Monitor, Moon, Sun } from 'lucide-react';
import { useI18n } from '../i18n';
import { ThemeMode, useTheme } from '../hooks/useTheme';

const OPTIONS: { value: ThemeMode; labelKey: string; icon: ReactNode }[] = [
  { value: 'system', labelKey: 'set.theme.system', icon: <Monitor size={15} strokeWidth={1.75} /> },
  { value: 'light', labelKey: 'set.theme.light', icon: <Sun size={15} strokeWidth={1.75} /> },
  { value: 'dark', labelKey: 'set.theme.dark', icon: <Moon size={15} strokeWidth={1.75} /> },
];

export default function ThemeToggle({ placement = 'bottom' }: { placement?: 'top' | 'bottom' }) {
  const { t } = useI18n();
  const { mode, setMode } = useTheme();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const onEscape = () => setOpen(false);
    document.addEventListener('mousedown', onDocClick);
    document.addEventListener('keydown', onKey);
    window.addEventListener('dm:escape', onEscape);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      document.removeEventListener('keydown', onKey);
      window.removeEventListener('dm:escape', onEscape);
    };
  }, [open]);

  return (
    <div className="relative" ref={rootRef}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        title={t('set.theme')}
        aria-label={t('set.theme')}
        aria-haspopup="listbox"
        aria-expanded={open}
        className={`icon-btn h-[28px] w-[28px] ${open ? 'icon-btn-active' : ''}`}
      >
        {mode === 'dark' ? (
          <Moon size={15} strokeWidth={1.75} />
        ) : mode === 'light' ? (
          <Sun size={15} strokeWidth={1.75} />
        ) : (
          <Monitor size={15} strokeWidth={1.75} />
        )}
      </button>
      {open && (
        <div
          role="listbox"
          aria-label={t('set.theme')}
          className={`absolute ${
            placement === 'top' ? 'bottom-full mb-1.5 left-0' : 'top-full mt-1.5 right-0'
          } w-40 bg-[var(--surface)] border border-[var(--border-strong)] rounded-[4px] py-1 shadow-md z-50`}
        >
          {OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              role="option"
              aria-selected={opt.value === mode}
              onClick={() => {
                setMode(opt.value);
                setOpen(false);
              }}
              className={`w-full flex items-center justify-between gap-2 px-2.5 h-[28px] text-[12.5px] text-left transition-colors ${
                opt.value === mode
                  ? 'bg-[var(--surface-hover)] text-[var(--text)] font-medium'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] hover:text-[var(--text)]'
              }`}
            >
              <span className="flex items-center gap-2 min-w-0">
                <span className="shrink-0 flex items-center">{opt.icon}</span>
                <span className="truncate">{t(opt.labelKey)}</span>
              </span>
              {opt.value === mode && (
                <Check size={15} strokeWidth={1.75} className="text-[var(--accent)] shrink-0" />
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

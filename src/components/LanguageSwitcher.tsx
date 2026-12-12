import { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, Globe } from 'lucide-react';
import { LANGUAGES, Lang, useI18n } from '../i18n';

export default function LanguageSwitcher({
  compact = false,
  placement = 'bottom',
}: {
  compact?: boolean;
  placement?: 'top' | 'bottom';
}) {
  const { t, lang, setLang } = useI18n();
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

  const current = LANGUAGES.find((l) => l.value === lang) || LANGUAGES[1];

  return (
    <div className="relative" ref={rootRef}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        title={t('set.language')}
        aria-label={t('set.language')}
        aria-haspopup="listbox"
        aria-expanded={open}
        className={`icon-btn ${compact ? 'h-[28px] w-[28px]' : 'h-[28px] px-2 gap-1.5 w-auto'} ${
          open ? 'icon-btn-active' : ''
        }`}
      >
        <Globe size={15} strokeWidth={1.75} />
        {!compact && <span className="text-[12px] font-medium">{current.label}</span>}
        {!compact && <ChevronDown size={13} strokeWidth={1.75} className="text-[var(--text-muted)]" />}
      </button>
      {open && (
        <div
          role="listbox"
          aria-label={t('set.language')}
          className={`absolute ${
            placement === 'top' ? 'bottom-full mb-1.5 left-0' : 'top-full mt-1.5 right-0'
          } w-40 bg-[var(--surface)] border border-[var(--border-strong)] rounded-[4px] py-1 shadow-md z-50`}
        >
          {LANGUAGES.map((l) => (
            <button
              key={l.value}
              type="button"
              role="option"
              aria-selected={l.value === lang}
              onClick={() => {
                setLang(l.value as Lang);
                setOpen(false);
              }}
              className={`w-full flex items-center justify-between gap-2 px-2.5 h-[28px] text-[12.5px] text-left transition-colors ${
                l.value === lang
                  ? 'bg-[var(--surface-hover)] text-[var(--text)] font-medium'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] hover:text-[var(--text)]'
              }`}
            >
              <span className="flex-1 truncate">{l.label}</span>
              {l.value === lang && (
                <Check size={15} strokeWidth={1.75} className="text-[var(--accent)] shrink-0" />
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

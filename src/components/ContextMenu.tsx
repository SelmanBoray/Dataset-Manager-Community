import { ReactNode, useEffect, useRef } from 'react';

export interface ContextMenuItem {
  label: string;
  icon?: ReactNode;
  shortcut?: string;
  danger?: boolean;
  disabled?: boolean;
  onClick: () => void;
}

interface ContextMenuProps {
  x: number;
  y: number;
  items: ContextMenuItem[];
  onClose: () => void;
}

export default function ContextMenu({ x, y, items, onClose }: ContextMenuProps) {
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    const onEscapeEvent = () => {
      onClose();
    };
    const onViewportChange = () => {
      onClose();
    };

    document.addEventListener('mousedown', onMouseDown);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('dm:escape', onEscapeEvent);
    window.addEventListener('resize', onViewportChange);
    window.addEventListener('scroll', onViewportChange, true);

    return () => {
      document.removeEventListener('mousedown', onMouseDown);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('dm:escape', onEscapeEvent);
      window.removeEventListener('resize', onViewportChange);
      window.removeEventListener('scroll', onViewportChange, true);
    };
  }, [onClose]);

  const menuWidth = 190;
  const menuHeight = items.length * 28 + 10;
  const maxX = typeof window !== 'undefined' ? window.innerWidth - menuWidth - 8 : x;
  const maxY = typeof window !== 'undefined' ? window.innerHeight - menuHeight - 8 : y;
  const left = Math.max(8, Math.min(x, maxX));
  const top = Math.max(8, Math.min(y, maxY));

  return (
    <div
      ref={menuRef}
      role="menu"
      style={{ left, top }}
      className="fixed z-50 min-w-[176px] py-1 bg-[var(--surface)] border border-[var(--border-strong)] rounded-[4px] shadow-md"
    >
      {items.map((item, idx) => (
        <button
          key={`${item.label}-${idx}`}
          type="button"
          role="menuitem"
          disabled={item.disabled}
          onClick={() => {
            if (item.disabled) return;
            item.onClick();
            onClose();
          }}
          className={`w-full px-2.5 h-[28px] flex items-center justify-between gap-3 text-[12.5px] text-left transition-colors ${
            item.disabled
              ? 'opacity-45 pointer-events-none text-[var(--text-muted)]'
              : item.danger
                ? 'text-[var(--danger)] hover:bg-[var(--danger-soft)]'
                : 'text-[var(--text)] hover:bg-[var(--surface-hover)]'
          }`}
        >
          <span className="flex items-center gap-2 min-w-0">
            {item.icon && <span className="shrink-0 flex items-center">{item.icon}</span>}
            <span className="truncate">{item.label}</span>
          </span>
          {item.shortcut && (
            <kbd className="text-[11px] font-mono text-[var(--text-muted)] shrink-0">
              {item.shortcut}
            </kbd>
          )}
        </button>
      ))}
    </div>
  );
}

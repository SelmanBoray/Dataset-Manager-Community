import { createContext, useCallback, useContext, useMemo, useState, ReactNode } from 'react';
import en from './locales/en';
import tr from './locales/tr';
import zh from './locales/zh';
import hi from './locales/hi';

export type Lang = 'en' | 'tr' | 'zh' | 'hi';
export type Dict = Record<string, string>;

const LOCALES: Record<Lang, Dict> = { en, tr, zh, hi };

export const LANGUAGES: { value: Lang; label: string }[] = [
  { value: 'tr', label: 'Türkçe' },
  { value: 'en', label: 'English' },
  { value: 'zh', label: '简体中文' },
  { value: 'hi', label: 'हिन्दी' },
];

const STORAGE_KEY = 'dataset-manager-language';

export type TFunc = (key: string, params?: Record<string, string | number>) => string;

type I18nContextValue = {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: TFunc;
};

const I18nContext = createContext<I18nContextValue | null>(null);

function readInitialLang(): Lang {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored && stored in LOCALES) return stored as Lang;
  } catch {
    // ignore
  }
  const nav = typeof navigator !== 'undefined' ? navigator.language.toLowerCase() : 'en';
  if (nav.startsWith('tr')) return 'tr';
  if (nav.startsWith('zh')) return 'zh';
  if (nav.startsWith('hi')) return 'hi';
  return 'en';
}

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(readInitialLang);

  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    try {
      localStorage.setItem(STORAGE_KEY, l);
    } catch {
      // ignore
    }
  }, []);

  const t = useCallback<TFunc>((key, params) => {
    const dict = LOCALES[lang] || en;
    let str = dict[key] ?? en[key] ?? key;
    if (params) {
      for (const [k, v] of Object.entries(params)) {
        str = str.replace(new RegExp(`\\{${k}\\}`, 'g'), String(v));
      }
    }
    return str;
  }, [lang]);

  const value = useMemo(() => ({ lang, setLang, t }), [lang, setLang, t]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) throw new Error('useI18n must be used within I18nProvider');
  return ctx;
}

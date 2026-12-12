export interface AppSettings {
  defaultExportDir: string;
  lsFromName: string;
  lsToName: string;
  organizerTemplate: string;
  organizerClassFolders: boolean;
  augmentSeed: number;
}

const SETTINGS_KEY = 'dataset-manager-settings';

const DEFAULTS: AppSettings = {
  defaultExportDir: '',
  lsFromName: 'label',
  lsToName: 'image',
  organizerTemplate: '{class}_{index:06d}{ext}',
  organizerClassFolders: true,
  augmentSeed: 42,
};

export function readAppSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULTS };
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return { ...DEFAULTS };
    return {
      defaultExportDir: typeof parsed.defaultExportDir === 'string' ? parsed.defaultExportDir : DEFAULTS.defaultExportDir,
      lsFromName: typeof parsed.lsFromName === 'string' && parsed.lsFromName.trim() ? parsed.lsFromName : DEFAULTS.lsFromName,
      lsToName: typeof parsed.lsToName === 'string' && parsed.lsToName.trim() ? parsed.lsToName : DEFAULTS.lsToName,
      organizerTemplate:
        typeof parsed.organizerTemplate === 'string' && parsed.organizerTemplate.trim()
          ? parsed.organizerTemplate
          : DEFAULTS.organizerTemplate,
      organizerClassFolders:
        typeof parsed.organizerClassFolders === 'boolean' ? parsed.organizerClassFolders : DEFAULTS.organizerClassFolders,
      augmentSeed:
        typeof parsed.augmentSeed === 'number' && Number.isFinite(parsed.augmentSeed) && parsed.augmentSeed >= 0
          ? parsed.augmentSeed
          : DEFAULTS.augmentSeed,
    };
  } catch {
    return { ...DEFAULTS };
  }
}

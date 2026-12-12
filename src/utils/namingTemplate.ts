export interface TemplateVars {
  class: string;
  index: number;
  hash: string;
  date: string;
  original: string;
  ext: string;
}

function parseWidth(fmt: string): number {
  const match = fmt.match(/^\d+/);
  return match ? parseInt(match[0], 10) : 0;
}

function resolveToken(token: string, values: TemplateVars): string | null {
  switch (token) {
    case 'class':
      return values.class;
    case 'hash':
      return values.hash;
    case 'date':
      return values.date;
    case 'original':
      return values.original;
    case 'ext':
      return values.ext;
    default:
      if (token === 'index' || token.startsWith('index:')) {
        const width = token.includes(':') ? parseWidth(token.split(':')[1]) : 0;
        return width > 0 ? String(values.index).padStart(width, '0') : String(values.index);
      }
      return null;
  }
}

export function renderTemplate(template: string, values: TemplateVars): string {
  let out = '';
  let i = 0;
  while (i < template.length) {
    const c = template[i];
    if (c !== '{') {
      out += c;
      i++;
      continue;
    }
    const end = template.indexOf('}', i + 1);
    if (end === -1) {
      out += template.slice(i);
      break;
    }
    const token = template.slice(i + 1, end);
    const value = resolveToken(token, values);
    out += value !== null ? value : `{${token}}`;
    i = end + 1;
  }
  return out;
}

export function sanitizeName(name: string): string {
  let s = name.replace(/[<>:"/\\|?*\u0000-\u001f]/g, '_');
  s = s.replace(/[ .]+$/g, '');
  s = s.replace(/^\s+/, '');
  return s.length ? s : 'unnamed';
}

export interface RenderedName {
  stem: string;
  imageName: string;
  labelName: string;
}

export function computeNames(rendered: string, ext: string): RenderedName {
  const extWithDot = ext ? (ext.startsWith('.') ? ext : `.${ext}`) : '';
  let stem = rendered;
  if (extWithDot && rendered.toLowerCase().endsWith(extWithDot.toLowerCase())) {
    stem = rendered.slice(0, rendered.length - extWithDot.length);
  }
  stem = sanitizeName(stem);
  return {
    stem,
    imageName: sanitizeName(stem + extWithDot),
    labelName: sanitizeName(`${stem}.txt`),
  };
}

export function splitExtension(fileName: string): string | null {
  const dot = fileName.lastIndexOf('.');
  if (dot <= 0 || dot === fileName.length - 1) return null;
  return fileName.slice(dot + 1);
}

export function fileStem(fileName: string): string {
  const dot = fileName.lastIndexOf('.');
  return dot > 0 ? fileName.slice(0, dot) : fileName;
}

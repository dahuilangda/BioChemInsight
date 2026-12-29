interface Box { x: number; y: number; w: number; h: number }

const SVG_PREFIX = 'data:image/svg+xml';

function inkBounds(data: Uint8ClampedArray, width: number, height: number): Box | null {
  let left = width, top = height, right = -1, bottom = -1;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = (y * width + x) * 4;
      if (data[offset + 3] > 0 && data[offset] + data[offset + 1] + data[offset + 2] < 690) {
        left = Math.min(left, x); top = Math.min(top, y); right = Math.max(right, x); bottom = Math.max(bottom, y);
      }
    }
  }
  return right < left ? null : { x: left, y: top, w: right - left + 1, h: bottom - top + 1 };
}

function padded(ink: Box, width: number, height: number, padding: number): Box {
  const margin = Math.round(Math.max(ink.w, ink.h) * padding);
  const x = Math.max(0, ink.x - margin), y = Math.max(0, ink.y - margin);
  return { x, y, w: Math.min(width, ink.x + ink.w + margin) - x, h: Math.min(height, ink.y + ink.h + margin) - y };
}

function load(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Image cannot be read'));
    image.src = src;
  });
}

function inkOf(image: HTMLImageElement): { ink: Box; box: Box; width: number; height: number } | null {
  const { naturalWidth: width, naturalHeight: height } = image;
  if (!width || !height) return null;
  const canvas = document.createElement('canvas');
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) return null;
  context.drawImage(image, 0, 0);
  const ink = inkBounds(context.getImageData(0, 0, width, height).data, width, height);
  if (!ink || ink.w * ink.h >= width * height * 0.96) return null;
  return { ink, box: padded(ink, width, height, 0.04), width, height };
}

function cropSvg(src: string, box: Box, width: number, height: number): string {
  const text = src.startsWith(`${SVG_PREFIX};base64,`)
    ? atob(src.slice(SVG_PREFIX.length + 8)) : decodeURIComponent(src.slice(SVG_PREFIX.length + 1));
  const opening = text.match(/<svg\b[^>]*>/)?.[0];
  if (!opening) return src;
  const view = opening.match(/viewBox='([^']+)'/)?.[1].trim().split(/[\s,]+/).map(Number);
  const unit = view?.length === 4 && view.every(Number.isFinite) ? view : [0, 0, width, height];
  const [sx, sy] = [unit[2] / width, unit[3] / height];
  const viewBox = `viewBox='${(unit[0] + box.x * sx).toFixed(2)} ${(unit[1] + box.y * sy).toFixed(2)} ${(box.w * sx).toFixed(2)} ${(box.h * sy).toFixed(2)}'`;
  const header = opening
    .replace(/\sviewBox='[^']*'/, '')
    .replace(/\swidth='[^']*'/, '')
    .replace(/\sheight='[^']*'/, '')
    .replace(/<svg/, `<svg width='${Math.round(box.w)}px' height='${Math.round(box.h)}px' ${viewBox}`);
  return `${SVG_PREFIX},${encodeURIComponent(text.replace(opening, () => header))}`;
}

export function trimWhitespace(src: string): Promise<string> {
  const svg = src.startsWith(SVG_PREFIX);
  return load(src).then(image => {
    const found = inkOf(image);
    if (!found) return src;
    if (!svg) {
      const canvas = document.createElement('canvas');
      canvas.width = found.box.w; canvas.height = found.box.h;
      canvas.getContext('2d')!.drawImage(image, found.box.x, found.box.y, found.box.w, found.box.h, 0, 0, found.box.w, found.box.h);
      return canvas.toDataURL('image/png');
    }
    return cropSvg(src, found.box, found.width, found.height);
  }).catch(() => src);
}

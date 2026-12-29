interface Box { x: number; y: number; w: number; h: number }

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

export function trimWhitespace(src: string, padding = 0.04): Promise<string> {
  return new Promise(resolve => {
    const image = new Image();
    image.onload = () => {
      const { naturalWidth: width, naturalHeight: height } = image;
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      if (!context || !width || !height) return resolve(src);
      context.drawImage(image, 0, 0);
      let ink: Box | null;
      try { ink = inkBounds(context.getImageData(0, 0, width, height).data, width, height); } catch { return resolve(src); }
      if (!ink || ink.w * ink.h >= width * height * 0.96) return resolve(src);
      const margin = Math.round(Math.max(ink.w, ink.h) * padding);
      const crop = document.createElement('canvas');
      crop.width = Math.min(width, ink.x + ink.w + margin) - Math.max(0, ink.x - margin);
      crop.height = Math.min(height, ink.y + ink.h + margin) - Math.max(0, ink.y - margin);
      crop.getContext('2d')!.drawImage(canvas, Math.max(0, ink.x - margin), Math.max(0, ink.y - margin), crop.width, crop.height, 0, 0, crop.width, crop.height);
      try { resolve(crop.toDataURL('image/png')); } catch { resolve(src); }
    };
    image.onerror = () => resolve(src);
    image.src = src;
  });
}

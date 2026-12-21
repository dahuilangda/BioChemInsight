export function artifactEvidencePage(boxPath: unknown, pageImage: unknown): number | null {
  const box = typeof boxPath === 'string' ? /(?:^|[/\\])highlight_(\d+)_\d+\.json$/.exec(boxPath) : null;
  const image = typeof pageImage === 'string' ? /(?:^|[/\\])page_(\d+)\.png$/.exec(pageImage) : null;
  const page = Number(box?.[1] ?? image?.[1]);
  return Number.isSafeInteger(page) && page > 0 ? page : null;
}

export function evidencePages(records: ReadonlyArray<Record<string, unknown>>): number[] {
  const pages = new Set<number>();
  const add = (value: unknown) => {
    if (Array.isArray(value)) { value.forEach(add); return; }
    if (typeof value === 'number' || typeof value === 'string') {
      const text = String(value).trim();
      if (text.startsWith('[')) {
        try { const parsed = JSON.parse(text); if (Array.isArray(parsed)) { parsed.forEach(add); return; } } catch { /* Plain page list. */ }
      }
      for (const token of text.split(/[,;\s]+/)) {
        const range = /^(\d+)[-–](\d+)$/.exec(token);
        if (range) {
          const first = Number(range[1]), last = Number(range[2]);
          if (first > 0 && last >= first && last - first <= 2000) for (let page = first; page <= last; page++) pages.add(page);
        } else {
          const page = Number(token);
          if (Number.isInteger(page) && page > 0) pages.add(page);
        }
      }
    }
  };
  for (const record of records) {
    add(record.PAGE_NUM ?? record.page_num ?? record.page);
    add(record.source_pages); add(record.MARKUSH_SCAFFOLD_PAGE); add(record.RESULT_SOURCE_PAGES);
    add(record.SEQUENCE_EVIDENCE_PAGES);
    if (record.STRUCTURE_TYPE === 'markush_assembled') {
      add(record.MARKUSH_FRAGMENT_PAGE);
      add(artifactEvidencePage(record.BOX_COORDS_FILE, record.PAGE_IMAGE_FILE));
      add(artifactEvidencePage(record.MARKUSH_SCAFFOLD_BOX_COORDS_FILE, record.MARKUSH_SCAFFOLD_PAGE_IMAGE_FILE));
    }
    for (const [field, value] of Object.entries(record)) {
      if (field.endsWith('__source_page')) add(value);
    }
    if (record.BIOACTIVITY_OBSERVATIONS) {
      try {
        const observations = typeof record.BIOACTIVITY_OBSERVATIONS === 'string' ? JSON.parse(record.BIOACTIVITY_OBSERVATIONS) : record.BIOACTIVITY_OBSERVATIONS;
        if (Array.isArray(observations)) for (const observation of observations) {
          if (!observation || typeof observation !== 'object') continue;
          add(observation.page ?? observation.page_num ?? observation.PAGE_NUM); add(observation.source_pages);
        }
      } catch { /* Optional metadata. */ }
    }
  }
  return [...pages];
}

export function readEvidenceRect(content: string) {
  return normalizeEvidenceRect(JSON.parse(atob(content)));
}

export function normalizeEvidenceRect(coordinates: { box?: unknown; page_width?: unknown; page_height?: unknown }) {
  if (!Array.isArray(coordinates?.box) || coordinates.box.length < 4) return null;
  const [x1, y1, x2, y2] = coordinates.box.slice(0, 4).map(Number);
  const width = Number(coordinates.page_width);
  const height = Number(coordinates.page_height);
  if (![x1, y1, x2, y2, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return null;
  const clamp = (value: number) => Math.min(1, Math.max(0, value));
  const x = clamp(x1 / width);
  const y = clamp(y1 / height);
  const w = clamp(x2 / width) - x;
  const h = clamp(y2 / height) - y;
  return w > 0 && h > 0 ? { x, y, w, h } : null;
}

export function sourceRect(raw: unknown, page?: number) {
  if (!raw) return;
  try {
    const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
    const cell = page ? data[page] : data;
    return normalizeEvidenceRect({ box: cell?.box, page_width: 1, page_height: 1 }) ?? undefined;
  } catch {
    return;
  }
}

export function observationSources(record: Record<string, unknown>, column: string) {
  let items;
  try {
    items = JSON.parse(String(record.BIOACTIVITY_OBSERVATIONS || '[]'));
  } catch {
    return [];
  }
  if (!Array.isArray(items)) return [];
  return items.flatMap(item => {
    if (!item || item.column !== column || item.association_status === 'needs_review'
      || item.subject_id !== String(record.COMPOUND_ID || '')) return [];
    const page = Number(item.page);
    return Number.isSafeInteger(page) && page > 0 ? [{ page, rect: sourceRect(item.source_cell) }] : [];
  });
}

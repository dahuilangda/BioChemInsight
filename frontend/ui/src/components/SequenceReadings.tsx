import type { StructureRecord } from '../types';
import { peptideSequence } from '../utils/peptideSequence';
import { evidencePages } from '../utils/pdfEvidence';

type Member = { index: number; record: StructureRecord };

export interface SequenceGroup {
  members: Member[];
  readings: { text: string; pages: number[]; items: Member[] }[];
  expanded: boolean;
}

export function groupSequences<T extends Member & { assayData: Record<string, unknown> }>(rows: T[], expanded: Set<number>) {
  const groups = new Map<string, T[]>();
  const membership = new Map<T, T[]>();
  for (const row of rows) {
    const r = row.record;
    const id = String(r.SEQUENCE_REF ?? '').trim().toLowerCase();
    if (r.STRUCTURE_TYPE !== 'sequence_only' || !id || !peptideSequence(r)) continue;
    const label = r.USER_SOURCE_LABEL ?? (r.SEQUENCE_STATUS === 'source_conflict' ? '' : r.COMPOUND_ID);
    const key = JSON.stringify([id, r.CHAIN_ROLE || '', label || '', row.assayData]);
    const members = groups.get(key) ?? [];
    members.push(row);
    groups.set(key, members);
    membership.set(row, members);
  }
  const output: (T & { group?: SequenceGroup })[] = [];
  for (const row of rows) {
    const members = membership.get(row);
    if (!members || members.length < 2) {
      output.push(row);
      continue;
    }
    if (members[0] !== row) continue;
    const variants = new Map<string, T[]>();
    for (const member of members) {
      const cyclic = String(member.record.SEQUENCE_CYCLIC).toLowerCase() === 'true';
      const text = peptideSequence(member.record);
      const key = cyclic && !text.startsWith('c(') ? 'c(' + text + ')' : text;
      const items = variants.get(key) ?? [];
      items.push(member);
      variants.set(key, items);
    }
    const readings = Array.from(variants, ([text, items]) => ({
      text, items,
      pages: evidencePages(items.map(({ record }) => ({
        PAGE_NUM: record.PAGE_NUM, source_pages: record.source_pages,
      }))).sort((a, b) => a - b),
    }));
    const group = { members, readings, expanded: expanded.has(row.index) };
    output.push({ ...row, group });
    if (group.expanded) output.push(...members.slice(1));
  }
  return output;
}

export default function SequenceReadings({ group, locate, toggle }: {
  group: SequenceGroup;
  locate: (record: StructureRecord, page: number) => void;
  toggle: () => void;
}) {
  const conflict = group.readings.length > 1;
  return <div className="sequence-readings" onClick={event => event.stopPropagation()}>
    {conflict && <strong>⚠ {group.readings.length} conflicting readings</strong>}
    {!group.expanded && group.readings.map(({ text, pages, items }) =>
      <div key={text}>
        <code>{Array.from(text, (letter, i) => conflict && group.readings.some(other => other.text[i] !== letter)
          ? <mark key={i}>{letter}</mark> : letter)}</code>
        {pages.map(page => <button type="button" key={page} title={'Page ' + page} onClick={() => locate((items.find(item => Number(item.record.PAGE_NUM) === page) ?? items[0]).record, page)}>p.{page}</button>)}
      </div>)}
    <button type="button" aria-expanded={group.expanded} onClick={toggle}>
      {group.expanded ? 'Collapse rows' : 'Show ' + group.members.length + ' rows'}
    </button>
  </div>;
}

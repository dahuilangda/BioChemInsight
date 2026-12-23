import React from 'react';
import { emptyQuery, readQuery, type ReviewQuery } from './reviewQuery';
export const reviewPageSizes = [25, 50, 100, 200];
export const recordColumns = ['page', 'sample'];
interface Layout {
  pageSize: number;
  query: ReviewQuery;
  scope: string;
  columns: string[];
  frozen: string[];
  rows: string[];
  hidden: string[];
  hiddenColumns: string[];
  widths: Record<string, number>;
}
export type ReviewLayout = Omit<Layout, 'scope'>;

export function storeReviewLayout(scope: string, layout: ReviewLayout) {
  const key = `bci:grid-layout:${scope}`;
  if (localStorage.getItem(key) === null) localStorage.setItem(key, JSON.stringify(layout));
}

function read(scope: string): Layout {
  try {
    const value = JSON.parse(localStorage.getItem(`bci:grid-layout:${scope}`) || '{}');
    return {
      scope,
      pageSize: reviewPageSizes.includes(value.pageSize) ? value.pageSize : 25,
      query: readQuery(value.query),
      hiddenColumns: recordColumns.filter(key => Array.isArray(value.hiddenColumns) && value.hiddenColumns.includes(key)),
      hidden: Array.isArray(value.hidden)
        ? value.hidden.filter((v: unknown) => typeof v === 'string')
        : [],
      frozen: Array.isArray(value.frozen) ? value.frozen.filter((key: unknown) => typeof key === 'string') : [],
      columns: Array.isArray(value.columns)
        ? value.columns.filter((v: unknown) => typeof v === 'string')
        : [],
      rows: Array.isArray(value.rows)
        ? value.rows.filter((v: unknown) => typeof v === 'string')
        : [],
      widths: Object.fromEntries(
        Object.entries(value.widths || {}).filter(
          ([, width]) => typeof width === 'number' && width >= 64 && width <= 720,
        ),
      ) as Record<string, number>,
    };
  } catch {
    return {
      scope,
      pageSize: 25,
      query: emptyQuery,
      columns: [], frozen: [],
      rows: [],
      hidden: [], hiddenColumns: [],
      widths: {},
    };
  }
}
export function moveBefore(order: string[], from: string, to: string, after = false): string[] {
  if (from === to || !order.includes(from) || !order.includes(to)) return order;
  const next = order.filter((key) => key !== from);
  next.splice(next.indexOf(to) + (after ? 1 : 0), 0, from);
  return next;
}
export function useReviewLayout(scope: string) {
  const [stored, setStored] = React.useState(() => read(scope));
  React.useEffect(() => setStored(read(scope)), [scope]);
  React.useEffect(() => {
    if (stored.scope === scope) {
      try {
        localStorage.setItem(`bci:grid-layout:${scope}`, JSON.stringify(stored));
      } catch {
        /* Storage limits must not block editing. */
      }
    }
  }, [scope, stored]);
  const layout = stored.scope === scope ? stored : read(scope);
  const update = (change: Partial<Layout>) =>
    setStored((previous) => ({
      ...(previous.scope === scope ? previous : read(scope)),
      ...change,
      scope,
    }));
  return {
    ...layout,
    update,
    reset: () =>
      update({ pageSize: 25, query: emptyQuery, columns: [], frozen: [], rows: [], hidden: [], hiddenColumns: [], widths: {} }),
  };
}

export default function DeleteRow({ onDelete }: { onDelete: () => void }) {
  return <button type="button" className="review-delete" title="Delete row" aria-label="Delete row"
    onClick={event => { event.stopPropagation(); onDelete(); }}>
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      <path d="M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7" />
    </svg>
  </button>;
}

import React from 'react';

type Point = { x: number; y: number; in_bounds: boolean };
type Pose = { width: number; height: number; coordinate_alignment_verified: boolean;
  atoms: Point[]; bonds: { endpoints: [number, number] }[] };

function readPose(value: unknown): Pose | null {
  if (typeof value !== 'string' || !value) return null;
  try {
    const pose = JSON.parse(value);
    if (pose?.frame !== 'recognizer_input_pixels'
        || !Number.isSafeInteger(pose.width) || pose.width <= 0
        || !Number.isSafeInteger(pose.height) || pose.height <= 0
        || !Array.isArray(pose.atoms) || !Array.isArray(pose.bonds)
        || !pose.atoms.every((point: Point) => Number.isFinite(point?.x) && Number.isFinite(point?.y))
        || !pose.bonds.every((bond: Pose['bonds'][number]) => (
          Array.isArray(bond?.endpoints) && bond.endpoints.length === 2
          && bond.endpoints.every(index => Number.isInteger(index) && index >= 0 && index < pose.atoms.length)
        ))) return null;
    return pose;
  } catch {
    return null;
  }
}

export default function SourcePosePreview({ image, value }: { image: string; value: unknown }) {
  const pose = React.useMemo(() => readPose(value), [value]);
  const [loaded, setLoaded] = React.useState<{ image: string; width: number; height: number } | null>(null);
  if (!pose) return null;
  const aligned = loaded?.image === image && loaded.width === pose.width && loaded.height === pose.height;
  return (
    <details>
      <summary>{pose.coordinate_alignment_verified ? 'Source pose' : 'Predicted source pose (unverified)'}</summary>
      <div style={{ position: 'relative', width: 'fit-content', maxWidth: '100%' }}>
        <img src={image} alt="Recognition crop" loading="lazy"
          style={{ display: 'block', maxWidth: '100%', height: 'auto' }}
          onLoad={({ currentTarget }) => setLoaded({ image, width: currentTarget.naturalWidth, height: currentTarget.naturalHeight })} />
        {aligned && <svg viewBox={`0 0 ${pose.width} ${pose.height}`} aria-hidden="true"
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
          {pose.bonds.map(({ endpoints: [a, b] }, index) => {
            const start = pose.atoms[a], end = pose.atoms[b];
            return start.in_bounds && end.in_bounds &&
              <line key={index} x1={start.x} y1={start.y} x2={end.x} y2={end.y}
                stroke="#0075ba" strokeOpacity="0.65" strokeWidth="2" vectorEffect="non-scaling-stroke" />;
          })}
          {pose.atoms.map((atom, index) => atom.in_bounds &&
            <circle key={index} cx={atom.x} cy={atom.y} r="2.5" fill="none" stroke="#c23323" vectorEffect="non-scaling-stroke" />)}
        </svg>}
      </div>
    </details>
  );
}

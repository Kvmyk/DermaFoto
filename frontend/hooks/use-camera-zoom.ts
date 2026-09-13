'use client';

import { useCallback, useRef, useState } from 'react';

interface ZoomRange {
  min: number;
  max: number;
  step: number;
}

type ZoomCapabilities = MediaTrackCapabilities & {
  zoom?: { min?: number; max?: number; step?: number };
};

/** Hardware zoom via `MediaStreamTrack.applyConstraints`, where the device supports it. */
export function useCameraZoom() {
  const trackRef = useRef<MediaStreamTrack | null>(null);
  const [range, setRange] = useState<ZoomRange | null>(null);
  const [zoom, setZoomState] = useState(1);

  const attachStream = useCallback((stream: MediaStream) => {
    const track = stream.getVideoTracks()[0] ?? null;
    trackRef.current = track;
    const caps = track?.getCapabilities?.() as ZoomCapabilities | undefined;
    const zc = caps?.zoom;
    if (zc && typeof zc.min === 'number' && typeof zc.max === 'number' && zc.max > zc.min) {
      setRange({ min: zc.min, max: zc.max, step: zc.step && zc.step > 0 ? zc.step : 0.1 });
      setZoomState(zc.min);
    } else {
      setRange(null);
    }
  }, []);

  const setZoom = useCallback(
    (value: number) => {
      if (!range || !trackRef.current) return;
      const clamped = Math.min(range.max, Math.max(range.min, +value.toFixed(2)));
      setZoomState(clamped);
      trackRef.current
        .applyConstraints({ advanced: [{ zoom: clamped } as MediaTrackConstraintSet] })
        .catch(() => undefined);
    },
    [range],
  );

  return { zoom, range, setZoom, attachStream };
}

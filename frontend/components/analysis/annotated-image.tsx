/* eslint-disable @next/next/no-img-element -- local data: URLs, next/image adds nothing here */
'use client';

import { useState } from 'react';
import { getLesionClass } from '@/lib/lesion-classes';
import type { Detection, RiskLevel } from '@/lib/types';

const BOX_COLOR: Record<RiskLevel, string> = {
  high: 'border-risk-high',
  moderate: 'border-risk-moderate',
  low: 'border-white',
};

const MARKER_COLOR: Record<RiskLevel, string> = {
  high: 'bg-risk-high text-white',
  moderate: 'bg-risk-moderate text-white',
  low: 'bg-white text-ink',
};

interface AnnotatedImageProps {
  imageSrc: string;
  detections: Detection[];
  activeIndex: number | null;
  onSelect: (index: number) => void;
}

/**
 * Renders boxes in percentages of the natural image size inside a wrapper
 * that shrinks to the displayed image, so overlays stay aligned on resize
 * without measuring the DOM.
 */
export function AnnotatedImage({ imageSrc, detections, activeIndex, onSelect }: AnnotatedImageProps) {
  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number } | null>(null);

  return (
    <div className="flex items-center justify-center rounded-lg border border-line bg-[#0e1213] p-3 sm:p-4">
      <div className="relative inline-block">
        <img
          src={imageSrc}
          alt="Zdjęcie z oznaczonymi zmianami skórnymi"
          className="block max-h-[62vh] w-auto max-w-full rounded-sm"
          onLoad={(event) =>
            setNaturalSize({
              width: event.currentTarget.naturalWidth,
              height: event.currentTarget.naturalHeight,
            })
          }
        />
        {naturalSize &&
          detections.map((detection, index) => {
            const [x1, y1, x2, y2] = detection.box;
            const risk = getLesionClass(detection.label).risk;
            const active = activeIndex === index;
            const dimmed = activeIndex !== null && !active;
            return (
              <button
                key={index}
                type="button"
                onClick={() => onSelect(index)}
                aria-label={`Zmiana ${index + 1}: ${getLesionClass(detection.label).name}`}
                aria-pressed={active}
                className={`absolute rounded-[3px] border-2 transition-opacity ${BOX_COLOR[risk]} ${
                  active ? 'shadow-[0_0_0_2px_rgba(0,0,0,0.45)]' : ''
                } ${dimmed ? 'opacity-40' : 'opacity-100'}`}
                style={{
                  left: `${(x1 / naturalSize.width) * 100}%`,
                  top: `${(y1 / naturalSize.height) * 100}%`,
                  width: `${((x2 - x1) / naturalSize.width) * 100}%`,
                  height: `${((y2 - y1) / naturalSize.height) * 100}%`,
                }}
              >
                <span
                  className={`absolute -left-0.5 -top-0.5 flex h-6 min-w-6 -translate-y-full items-center justify-center rounded-t-[3px] rounded-br-[3px] px-1.5 font-mono text-xs font-medium ${MARKER_COLOR[risk]}`}
                >
                  {index + 1}
                </span>
              </button>
            );
          })}
      </div>
    </div>
  );
}

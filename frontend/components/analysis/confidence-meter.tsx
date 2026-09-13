interface ConfidenceMeterProps {
  confidence: number;
  /** Classification threshold from the API; drawn as a tick on the track. */
  threshold?: number;
  emphasis?: boolean;
}

export function ConfidenceMeter({ confidence, threshold, emphasis = false }: ConfidenceMeterProps) {
  const percent = Math.round(confidence * 100);

  return (
    <div className="flex items-center gap-3">
      <div
        className={`relative flex-1 overflow-hidden rounded-full bg-line ${emphasis ? 'h-2' : 'h-1.5'}`}
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label="Pewność modelu"
      >
        <div
          className={`h-full rounded-full ${emphasis ? 'bg-ink' : 'bg-ink-subtle'}`}
          style={{ width: `${percent}%` }}
        />
        {threshold !== undefined && (
          <span
            className="absolute inset-y-0 w-px bg-surface"
            style={{ left: `${threshold * 100}%` }}
            aria-hidden
          />
        )}
      </div>
      <span
        className={`w-10 text-right font-mono tabular-nums ${emphasis ? 'text-sm font-medium text-ink' : 'text-xs text-ink-muted'}`}
      >
        {percent}%
      </span>
    </div>
  );
}

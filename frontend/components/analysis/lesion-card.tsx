import { getLesionClass } from '@/lib/lesion-classes';
import type { Detection } from '@/lib/types';
import { ConfidenceMeter } from './confidence-meter';
import { RiskBadge } from './risk-badge';

interface LesionCardProps {
  detection: Detection;
  index: number;
  threshold: number;
  active: boolean;
  onSelect: () => void;
}

export function LesionCard({ detection, index, threshold, active, onSelect }: LesionCardProps) {
  const lesionClass = getLesionClass(detection.label);
  const differential = (detection.top_predictions ?? []).slice(1);
  const belowThreshold = detection.confidence < threshold;

  return (
    <article
      className={`rounded-lg border bg-surface transition-colors ${active ? 'border-ink-subtle ring-1 ring-ink-subtle' : 'border-line'}`}
    >
      <button
        type="button"
        onClick={onSelect}
        aria-pressed={active}
        className="flex w-full items-start gap-3 rounded-t-lg p-4 text-left hover:bg-surface-muted"
      >
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded border border-line-strong font-mono text-xs font-medium text-ink">
          {index + 1}
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <span className="text-base font-semibold text-ink">{lesionClass.name}</span>
            <RiskBadge risk={lesionClass.risk} />
          </span>
          <span className="mt-0.5 block text-xs text-ink-subtle">
            {lesionClass.latinName && <span className="italic">{lesionClass.latinName}</span>}
            {lesionClass.latinName && ' · '}
            ICD-10 <span className="font-mono">{lesionClass.icd10}</span>
          </span>
        </span>
      </button>

      <div className="space-y-4 border-t border-line px-4 pb-4 pt-3">
        <div>
          <div className="mb-1.5 flex items-baseline justify-between gap-2 text-xs">
            <span className="text-ink-muted">Pewność modelu</span>
            {belowThreshold ? (
              <span className="font-medium text-caution">Poniżej progu {Math.round(threshold * 100)}%</span>
            ) : (
              <span className="text-ink-subtle">Próg {Math.round(threshold * 100)}%</span>
            )}
          </div>
          <ConfidenceMeter confidence={detection.confidence} threshold={threshold} emphasis />
        </div>

        <p className="text-sm leading-relaxed text-ink-muted">{lesionClass.description}</p>

        {differential.length > 0 && (
          <div>
            <h4 className="mb-2 text-xs font-medium uppercase tracking-wider text-ink-subtle">
              Diagnostyka różnicowa
            </h4>
            <ul className="space-y-2">
              {differential.map((prediction) => {
                const alternative = getLesionClass(prediction.label);
                return (
                  <li key={prediction.label} className="grid grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] items-center gap-3">
                    <span className="flex min-w-0 items-center gap-2 text-sm text-ink">
                      <span className="truncate">{alternative.name}</span>
                      {alternative.risk !== 'low' && (
                        <span
                          className={`h-1.5 w-1.5 shrink-0 rounded-full ${alternative.risk === 'high' ? 'bg-risk-high' : 'bg-risk-moderate'}`}
                          title={alternative.risk === 'high' ? 'Kategoria wysokiego ryzyka' : 'Kategoria podwyższonego ryzyka'}
                        />
                      )}
                    </span>
                    <ConfidenceMeter confidence={prediction.confidence} />
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>
    </article>
  );
}

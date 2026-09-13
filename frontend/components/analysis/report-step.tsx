'use client';

import { useMemo, useState } from 'react';
import { Printer, RotateCcw, SearchX, TriangleAlert } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { RISK_INFO, RISK_ORDER, UNCERTAINTY_REASONS, getLesionClass } from '@/lib/lesion-classes';
import type { AnalysisResponse, RiskLevel } from '@/lib/types';
import { AnnotatedImage } from './annotated-image';
import { LesionCard } from './lesion-card';

const SUMMARY_ACCENT: Record<RiskLevel, string> = {
  high: 'border-l-risk-high',
  moderate: 'border-l-risk-moderate',
  low: 'border-l-risk-low',
};

function lesionCountLabel(count: number): string {
  if (count === 1) return '1 zmianę';
  const lastDigit = count % 10;
  const lastTwo = count % 100;
  const form = lastDigit >= 2 && lastDigit <= 4 && (lastTwo < 12 || lastTwo > 14) ? 'zmiany' : 'zmian';
  return `${count} ${form}`;
}

interface ReportStepProps {
  imageSrc: string;
  result: AnalysisResponse;
  generatedAt: Date;
  onRestart: () => void;
}

export function ReportStep({ imageSrc, result, generatedAt, onRestart }: ReportStepProps) {
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const detections = result.detections;

  const worstIndex = useMemo(
    () =>
      detections.reduce(
        (worst, detection, index) =>
          RISK_ORDER[getLesionClass(detection.label).risk] >
          RISK_ORDER[getLesionClass(detections[worst].label).risk]
            ? index
            : worst,
        0,
      ),
    [detections],
  );
  const overallRisk: RiskLevel = detections.length > 0 ? getLesionClass(detections[worstIndex].label).risk : 'low';

  const highRiskInDifferential = detections.some((detection) =>
    (detection.top_predictions ?? []).slice(1).some((p) => getLesionClass(p.label).risk === 'high'),
  );

  const toggleActive = (index: number) => setActiveIndex((current) => (current === index ? null : index));
  const noLesion = result.global_uncertain || detections.length === 0;
  const reasons = (result.reasons ?? []).filter((reason) => reason !== 'no_lesion_detected');

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] lg:items-start">
      <div className="lg:sticky lg:top-6">
        <AnnotatedImage
          imageSrc={imageSrc}
          detections={noLesion ? [] : detections}
          activeIndex={activeIndex}
          onSelect={toggleActive}
        />
        <p className="mt-2 text-xs text-ink-subtle">
          Raport wygenerowany {generatedAt.toLocaleString('pl-PL', { dateStyle: 'long', timeStyle: 'short' })}
        </p>
      </div>

      <div className="space-y-4">
        {noLesion ? (
          <section className="rounded-lg border border-line bg-surface p-5">
            <SearchX className="text-ink-subtle" size={28} strokeWidth={1.75} />
            <h2 className="mt-3 text-lg font-semibold text-ink">Nie zlokalizowano zmiany skórnej</h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-muted">
              Model detekcji nie wskazał na zdjęciu zmiany, którą mógłby sklasyfikować. Wykonaj
              zdjęcie ponownie z bliższej odległości, przy lepszym oświetleniu i ze zmianą
              w środku kadru.
            </p>
            <p className="mt-3 rounded-md bg-caution-soft px-3 py-2 text-sm text-caution">
              Brak wykrycia nie oznacza braku zmiany. Detektor gorzej rozpoznaje niektóre typy zmian,
              zwłaszcza naczyniowe. Jeśli zmiana Cię niepokoi, skonsultuj ją z lekarzem.
            </p>
          </section>
        ) : (
          <>
            <section className={`rounded-lg border border-l-4 border-line bg-surface p-5 ${SUMMARY_ACCENT[overallRisk]}`}>
              <p className="text-xs font-medium uppercase tracking-wider text-ink-subtle">
                Podsumowanie · wykryto {lesionCountLabel(detections.length)}
              </p>
              <h2 className="mt-2 text-lg font-semibold leading-snug text-ink">
                {RISK_INFO[overallRisk].recommendation}
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">{RISK_INFO[overallRisk].detail}</p>
              {detections.length > 1 && (
                <p className="mt-3 text-sm text-ink">
                  Najwyższa kategoria ryzyka: zmiana {worstIndex + 1} ·{' '}
                  {getLesionClass(detections[worstIndex].label).name}
                </p>
              )}
            </section>

            {result.uncertain && (
              <section role="note" className="rounded-lg border border-caution-line bg-caution-soft p-4">
                <div className="flex gap-3">
                  <TriangleAlert className="mt-0.5 shrink-0 text-caution" size={18} />
                  <div>
                    <h3 className="text-sm font-semibold text-caution">Wynik obarczony niepewnością</h3>
                    {reasons.length > 0 && (
                      <ul className="mt-1.5 space-y-1 text-sm text-ink-muted">
                        {reasons.map((reason) => (
                          <li key={reason}>{UNCERTAINTY_REASONS[reason] ?? reason}</li>
                        ))}
                      </ul>
                    )}
                    <p className="mt-2 text-sm text-ink-muted">
                      {highRiskInDifferential
                        ? 'W diagnostyce różnicowej występuje kategoria wysokiego ryzyka. Przy niepewnym wyniku zalecana jest konsultacja dermatologiczna.'
                        : 'Traktuj wynik z dużą ostrożnością. Możesz powtórzyć zdjęcie w lepszych warunkach.'}
                    </p>
                  </div>
                </div>
              </section>
            )}

            <section aria-label="Wykryte zmiany" className="space-y-3">
              <h2 className="text-xs font-medium uppercase tracking-wider text-ink-subtle">
                Wykryte zmiany ({detections.length})
              </h2>
              {detections.map((detection, index) => (
                <LesionCard
                  key={index}
                  detection={detection}
                  index={index}
                  threshold={result.threshold}
                  active={activeIndex === index}
                  onSelect={() => toggleActive(index)}
                />
              ))}
            </section>
          </>
        )}

        <div className="flex flex-col gap-2 pt-2 sm:flex-row print:hidden">
          <Button size="lg" onClick={onRestart} className="sm:flex-1">
            <RotateCcw size={18} />
            Nowa analiza
          </Button>
          {!noLesion && (
            <Button variant="secondary" size="lg" onClick={() => window.print()} className="sm:flex-1">
              <Printer size={18} />
              Drukuj raport
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

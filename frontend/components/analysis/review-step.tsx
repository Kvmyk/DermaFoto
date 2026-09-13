/* eslint-disable @next/next/no-img-element -- local data: URLs, next/image adds nothing here */
import { ArrowLeft, CircleAlert, LoaderCircle, ScanSearch } from 'lucide-react';
import { Button } from '@/components/ui/button';

const QUALITY_CHECKLIST = [
  'Zmiana jest ostra i w całości widoczna w kadrze.',
  'Oświetlenie jest równomierne, bez cieni i odblasków lampy.',
  'Wokół zmiany widać fragment zdrowej skóry.',
  'Na zdjęciu jest tylko skóra, bez twarzy i elementów identyfikujących.',
];

interface ReviewStepProps {
  imageSrc: string;
  loading: boolean;
  error: string | null;
  onAnalyze: () => void;
  onRetake: () => void;
}

export function ReviewStep({ imageSrc, loading, error, onAnalyze, onRetake }: ReviewStepProps) {
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <section
        aria-label="Podgląd zdjęcia"
        className="relative flex aspect-[3/4] items-center self-start justify-center overflow-hidden rounded-lg border border-line bg-[#0e1213] sm:aspect-[4/3]"
      >
        <img src={imageSrc} alt="Zdjęcie zmiany skórnej do analizy" className="h-full w-full object-contain" />
        {loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-[#0e1213]/75 px-6 text-center backdrop-blur-[2px]">
            <LoaderCircle className="animate-spin text-white" size={36} strokeWidth={1.75} />
            <div>
              <p className="text-sm font-medium text-white">Trwa analiza zdjęcia</p>
              <p className="mt-1 text-xs text-white/60">
                Etap A: lokalizacja zmian · Etap B: klasyfikacja
              </p>
            </div>
          </div>
        )}
      </section>

      <div className="space-y-4">
        <section className="rounded-lg border border-line bg-surface p-5">
          <h2 className="text-sm font-semibold text-ink">Sprawdź jakość zdjęcia</h2>
          <p className="mt-1 text-sm text-ink-muted">
            Wiarygodność analizy zależy przede wszystkim od jakości zdjęcia. Przed wysłaniem upewnij
            się, że:
          </p>
          <ul className="mt-4 space-y-2.5">
            {QUALITY_CHECKLIST.map((item) => (
              <li key={item} className="flex gap-3 text-sm text-ink-muted">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-brand" aria-hidden />
                {item}
              </li>
            ))}
          </ul>
        </section>

        {error && (
          <div role="alert" className="flex gap-3 rounded-lg border border-risk-high/30 bg-risk-high-soft p-4">
            <CircleAlert className="mt-0.5 shrink-0 text-risk-high" size={18} />
            <div>
              <p className="text-sm font-medium text-risk-high">Nie udało się przeprowadzić analizy</p>
              <p className="mt-1 text-sm text-ink-muted">{error}</p>
            </div>
          </div>
        )}

        <div className="flex flex-col gap-2 sm:flex-row lg:flex-col">
          <Button size="lg" onClick={onAnalyze} disabled={loading} className="sm:flex-1 lg:flex-none">
            <ScanSearch size={18} />
            {loading ? 'Analizowanie…' : error ? 'Spróbuj ponownie' : 'Przeprowadź analizę'}
          </Button>
          <Button variant="secondary" size="lg" onClick={onRetake} disabled={loading} className="sm:flex-1 lg:flex-none">
            <ArrowLeft size={18} />
            Wybierz inne zdjęcie
          </Button>
        </div>
      </div>
    </div>
  );
}

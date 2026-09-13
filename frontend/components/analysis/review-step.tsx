/* eslint-disable @next/next/no-img-element -- local data: URLs, next/image adds nothing here */
import { ArrowLeft, CircleAlert, LoaderCircle, ScanSearch } from 'lucide-react';
import { Button } from '@/components/ui/button';

const QUALITY_CHECKLIST = [
  'Zmiana jest ostra i cała mieści się w kadrze.',
  'Światło jest równe, bez cieni i odblasków.',
  'Wokół zmiany widać trochę zdrowej skóry.',
  'Na zdjęciu nie ma twarzy ani niczego, co mogłoby Cię zidentyfikować.',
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
        className="relative flex aspect-square items-center justify-center self-start overflow-hidden rounded-lg border border-line bg-[#0e1213] sm:aspect-[4/3]"
      >
        <img src={imageSrc} alt="Zdjęcie zmiany skórnej do analizy" className="h-full w-full object-contain" />
        {loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-[#0e1213]/75 px-6 text-center backdrop-blur-[2px]">
            <LoaderCircle className="animate-spin text-white" size={36} strokeWidth={1.75} />
            <div>
              <p className="text-sm font-medium text-white">Analizujemy zdjęcie...</p>
              <p className="mt-1 text-xs text-white/60">Szukamy zmian i oceniamy każdą z nich</p>
            </div>
          </div>
        )}
      </section>

      <div className="space-y-4">
        <section className="rounded-lg border border-line bg-surface p-5">
          <h2 className="text-base font-semibold text-ink">Zanim wyślesz, sprawdź:</h2>
          <ul className="mt-3 space-y-2.5">
            {QUALITY_CHECKLIST.map((item) => (
              <li key={item} className="flex gap-3 text-sm text-ink-muted">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-brand" aria-hidden />
                {item}
              </li>
            ))}
          </ul>
          <p className="mt-3 text-sm text-ink-muted">Jeśli coś jest nie tak, zrób nowe zdjęcie. To zajmie chwilę.</p>
        </section>

        {error && (
          <div role="alert" className="flex gap-3 rounded-lg border border-risk-high/30 bg-risk-high-soft p-4">
            <CircleAlert className="mt-0.5 shrink-0 text-risk-high" size={18} />
            <div>
              <p className="text-sm font-medium text-risk-high">Nie udało się przeanalizować zdjęcia</p>
              <p className="mt-1 text-sm text-ink-muted">{error}</p>
            </div>
          </div>
        )}

        <div className="flex flex-col gap-2 sm:flex-row lg:flex-col">
          <Button size="xl" onClick={onAnalyze} disabled={loading} className="sm:flex-1 lg:flex-none">
            <ScanSearch size={20} />
            {loading ? 'Analizujemy...' : error ? 'Spróbuj jeszcze raz' : 'Analizuj zdjęcie'}
          </Button>
          <Button variant="secondary" size="xl" onClick={onRetake} disabled={loading} className="sm:flex-1 lg:flex-none">
            <ArrowLeft size={20} />
            Zrób inne zdjęcie
          </Button>
        </div>
      </div>
    </div>
  );
}

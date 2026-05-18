'use client';

import React, { useState, useRef, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import {
  Camera, Upload, X, Loader2, Stethoscope,
  AlertTriangle, CheckCircle, ZoomIn, ZoomOut, RotateCcw,
} from 'lucide-react';

interface Detection {
  label: string;
  confidence: number;
  box: [number, number, number, number];
  top_predictions?: ClassificationPrediction[];
}

interface ClassificationPrediction {
  label: string;
  confidence: number;
}

interface AnalysisResponse {
  mode: 'classification' | 'detection';
  uncertain: boolean;
  threshold: number;
  global_uncertain?: boolean;
  reasons?: string[];
  detections: Detection[];
  top_predictions: ClassificationPrediction[];
}

const LABEL_MAP: Record<string, string> = {
  melanocytic_nevus: 'Znamię melanocytarne',
  melanoma: 'Czerniak',
  basal_cell_carcinoma: 'Rak podstawnokomórkowy',
  actinic_keratoses: 'Rogowacenie słoneczne',
  benign_keratosis_like: 'Łagodna keratoza',
  dermatofibroma: 'Włókniak skóry',
  vascular_lesion: 'Zmiana naczyniowa',
};

const REASON_MAP: Record<string, string> = {
  low_classification_confidence: 'Niska pewność klasyfikacji',
  low_classification_margin: 'Zbliżone wyniki kilku kategorii',
  no_lesion_detected: 'Nie wykryto zmiany skórnej na zdjęciu',
};

const URGENT_LABELS = new Set(['melanoma', 'basal_cell_carcinoma']);

function friendlyLabel(label: string): string {
  return LABEL_MAP[label] ?? label.replace(/_/g, ' ');
}

function ConfidenceBar({ confidence, urgent }: { confidence: number; urgent?: boolean }) {
  const pct = Math.round(confidence * 100);
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full ${urgent ? 'bg-rose-500' : 'bg-emerald-500'}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="w-9 text-right text-xs tabular-nums text-slate-500">{pct}%</span>
    </div>
  );
}

export default function Home() {
  const apiBaseUrl = process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://localhost:8000';
  const webcamRef = useRef<Webcam>(null);
  const previewImageRef = useRef<HTMLImageElement>(null);

  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [topPredictions, setTopPredictions] = useState<ClassificationPrediction[]>([]);
  const [analysisMode, setAnalysisMode] = useState<'classification' | 'detection' | null>(null);
  const [uncertain, setUncertain] = useState(false);
  const [globalUncertain, setGlobalUncertain] = useState(false);
  const [reasons, setReasons] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [analysisRun, setAnalysisRun] = useState(false);
  const [explanation, setExplanation] = useState<string | null>(null);
  const [explaining, setExplaining] = useState(false);

  const [zoom, setZoom] = useState(1);
  const [zoomMin, setZoomMin] = useState(1);
  const [zoomMax, setZoomMax] = useState(1);
  const [zoomStep, setZoomStep] = useState(0.1);
  const [zoomSupported, setZoomSupported] = useState(false);

  const resetAll = () => {
    setImgSrc(null);
    setDetections([]);
    setTopPredictions([]);
    setAnalysisMode(null);
    setUncertain(false);
    setGlobalUncertain(false);
    setReasons([]);
    setExplanation(null);
    setAnalysisRun(false);
  };

  const applyZoom = useCallback(async (value: number) => {
    const stream = (webcamRef.current as unknown as { stream?: MediaStream })?.stream;
    const track = stream?.getVideoTracks?.()[0];
    if (!track) return;
    try {
      await track.applyConstraints({ advanced: [{ zoom: value } as MediaTrackConstraintSet] });
    } catch { /* ignore */ }
  }, []);

  useEffect(() => {
    const timer = setInterval(() => {
      if (imgSrc) return;
      const stream = (webcamRef.current as unknown as { stream?: MediaStream })?.stream;
      const track = stream?.getVideoTracks?.()[0];
      if (!track) return;
      const caps = track.getCapabilities?.() as MediaTrackCapabilities & {
        zoom?: { min?: number; max?: number; step?: number };
      };
      const zoomCaps = caps?.zoom;
      if (zoomCaps && typeof zoomCaps.min === 'number' && typeof zoomCaps.max === 'number') {
        setZoomSupported(true);
        setZoomMin(zoomCaps.min);
        setZoomMax(zoomCaps.max);
        setZoomStep(typeof zoomCaps.step === 'number' && zoomCaps.step > 0 ? zoomCaps.step : 0.1);
        setZoom((prev) => Math.max(zoomCaps.min as number, Math.min(prev, zoomCaps.max as number)));
      }
    }, 800);
    return () => clearInterval(timer);
  }, [imgSrc]);

  useEffect(() => {
    if (!imgSrc && zoomSupported) void applyZoom(zoom);
  }, [zoom, zoomSupported, imgSrc, applyZoom]);

  const capture = useCallback(() => {
    const imageSrc = webcamRef.current?.getScreenshot();
    if (imageSrc) {
      setImgSrc(imageSrc);
      setDetections([]);
      setTopPredictions([]);
      setAnalysisMode(null);
      setUncertain(false);
      setGlobalUncertain(false);
      setReasons([]);
      setExplanation(null);
      setAnalysisRun(false);
    }
  }, []);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onloadend = () => {
      setImgSrc(reader.result as string);
      setDetections([]);
      setTopPredictions([]);
      setAnalysisMode(null);
      setUncertain(false);
      setGlobalUncertain(false);
      setReasons([]);
      setExplanation(null);
      setAnalysisRun(false);
    };
    reader.readAsDataURL(file);
  };

  const fetchExplanation = useCallback(async (label: string) => {
    setExplanation(null);
    setExplaining(true);
    try {
      const response = await fetch(`${apiBaseUrl}/explain`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label }),
      });
      const data = await response.json();
      setExplanation(data.description);
    } catch {
      setExplanation('Nie udało się pobrać opisu.');
    } finally {
      setExplaining(false);
    }
  }, [apiBaseUrl]);

  const analyzeImage = async () => {
    if (!imgSrc) return;
    setLoading(true);
    setAnalysisRun(false);
    try {
      const res = await fetch(imgSrc);
      const blob = await res.blob();
      const formData = new FormData();
      formData.append('file', new File([blob], 'capture.jpg', { type: 'image/jpeg' }));

      const response = await fetch(`${apiBaseUrl}/analyze`, { method: 'POST', body: formData });
      if (!response.ok) throw new Error('Analysis failed');

      const data: AnalysisResponse = await response.json();
      setAnalysisMode(data.mode);
      setUncertain(data.uncertain);
      setGlobalUncertain(data.global_uncertain ?? false);
      setReasons(data.reasons ?? []);
      setDetections(data.detections || []);
      setTopPredictions(data.top_predictions || []);
      setAnalysisRun(true);

      const topLabel =
        data.mode === 'detection'
          ? data.detections?.[0]?.label
          : data.top_predictions?.[0]?.label;
      if (topLabel) void fetchExplanation(topLabel);
    } catch {
      alert('Błąd połączenia z serwerem. Upewnij się, że backend działa (port 8000).');
    } finally {
      setLoading(false);
    }
  };

  const renderBoxes = () => {
    const img = previewImageRef.current;
    if (!img || analysisMode !== 'detection' || detections.length === 0) return null;
    const nw = img.naturalWidth || 1;
    const nh = img.naturalHeight || 1;
    const cw = img.clientWidth || 1;
    const ch = img.clientHeight || 1;
    const scale = Math.min(cw / nw, ch / nh);
    const rw = nw * scale;
    const rh = nh * scale;
    const offsetX = (cw - rw) / 2;
    const offsetY = (ch - rh) / 2;
    return (
      <div className="pointer-events-none absolute inset-0">
        {detections.map((det, idx) => {
          const [x1, y1, x2, y2] = det.box;
          const left = offsetX + x1 * scale;
          const top = offsetY + y1 * scale;
          const width = Math.max(2, (x2 - x1) * scale);
          const height = Math.max(2, (y2 - y1) * scale);
          const urgent = URGENT_LABELS.has(det.label);
          return (
            <div
              key={idx}
              className={`absolute rounded-sm border-2 ${urgent ? 'border-rose-400 bg-rose-400/10' : 'border-emerald-400 bg-emerald-400/10'}`}
              style={{ left, top, width, height }}
            >
              <div className={`absolute -top-6 left-0 rounded px-2 py-0.5 text-xs font-semibold text-white ${urgent ? 'bg-rose-600' : 'bg-emerald-600'}`}>
                {friendlyLabel(det.label)} {(det.confidence * 100).toFixed(0)}%
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  const phase: 'capture' | 'preview' | 'results' = !imgSrc ? 'capture' : !analysisRun ? 'preview' : 'results';

  const allPredictions: ClassificationPrediction[] =
    analysisMode === 'detection'
      ? detections.map((d) => ({ label: d.label, confidence: d.confidence }))
      : topPredictions;

  const topLabel = allPredictions[0]?.label ?? null;
  const isUrgent = topLabel ? URGENT_LABELS.has(topLabel) : false;
  const hasResults = analysisRun && !globalUncertain && allPredictions.length > 0;

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">

      {/* Header */}
      <header className="sticky top-0 z-10 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-sm">
        <div className="mx-auto flex max-w-lg items-center gap-3 px-4 py-3">
          <Stethoscope className="h-5 w-5 shrink-0 text-cyan-400" />
          <div>
            <h1 className="text-sm font-bold leading-tight text-slate-100">DermaVision</h1>
            <p className="text-[11px] leading-tight text-slate-500">Wstępna analiza zmian skórnych · AI</p>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-lg space-y-4 px-4 py-5 pb-10">

        {/* ── FAZA 1: Aparat ── */}
        {phase === 'capture' && (
          <>
            {/* Wskazówki */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Jak wykonać dobre zdjęcie?
              </p>
              <div className="space-y-2.5">
                {[
                  'Zbliż aparat na 10–15 cm od skóry',
                  'Ustaw zmianę w centrum kadru',
                  'Zadbaj o dobre, równomierne oświetlenie',
                  'Trzymaj aparat nieruchomo przed naciśnięciem',
                ].map((tip, i) => (
                  <div key={i} className="flex items-start gap-2.5">
                    <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-cyan-950 text-[11px] font-bold text-cyan-400">
                      {i + 1}
                    </span>
                    <span className="text-sm text-slate-400">{tip}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Podgląd kamery */}
            <div className="relative aspect-[3/4] sm:aspect-[4/3] overflow-hidden rounded-2xl bg-black">
              <Webcam
                audio={false}
                ref={webcamRef}
                screenshotFormat="image/jpeg"
                className="h-full w-full object-cover"
                videoConstraints={{ facingMode: 'environment' }}
              />

              {/* Nakładka z ramką */}
              <div className="pointer-events-none absolute inset-0">
                <div className="absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-black/60 to-transparent" />
                <div className="absolute inset-x-0 bottom-0 h-32 bg-gradient-to-t from-black/70 to-transparent" />
                {/* Ramka prowadnicza */}
                <div className="absolute left-1/2 top-[45%] h-[58%] w-[76%] -translate-x-1/2 -translate-y-1/2 rounded-2xl border-2 border-white/30" />
                {/* Narożniki */}
                <div className="absolute left-[10%] top-[15%] h-5 w-5 rounded-tl border-l-2 border-t-2 border-white/70" />
                <div className="absolute right-[10%] top-[15%] h-5 w-5 rounded-tr border-r-2 border-t-2 border-white/70" />
                <div className="absolute bottom-[28%] left-[10%] h-5 w-5 rounded-bl border-b-2 border-l-2 border-white/70" />
                <div className="absolute bottom-[28%] right-[10%] h-5 w-5 rounded-br border-b-2 border-r-2 border-white/70" />
                <p className="absolute bottom-[22%] left-1/2 -translate-x-1/2 whitespace-nowrap text-xs text-white/50">
                  Umieść zmianę w ramce
                </p>
              </div>

              {/* Zoom — tylko jeśli obsługiwany */}
              {zoomSupported && (
                <div className="absolute left-3 top-1/2 flex -translate-y-1/2 flex-col gap-2">
                  <button
                    onClick={() => setZoom((z) => Math.min(+(z + zoomStep).toFixed(2), zoomMax))}
                    className="rounded-full bg-black/50 p-2.5 text-white backdrop-blur-sm active:scale-90 transition-transform"
                    aria-label="Przybliż"
                  >
                    <ZoomIn size={18} />
                  </button>
                  <button
                    onClick={() => setZoom((z) => Math.max(+(z - zoomStep).toFixed(2), zoomMin))}
                    className="rounded-full bg-black/50 p-2.5 text-white backdrop-blur-sm active:scale-90 transition-transform"
                    aria-label="Oddal"
                  >
                    <ZoomOut size={18} />
                  </button>
                </div>
              )}

              {/* Przycisk migawki */}
              <button
                onClick={capture}
                className="absolute bottom-5 left-1/2 flex h-16 w-16 -translate-x-1/2 items-center justify-center rounded-full bg-white shadow-xl ring-4 ring-white/20 active:scale-95 transition-transform"
                aria-label="Zrób zdjęcie"
              >
                <Camera size={28} className="text-slate-800" />
              </button>
            </div>

            {/* Alternatywa: upload z galerii */}
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-slate-800 bg-slate-900/50 py-3 text-sm text-slate-500 transition-colors hover:border-slate-600 hover:text-slate-300">
              <Upload size={15} />
              Wgraj zdjęcie z galerii
              <input type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
            </label>
          </>
        )}

        {/* ── FAZA 2: Podgląd + analiza ── */}
        {phase === 'preview' && (
          <>
            <div className="relative aspect-[3/4] sm:aspect-[4/3] overflow-hidden rounded-2xl bg-black">
              <img src={imgSrc!} alt="Zdjęcie zmiany" className="h-full w-full object-contain" />

              {loading && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/65 backdrop-blur-sm">
                  <Loader2 className="animate-spin text-cyan-400" size={44} />
                  <p className="text-sm font-medium text-white/80">Analizuję zmianę skórną...</p>
                  <p className="text-xs text-white/40">Może to potrwać kilka sekund</p>
                </div>
              )}

              {!loading && (
                <button
                  onClick={resetAll}
                  className="absolute right-3 top-3 rounded-full bg-black/60 p-2 text-white backdrop-blur-sm"
                  aria-label="Odrzuć zdjęcie"
                >
                  <X size={20} />
                </button>
              )}
            </div>

            {!loading && (
              <div className="space-y-3">
                <button
                  onClick={analyzeImage}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 py-4 text-base font-bold text-slate-950 shadow-lg transition-all hover:bg-cyan-400 active:scale-[0.98]"
                >
                  Analizuj zmianę skórną
                </button>
                <button
                  onClick={resetAll}
                  className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-800 py-3 text-sm text-slate-500 transition-colors hover:border-slate-600 hover:text-slate-300"
                >
                  <RotateCcw size={14} /> Zrób nowe zdjęcie
                </button>
              </div>
            )}
          </>
        )}

        {/* ── FAZA 3: Wyniki ── */}
        {phase === 'results' && (
          <>
            {/* Zdjęcie z bounding boxami */}
            <div className="relative aspect-[3/4] sm:aspect-[4/3] overflow-hidden rounded-2xl bg-black">
              <img
                ref={previewImageRef}
                src={imgSrc!}
                alt="Zdjęcie ze zmianami"
                className="h-full w-full object-contain"
              />
              {renderBoxes()}
            </div>

            {/* Nie wykryto zmiany */}
            {globalUncertain && (
              <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-5 text-center">
                <AlertTriangle className="mx-auto mb-3 text-amber-400" size={36} />
                <p className="mb-1 font-bold text-amber-300">Nie wykryto zmiany skórnej</p>
                <p className="text-sm text-amber-200/70">
                  Upewnij się, że zmiana jest wyraźnie widoczna i dobrze oświetlona. Zbliż aparat i spróbuj ponownie.
                </p>
              </div>
            )}

            {/* Baner pilności */}
            {hasResults && isUrgent && (
              <div className="rounded-2xl border-2 border-rose-500/50 bg-rose-950/25 p-4">
                <div className="mb-1.5 flex items-center gap-2.5">
                  <AlertTriangle className="shrink-0 text-rose-400" size={20} />
                  <p className="font-bold text-rose-300">Wymagana konsultacja dermatologa</p>
                </div>
                <p className="text-sm leading-relaxed text-rose-200/75">
                  Wykryta zmiana należy do kategorii wymagających oceny specjalisty. Skontaktuj się z dermatologiem jak najszybciej.
                </p>
              </div>
            )}

            {/* Niska pewność (bez pilności) */}
            {hasResults && uncertain && !isUrgent && (
              <div className="rounded-2xl border border-amber-500/30 bg-amber-950/15 p-4">
                <div className="mb-1 flex items-center gap-2">
                  <AlertTriangle size={15} className="shrink-0 text-amber-400" />
                  <p className="text-sm font-semibold text-amber-300">Wynik z niską pewnością</p>
                </div>
                <ul className="space-y-0.5 text-xs text-amber-200/65">
                  {reasons.map((r) => <li key={r}>· {REASON_MAP[r] ?? r}</li>)}
                </ul>
              </div>
            )}

            {/* Wyniki */}
            {hasResults && (
              <div className="space-y-3">
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Wynik analizy
                </p>

                {/* Główny wynik */}
                <div className={`rounded-2xl border p-5 ${
                  isUrgent
                    ? 'border-rose-500/40 bg-rose-950/15'
                    : 'border-emerald-600/30 bg-emerald-950/10'
                }`}>
                  <div className="mb-3 flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5 min-w-0">
                      {isUrgent
                        ? <AlertTriangle size={18} className="shrink-0 text-rose-400" />
                        : <CheckCircle size={18} className="shrink-0 text-emerald-400" />
                      }
                      <span className="truncate text-lg font-bold text-slate-100">
                        {friendlyLabel(allPredictions[0].label)}
                      </span>
                    </div>
                    <span className="shrink-0 text-xl font-bold tabular-nums text-slate-300">
                      {Math.round(allPredictions[0].confidence * 100)}%
                    </span>
                  </div>
                  <ConfidenceBar confidence={allPredictions[0].confidence} urgent={isUrgent} />
                </div>

                {/* Wyjaśnienie AI */}
                <div className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                  <p className="mb-2.5 text-xs font-semibold uppercase tracking-wide text-cyan-500">
                    Co to oznacza?
                  </p>
                  {explaining ? (
                    <div className="space-y-2">
                      <div className="h-3 w-full animate-pulse rounded bg-slate-800" />
                      <div className="h-3 w-4/5 animate-pulse rounded bg-slate-800" />
                      <div className="h-3 w-3/5 animate-pulse rounded bg-slate-800" />
                    </div>
                  ) : (
                    <p className="text-sm leading-relaxed text-slate-300">
                      {explanation ?? 'Brak opisu.'}
                    </p>
                  )}
                </div>

                {/* Pozostałe wyniki */}
                {allPredictions.length > 1 && (
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                    <p className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Inne możliwości
                    </p>
                    <div className="space-y-3">
                      {allPredictions.slice(1).map((pred) => (
                        <div key={pred.label}>
                          <div className="mb-1 flex items-center justify-between gap-2">
                            <span className="text-sm text-slate-400">{friendlyLabel(pred.label)}</span>
                            <span className="text-xs tabular-nums text-slate-500">
                              {Math.round(pred.confidence * 100)}%
                            </span>
                          </div>
                          <ConfidenceBar confidence={pred.confidence} />
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Disclaimer */}
            <div className="rounded-2xl border border-slate-800/60 bg-slate-900/40 p-4">
              <p className="text-xs leading-relaxed text-slate-500">
                <span className="font-semibold text-slate-400">Ważne:</span>{' '}
                DermaVision służy wyłącznie do wstępnej analizy orientacyjnej i nie zastępuje diagnozy
                lekarskiej. W razie jakichkolwiek wątpliwości skonsultuj się z dermatologiem.
              </p>
            </div>

            {/* Nowe zdjęcie */}
            <button
              onClick={resetAll}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-800 py-3 text-sm text-slate-500 transition-colors hover:border-slate-600 hover:text-slate-300"
            >
              <RotateCcw size={14} /> Analizuj nową zmianę
            </button>
          </>
        )}

      </div>
    </main>
  );
}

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

// Guide-frame geometry — single source of truth for both the overlay and the crop
const FRAME_CX = 0.50;  // centre X (fraction of container)
const FRAME_CY = 0.45;  // centre Y
const FRAME_W  = 0.76;  // width fraction
const FRAME_H  = 0.58;  // height fraction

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
  const webcamRef          = useRef<Webcam>(null);
  const webcamContainerRef = useRef<HTMLDivElement>(null);
  const previewImageRef    = useRef<HTMLImageElement>(null);

  const [imgSrc, setImgSrc]               = useState<string | null>(null);
  const [detections, setDetections]       = useState<Detection[]>([]);
  const [topPredictions, setTopPredictions] = useState<ClassificationPrediction[]>([]);
  const [analysisMode, setAnalysisMode]   = useState<'classification' | 'detection' | null>(null);
  const [uncertain, setUncertain]         = useState(false);
  const [globalUncertain, setGlobalUncertain] = useState(false);
  const [reasons, setReasons]             = useState<string[]>([]);
  const [loading, setLoading]             = useState(false);
  const [analysisRun, setAnalysisRun]     = useState(false);
  const [imgLoaded, setImgLoaded]         = useState(false);

  const [zoom, setZoom]           = useState(1);
  const [zoomMin, setZoomMin]     = useState(1);
  const [zoomMax, setZoomMax]     = useState(1);
  const [zoomStep, setZoomStep]   = useState(0.1);
  const [zoomSupported, setZoomSupported] = useState(false);

  const resetAll = () => {
    setImgSrc(null);
    setDetections([]);
    setTopPredictions([]);
    setAnalysisMode(null);
    setUncertain(false);
    setGlobalUncertain(false);
    setReasons([]);
    setAnalysisRun(false);
    setImgLoaded(false);
  };

  const applyZoom = useCallback(async (value: number) => {
    const stream = (webcamRef.current as unknown as { stream?: MediaStream })?.stream;
    const track  = stream?.getVideoTracks?.()[0];
    if (!track) return;
    try {
      await track.applyConstraints({ advanced: [{ zoom: value } as MediaTrackConstraintSet] });
    } catch { /* ignore */ }
  }, []);

  useEffect(() => {
    const timer = setInterval(() => {
      if (imgSrc) return;
      const stream = (webcamRef.current as unknown as { stream?: MediaStream })?.stream;
      const track  = stream?.getVideoTracks?.()[0];
      if (!track) return;
      const caps = track.getCapabilities?.() as MediaTrackCapabilities & {
        zoom?: { min?: number; max?: number; step?: number };
      };
      const zc = caps?.zoom;
      if (zc && typeof zc.min === 'number' && typeof zc.max === 'number') {
        setZoomSupported(true);
        setZoomMin(zc.min);
        setZoomMax(zc.max);
        setZoomStep(typeof zc.step === 'number' && zc.step > 0 ? zc.step : 0.1);
        setZoom((p) => Math.max(zc.min as number, Math.min(p, zc.max as number)));
      }
    }, 800);
    return () => clearInterval(timer);
  }, [imgSrc]);

  useEffect(() => {
    if (!imgSrc && zoomSupported) void applyZoom(zoom);
  }, [zoom, zoomSupported, imgSrc, applyZoom]);

  // Capture and crop to the guide frame
  const capture = useCallback(() => {
    const rawSrc = webcamRef.current?.getScreenshot();
    if (!rawSrc) return;

    const containerEl = webcamContainerRef.current;
    const img = new Image();

    img.onload = () => {
      const resetCapture = (src: string) => {
        setImgSrc(src);
        setDetections([]);
        setTopPredictions([]);
        setAnalysisMode(null);
        setUncertain(false);
        setGlobalUncertain(false);
        setReasons([]);
        setAnalysisRun(false);
        setImgLoaded(false);
      };

      if (!containerEl) { resetCapture(rawSrc); return; }

      const cW = containerEl.clientWidth;
      const cH = containerEl.clientHeight;
      const iW = img.naturalWidth;
      const iH = img.naturalHeight;

      // Reproduce object-cover scaling to find which pixels are visible
      const cAspect = cW / cH;
      const iAspect = iW / iH;
      let scale: number, offX = 0, offY = 0;
      if (iAspect > cAspect) {
        scale = cH / iH;
        offX  = (iW * scale - cW) / (2 * scale);
      } else {
        scale = cW / iW;
        offY  = (iH * scale - cH) / (2 * scale);
      }

      // Guide-frame in container pixels → image pixels
      const fLeft  = (FRAME_CX - FRAME_W / 2) * cW;
      const fTop   = (FRAME_CY - FRAME_H / 2) * cH;
      const fWidth = FRAME_W * cW;
      const fHeight= FRAME_H * cH;

      const cropX = Math.max(0, Math.round(offX + fLeft   / scale));
      const cropY = Math.max(0, Math.round(offY + fTop    / scale));
      const cropW = Math.min(Math.round(fWidth  / scale), iW - cropX);
      const cropH = Math.min(Math.round(fHeight / scale), iH - cropY);

      const canvas = document.createElement('canvas');
      canvas.width  = cropW;
      canvas.height = cropH;
      canvas.getContext('2d')?.drawImage(img, cropX, cropY, cropW, cropH, 0, 0, cropW, cropH);

      resetCapture(canvas.toDataURL('image/jpeg', 0.92));
    };

    img.src = rawSrc;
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
      setAnalysisRun(false);
      setImgLoaded(false);
    };
    reader.readAsDataURL(file);
  };

  const analyzeImage = async () => {
    if (!imgSrc) return;
    setLoading(true);
    setAnalysisRun(false);
    try {
      const res  = await fetch(imgSrc);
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
    } catch {
      alert('Błąd połączenia z serwerem. Upewnij się, że backend działa (port 8000).');
    } finally {
      setLoading(false);
    }
  };

  const renderBoxes = () => {
    const img = previewImageRef.current;
    if (!img || !imgLoaded || analysisMode !== 'detection' || detections.length === 0) return null;
    const nw = img.naturalWidth, nh = img.naturalHeight;
    const cw = img.clientWidth,  ch = img.clientHeight;
    if (!nw || !nh || !cw || !ch) return null;
    const scale = Math.min(cw / nw, ch / nh);
    const rw = nw * scale, rh = nh * scale;
    const offsetX = (cw - rw) / 2, offsetY = (ch - rh) / 2;
    return (
      <div className="pointer-events-none absolute inset-0">
        {detections.map((det, idx) => {
          const [x1, y1, x2, y2] = det.box;
          const left   = offsetX + x1 * scale;
          const top    = offsetY + y1 * scale;
          const width  = Math.max(2, (x2 - x1) * scale);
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

  const phase: 'capture' | 'preview' | 'results' =
    !imgSrc ? 'capture' : !analysisRun ? 'preview' : 'results';
  const phaseIndex = { capture: 0, preview: 1, results: 2 }[phase];

  const allPredictions: ClassificationPrediction[] =
    analysisMode === 'detection'
      ? detections.map((d) => ({ label: d.label, confidence: d.confidence }))
      : topPredictions;

  const topLabel  = allPredictions[0]?.label ?? null;
  const isUrgent  = topLabel ? URGENT_LABELS.has(topLabel) : false;
  const hasResults = analysisRun && !globalUncertain && allPredictions.length > 0;

  // CSS values derived from FRAME_* constants — keep in sync
  const frameCss = {
    left:   `${(FRAME_CX - FRAME_W / 2) * 100}%`,
    top:    `${(FRAME_CY - FRAME_H / 2) * 100}%`,
    width:  `${FRAME_W * 100}%`,
    height: `${FRAME_H * 100}%`,
  };

  return (
    <main className={`min-h-screen bg-slate-950 text-slate-100${phase === 'results' ? ' pb-28' : ''}`}>

      {/* ── Header ── */}
      <header className="sticky top-0 z-10 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-sm">
        <div className="mx-auto flex max-w-lg items-center gap-3 px-4 py-3">
          <Stethoscope className="h-5 w-5 shrink-0 text-cyan-400" />
          <div className="flex-1">
            <h1 className="text-sm font-bold leading-tight text-slate-100">DermaVision</h1>
            <p className="text-[11px] leading-tight text-slate-500">Wstępna analiza zmian skórnych · AI</p>
          </div>
          {/* Step dots */}
          <div className="flex items-center gap-1.5" aria-label={`Krok ${phaseIndex + 1} z 3`}>
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className={`rounded-full transition-all duration-300 ${
                  i === phaseIndex ? 'h-2 w-5 bg-cyan-400' :
                  i  < phaseIndex  ? 'h-2 w-2 bg-cyan-700' :
                                     'h-2 w-2 bg-slate-700'
                }`}
              />
            ))}
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-lg space-y-4 px-4 py-5">

        {/* ══ FAZA 1 — Aparat ══ */}
        {phase === 'capture' && (
          <>
            <div className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Jak wykonać dobre zdjęcie?
              </p>
              <div className="space-y-2.5">
                {[
                  'Zbliż aparat na 10–15 cm od skóry',
                  'Ustaw zmianę w centrum ramki kadru',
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

            {/* Kamera */}
            <div
              ref={webcamContainerRef}
              className="relative aspect-[3/4] overflow-hidden rounded-2xl bg-black sm:aspect-[4/3]"
            >
              <Webcam
                audio={false}
                ref={webcamRef}
                screenshotFormat="image/jpeg"
                className="h-full w-full object-cover"
                videoConstraints={{ facingMode: 'environment' }}
              />

              {/* Nakładka */}
              <div className="pointer-events-none absolute inset-0">
                <div className="absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-black/60 to-transparent" />
                <div className="absolute inset-x-0 bottom-0 h-36 bg-gradient-to-t from-black/75 to-transparent" />

                {/* Ramka kadru — zsynchronizowana z FRAME_* */}
                <div
                  className="absolute rounded-2xl border-2 border-white/40"
                  style={frameCss}
                />
                {/* Narożniki */}
                <div className="absolute left-[12%] top-[16%] h-5 w-5 rounded-tl border-l-2 border-t-2 border-white/80" />
                <div className="absolute right-[12%] top-[16%] h-5 w-5 rounded-tr border-r-2 border-t-2 border-white/80" />
                <div className="absolute bottom-[26%] left-[12%] h-5 w-5 rounded-bl border-b-2 border-l-2 border-white/80" />
                <div className="absolute bottom-[26%] right-[12%] h-5 w-5 rounded-br border-b-2 border-r-2 border-white/80" />

                {/* Podpis — informuje o przycinaniu */}
                <p className="absolute bottom-[24%] left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full bg-black/40 px-3 py-0.5 text-[11px] font-medium text-white/70">
                  Zmiana zostanie przycięta do tej ramki
                </p>
              </div>

              {/* Zoom */}
              {zoomSupported && (
                <div className="absolute left-3 top-1/2 flex -translate-y-1/2 flex-col gap-2">
                  <button
                    onClick={() => setZoom((z) => Math.min(+(z + zoomStep).toFixed(2), zoomMax))}
                    className="flex h-11 w-11 items-center justify-center rounded-full bg-black/50 text-white backdrop-blur-sm transition-transform active:scale-90"
                    aria-label="Przybliż"
                  >
                    <ZoomIn size={20} />
                  </button>
                  <button
                    onClick={() => setZoom((z) => Math.max(+(z - zoomStep).toFixed(2), zoomMin))}
                    className="flex h-11 w-11 items-center justify-center rounded-full bg-black/50 text-white backdrop-blur-sm transition-transform active:scale-90"
                    aria-label="Oddal"
                  >
                    <ZoomOut size={20} />
                  </button>
                </div>
              )}

              {/* Migawka — duży cel wg prawa Fittsa */}
              <button
                onClick={capture}
                className="absolute bottom-5 left-1/2 flex h-16 w-16 -translate-x-1/2 items-center justify-center rounded-full bg-white shadow-xl ring-4 ring-white/25 transition-transform active:scale-95"
                aria-label="Zrób zdjęcie"
              >
                <Camera size={28} className="text-slate-800" />
              </button>
            </div>

            {/* Alternatywa: galeria */}
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-900/50 py-4 text-sm font-medium text-slate-400 transition-colors hover:border-slate-500 hover:text-slate-200 active:scale-[0.98]">
              <Upload size={16} />
              Wgraj zdjęcie z galerii
              <input type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
            </label>
          </>
        )}

        {/* ══ FAZA 2 — Podgląd ══ */}
        {phase === 'preview' && (
          <>
            <div className="relative aspect-[3/4] overflow-hidden rounded-2xl bg-black sm:aspect-[4/3]">
              <img src={imgSrc!} alt="Zdjęcie zmiany" className="h-full w-full object-contain" />

              {loading && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/65 backdrop-blur-sm">
                  <Loader2 className="animate-spin text-cyan-400" size={44} />
                  <p className="text-sm font-medium text-white/80">Analizuję zmianę skórną…</p>
                  <p className="text-xs text-white/40">Może to potrwać kilka sekund</p>
                </div>
              )}

              {!loading && (
                <button
                  onClick={resetAll}
                  className="absolute right-3 top-3 flex h-11 w-11 items-center justify-center rounded-full bg-black/60 text-white backdrop-blur-sm transition-colors hover:bg-black/80"
                  aria-label="Odrzuć zdjęcie i wróć do aparatu"
                >
                  <X size={20} />
                </button>
              )}
            </div>

            {!loading && (
              <div className="space-y-3">
                {/* Akcja główna */}
                <button
                  onClick={analyzeImage}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 py-4 text-base font-bold text-slate-950 shadow-lg transition-all hover:bg-cyan-400 active:scale-[0.98]"
                >
                  Analizuj zmianę skórną
                </button>
                {/* Akcja drugorzędna — wyraźna, ale nieprzytłaczająca */}
                <button
                  onClick={resetAll}
                  className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-900 py-4 text-sm font-medium text-slate-300 transition-colors hover:border-slate-500 hover:text-white active:scale-[0.98]"
                >
                  <RotateCcw size={15} />
                  Zrób inne zdjęcie
                </button>
              </div>
            )}
          </>
        )}

        {/* ══ FAZA 3 — Wyniki ══ */}
        {phase === 'results' && (
          <>
            <div className="relative aspect-[3/4] overflow-hidden rounded-2xl bg-black sm:aspect-[4/3]">
              <img
                ref={previewImageRef}
                src={imgSrc!}
                alt="Zdjęcie ze zmianami"
                className="h-full w-full object-contain"
                onLoad={() => setImgLoaded(true)}
              />
              {renderBoxes()}
            </div>

            {globalUncertain && (
              <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-5 text-center">
                <AlertTriangle className="mx-auto mb-3 text-amber-400" size={36} />
                <p className="mb-1 font-bold text-amber-300">Nie wykryto zmiany skórnej</p>
                <p className="text-sm text-amber-200/70">
                  Upewnij się, że zmiana jest wyraźnie widoczna i dobrze oświetlona. Zbliż aparat i spróbuj ponownie.
                </p>
              </div>
            )}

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

            {hasResults && (
              <div className="space-y-3">
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Wynik analizy
                </p>

                <div className={`rounded-2xl border p-5 ${
                  isUrgent
                    ? 'border-rose-500/40 bg-rose-950/15'
                    : 'border-emerald-600/30 bg-emerald-950/10'
                }`}>
                  <div className="mb-3 flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-2.5">
                      {isUrgent
                        ? <AlertTriangle size={18} className="shrink-0 text-rose-400" />
                        : <CheckCircle   size={18} className="shrink-0 text-emerald-400" />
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

            <div className="rounded-2xl border border-slate-800/60 bg-slate-900/40 p-4">
              <p className="text-xs leading-relaxed text-slate-500">
                <span className="font-semibold text-slate-400">Ważne:</span>{' '}
                DermaVision służy wyłącznie do wstępnej analizy orientacyjnej i nie zastępuje diagnozy
                lekarskiej. W razie jakichkolwiek wątpliwości skonsultuj się z dermatologiem.
              </p>
            </div>
          </>
        )}

      </div>

      {/* ── Pasek akcji na dole — widoczny w fazie wyników bez przewijania ── */}
      {phase === 'results' && (
        <div className="fixed inset-x-0 bottom-0 z-20 bg-gradient-to-t from-slate-950 via-slate-950/95 to-transparent">
          <div className="mx-auto max-w-lg px-4 pb-6 pt-4">
            <button
              onClick={resetAll}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-900 py-4 text-sm font-semibold text-slate-200 shadow-lg transition-colors hover:bg-slate-800 hover:text-white active:scale-[0.98]"
            >
              <RotateCcw size={16} />
              Analizuj nową zmianę
            </button>
          </div>
        </div>
      )}

    </main>
  );
}

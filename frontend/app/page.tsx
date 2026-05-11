'use client';

import React, { useState, useRef, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import {
  Camera, Upload, X, Loader2, Stethoscope, Info,
  Search, AlertTriangle, CheckCircle,
} from 'lucide-react';

interface Detection {
  label: string;
  confidence: number;
  box: [number, number, number, number];
  description?: string;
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

function ConfidenceBar({ confidence }: { confidence: number }) {
  const pct = Math.round(confidence * 100);
  const colorClass = pct >= 70 ? 'bg-emerald-400' : pct >= 50 ? 'bg-amber-400' : 'bg-rose-400';
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-700">
        <div className={`h-full rounded-full transition-all ${colorClass}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="w-10 text-right text-xs tabular-nums text-slate-400">{pct}%</span>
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
  const [selectedLabel, setSelectedLabel] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<string | null>(null);
  const [explaining, setExplaining] = useState(false);

  const [zoom, setZoom] = useState(1);
  const [zoomMin, setZoomMin] = useState(1);
  const [zoomMax, setZoomMax] = useState(1);
  const [zoomStep, setZoomStep] = useState(0.1);
  const [zoomSupported, setZoomSupported] = useState(false);

  const resetAnalysis = () => {
    setDetections([]);
    setTopPredictions([]);
    setAnalysisMode(null);
    setUncertain(false);
    setGlobalUncertain(false);
    setReasons([]);
    setSelectedLabel(null);
    setExplanation(null);
    setAnalysisRun(false);
  };

  const applyZoom = useCallback(async (value: number) => {
    const stream = (webcamRef.current as unknown as { stream?: MediaStream })?.stream;
    const track = stream?.getVideoTracks?.()[0];
    if (!track) return;
    try {
      await track.applyConstraints({ advanced: [{ zoom: value } as MediaTrackConstraintSet] });
    } catch {
      // Ignore unsupported zoom apply errors.
    }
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
      resetAnalysis();
    }
  }, []);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onloadend = () => {
      setImgSrc(reader.result as string);
      resetAnalysis();
    };
    reader.readAsDataURL(file);
  };

  const fetchExplanation = useCallback(async (label: string) => {
    setSelectedLabel(label);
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
              key={`box-${idx}`}
              className={`absolute rounded-sm border-2 ${urgent ? 'border-rose-400 bg-rose-400/15' : 'border-emerald-400 bg-emerald-400/15'}`}
              style={{ left, top, width, height }}
            >
              <div
                className={`absolute -top-6 left-0 rounded px-2 py-0.5 text-xs font-semibold text-white ${urgent ? 'bg-rose-600' : 'bg-emerald-600'}`}
              >
                {friendlyLabel(det.label)} {(det.confidence * 100).toFixed(0)}%
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  const hasResults = analysisRun && !globalUncertain && (detections.length > 0 || topPredictions.length > 0);

  return (
    <main className="min-h-screen bg-gradient-to-b from-slate-950 via-slate-900 to-slate-950 text-slate-100">
      <header className="mx-auto w-full max-w-6xl px-4 pb-3 pt-5">
        <h1 className="flex items-center gap-2 text-2xl font-bold text-cyan-300 sm:text-3xl">
          <Stethoscope className="h-7 w-7" /> DermaVision
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Sfotografuj zmianę skórną — AI wstępnie ją zidentyfikuje.
        </p>
      </header>

      <div className="mx-auto grid w-full max-w-6xl grid-cols-1 gap-4 px-3 pb-8 sm:px-4 lg:grid-cols-[1.2fr_0.8fr]">

        {/* ── Camera / Preview ── */}
        <section className="rounded-2xl border border-slate-700/60 bg-slate-900/70 p-2">
          <div className="relative overflow-hidden rounded-xl bg-black aspect-[3/4] sm:aspect-[4/3]">
            {!imgSrc ? (
              <>
                <Webcam
                  audio={false}
                  ref={webcamRef}
                  screenshotFormat="image/jpeg"
                  className="h-full w-full object-cover"
                  videoConstraints={{ facingMode: 'environment' }}
                />
                <div className="pointer-events-none absolute inset-0">
                  <div className="absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-black/50 to-transparent" />
                  <div className="absolute inset-x-0 bottom-0 h-28 bg-gradient-to-t from-black/60 to-transparent" />
                  <div className="absolute left-1/2 top-1/2 h-[62%] w-[78%] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-white/40" />
                  <p className="absolute bottom-16 left-1/2 -translate-x-1/2 whitespace-nowrap text-xs text-white/50">
                    Umieść zmianę w ramce i zrób zdjęcie
                  </p>
                </div>
              </>
            ) : (
              <>
                <img ref={previewImageRef} src={imgSrc} alt="Zdjęcie" className="h-full w-full object-contain" />
                {renderBoxes()}
              </>
            )}

            {!imgSrc && (
              <button
                onClick={capture}
                className="absolute bottom-5 left-1/2 -translate-x-1/2 rounded-full bg-white p-4 text-cyan-700 shadow-xl active:scale-95 transition-transform"
                aria-label="Zrób zdjęcie"
              >
                <Camera size={28} />
              </button>
            )}

            {imgSrc && (
              <button
                onClick={() => { setImgSrc(null); resetAnalysis(); }}
                className="absolute right-3 top-3 rounded-full bg-black/60 p-2 text-white backdrop-blur-sm"
                aria-label="Usuń zdjęcie"
              >
                <X size={20} />
              </button>
            )}
          </div>

          {!imgSrc && (
            <div className="mt-3 rounded-xl border border-slate-700 bg-slate-950/60 p-3">
              <div className="mb-2 flex items-center gap-2 text-sm font-medium text-slate-200">
                <Search className="h-4 w-4 text-cyan-300" /> Zoom kamery
              </div>
              {zoomSupported ? (
                <div className="space-y-2">
                  <input
                    type="range"
                    min={zoomMin}
                    max={zoomMax}
                    step={zoomStep}
                    value={zoom}
                    onChange={(e) => setZoom(Number(e.target.value))}
                    className="w-full accent-cyan-400"
                  />
                  <p className="text-xs text-slate-400">Zoom: {zoom.toFixed(2)}x</p>
                </div>
              ) : (
                <p className="text-xs text-slate-400">
                  Urządzenie/przeglądarka nie wspiera sprzętowego zoomu kamery.
                </p>
              )}
            </div>
          )}
        </section>

        {/* ── Controls & Results ── */}
        <section className="flex flex-col gap-4">

          {/* Action buttons */}
          <div className="rounded-2xl border border-slate-700/60 bg-slate-900/70 p-4 space-y-3">
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg bg-slate-100 p-3 text-slate-900 transition hover:bg-white">
              <Upload size={18} />
              <span className="text-sm font-semibold">Wgraj zdjęcie z dysku</span>
              <input type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
            </label>

            {imgSrc && (
              <button
                onClick={analyzeImage}
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 py-3 font-semibold text-slate-950 shadow-md hover:bg-cyan-400 active:scale-[0.98] disabled:opacity-50 transition-all"
              >
                {loading ? (
                  <><Loader2 className="animate-spin" size={18} /> Analizuję...</>
                ) : (
                  'Analizuj zmianę'
                )}
              </button>
            )}
          </div>

          {/* Results */}
          <div className="rounded-2xl border border-slate-700/60 bg-slate-900/70 p-4 flex-1">
            <h3 className="mb-3 border-b border-slate-700 pb-2 font-semibold text-slate-200">
              Wyniki analizy
            </h3>

            {/* No lesion detected */}
            {analysisRun && globalUncertain && (
              <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-4 text-center">
                <AlertTriangle className="mx-auto mb-2 text-amber-400" size={28} />
                <p className="font-semibold text-amber-300 text-sm">Nie wykryto zmiany skórnej</p>
                <p className="mt-1 text-xs text-amber-200/70">
                  Upewnij się, że zmiana jest wyraźnie widoczna i dobrze oświetlona, następnie spróbuj ponownie.
                </p>
              </div>
            )}

            {/* Uncertainty warning (lesion found but low confidence) */}
            {analysisRun && !globalUncertain && uncertain && (
              <div className="mb-3 rounded-lg border border-amber-500/40 bg-amber-950/30 p-3">
                <div className="flex items-center gap-2 text-amber-300 text-sm font-semibold mb-1">
                  <AlertTriangle size={15} /> Wynik niepewny
                </div>
                <ul className="text-xs text-amber-200/80 space-y-0.5 list-disc list-inside">
                  {reasons.map((r) => <li key={r}>{REASON_MAP[r] ?? r}</li>)}
                </ul>
                <p className="mt-2 text-xs text-amber-200/50">
                  Skonsultuj wynik z dermatologiem.
                </p>
              </div>
            )}

            {/* Classification results */}
            {hasResults && analysisMode === 'classification' && (
              <div className="space-y-2">
                {topPredictions.map((pred, idx) => {
                  const urgent = URGENT_LABELS.has(pred.label);
                  const isTop = idx === 0;
                  return (
                    <button
                      key={`${pred.label}-${idx}`}
                      onClick={() => void fetchExplanation(pred.label)}
                      className={`w-full rounded-xl border p-3 text-left transition-all ${
                        selectedLabel === pred.label
                          ? 'border-cyan-400/60 bg-cyan-950/50'
                          : 'border-slate-700 bg-slate-800/40 hover:border-slate-500 hover:bg-slate-800/60'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <div className="flex items-center gap-2 min-w-0">
                          {isTop && !uncertain && <CheckCircle size={13} className="shrink-0 text-emerald-400" />}
                          <span className={`font-semibold truncate ${isTop ? 'text-slate-100' : 'text-slate-300 text-sm'}`}>
                            {friendlyLabel(pred.label)}
                          </span>
                        </div>
                        {urgent && (
                          <span className="shrink-0 rounded bg-rose-900 px-1.5 py-0.5 text-[10px] font-bold text-rose-300 uppercase tracking-wide">
                            Pilne
                          </span>
                        )}
                      </div>
                      <ConfidenceBar confidence={pred.confidence} />
                      <p className="mt-2 flex items-center gap-1 text-xs text-slate-500">
                        <Info size={11} /> Kliknij, aby zobaczyć opis AI
                      </p>
                    </button>
                  );
                })}
              </div>
            )}

            {/* Detection results */}
            {hasResults && analysisMode === 'detection' && (
              <div className="space-y-2">
                {detections.map((det, idx) => {
                  const urgent = URGENT_LABELS.has(det.label);
                  const isTop = idx === 0;
                  const subPreds = (det.top_predictions ?? []).slice(1);
                  return (
                    <button
                      key={idx}
                      onClick={() => void fetchExplanation(det.label)}
                      className={`w-full rounded-xl border p-3 text-left transition-all ${
                        selectedLabel === det.label
                          ? 'border-cyan-400/60 bg-cyan-950/50'
                          : 'border-slate-700 bg-slate-800/40 hover:border-slate-500 hover:bg-slate-800/60'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <div className="flex items-center gap-2 min-w-0">
                          {isTop && !uncertain && <CheckCircle size={13} className="shrink-0 text-emerald-400" />}
                          <span className={`font-semibold truncate ${isTop ? 'text-slate-100' : 'text-slate-300 text-sm'}`}>
                            {friendlyLabel(det.label)}
                          </span>
                        </div>
                        {urgent && (
                          <span className="shrink-0 rounded bg-rose-900 px-1.5 py-0.5 text-[10px] font-bold text-rose-300 uppercase tracking-wide">
                            Pilne
                          </span>
                        )}
                      </div>
                      <ConfidenceBar confidence={det.confidence} />

                      {subPreds.length > 0 && (
                        <div className="mt-3 space-y-2 border-t border-slate-700/60 pt-2">
                          <p className="text-xs text-slate-500">Inne możliwości:</p>
                          {subPreds.map((tp) => (
                            <div key={tp.label} className="space-y-1">
                              <span className="text-xs text-slate-400">{friendlyLabel(tp.label)}</span>
                              <ConfidenceBar confidence={tp.confidence} />
                            </div>
                          ))}
                        </div>
                      )}

                      <p className="mt-2 flex items-center gap-1 text-xs text-slate-500">
                        <Info size={11} /> Kliknij, aby zobaczyć opis AI
                      </p>
                    </button>
                  );
                })}
              </div>
            )}

            {/* Idle / prompt */}
            {!analysisRun && !loading && (
              <p className="py-4 text-center text-sm italic text-slate-500">
                {imgSrc
                  ? 'Kliknij „Analizuj zmianę", aby uzyskać wyniki.'
                  : 'Zrób lub wgraj zdjęcie, aby rozpocząć.'}
              </p>
            )}
          </div>

          {/* AI explanation */}
          {selectedLabel && (
            <div className="rounded-2xl border border-cyan-900/60 bg-cyan-950/20 p-4">
              <h4 className="mb-2 text-sm font-semibold text-cyan-300">
                Asystent AI — {friendlyLabel(selectedLabel)}
              </h4>
              {explaining ? (
                <div className="space-y-2">
                  <div className="h-2 w-full animate-pulse rounded bg-cyan-900/60" />
                  <div className="h-2 w-4/5 animate-pulse rounded bg-cyan-900/60" />
                  <div className="h-2 w-3/5 animate-pulse rounded bg-cyan-900/60" />
                </div>
              ) : (
                <p className="text-sm leading-relaxed text-cyan-100/80">{explanation ?? 'Brak opisu.'}</p>
              )}
            </div>
          )}

        </section>
      </div>
    </main>
  );
}

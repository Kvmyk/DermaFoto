'use client';

import React, { useState, useRef, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import { Camera, Upload, X, Loader2, Stethoscope, Info, Search } from 'lucide-react';

interface Detection {
  label: string;
  confidence: number;
  box: [number, number, number, number];
  description?: string;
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

export default function Home() {
  const apiBaseUrl = process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://localhost:8000';
  const webcamRef = useRef<Webcam>(null);
  const previewImageRef = useRef<HTMLImageElement>(null);

  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [topPredictions, setTopPredictions] = useState<ClassificationPrediction[]>([]);
  const [analysisMode, setAnalysisMode] = useState<'classification' | 'detection' | null>(null);
  const [uncertain, setUncertain] = useState(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.65);
  const [loading, setLoading] = useState(false);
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
    setSelectedLabel(null);
    setExplanation(null);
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

      const caps = track.getCapabilities?.() as MediaTrackCapabilities & { zoom?: { min?: number; max?: number; step?: number } };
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
    if (!imgSrc && zoomSupported) {
      void applyZoom(zoom);
    }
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

  const analyzeImage = async () => {
    if (!imgSrc) return;
    setLoading(true);

    try {
      const res = await fetch(imgSrc);
      const blob = await res.blob();
      const file = new File([blob], 'capture.jpg', { type: 'image/jpeg' });

      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${apiBaseUrl}/analyze`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Analysis failed');
      }

      const data: AnalysisResponse = await response.json();
      setAnalysisMode(data.mode);
      setConfidenceThreshold(data.threshold);
      setUncertain(data.global_uncertain ?? data.uncertain);
      setDetections(data.detections || []);
      setTopPredictions(data.top_predictions || []);

      if (data.mode === 'classification' && (data.top_predictions || []).length > 0) {
        setSelectedLabel(data.top_predictions[0].label);
      }
    } catch (error) {
      console.error(error);
      alert('Blad polaczenia z serwerem. Upewnij sie, ze backend dziala (port 8000).');
    } finally {
      setLoading(false);
    }
  };

  const getExplanation = async (label: string) => {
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
    } catch (error) {
      console.error(error);
      setExplanation('Nie udalo sie pobrac opisu.');
    } finally {
      setExplaining(false);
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

          return (
            <div
              key={`box-${idx}`}
              className="absolute rounded-sm border-2 border-emerald-300 bg-emerald-400/15 shadow-[0_0_0_1px_rgba(255,255,255,0.2)]"
              style={{ left, top, width, height }}
            >
              <div className="absolute -top-7 left-0 rounded bg-emerald-500 px-2 py-0.5 text-xs font-semibold text-white">
                {det.label} {(det.confidence * 100).toFixed(0)}%
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <main className="min-h-screen bg-gradient-to-b from-slate-950 via-slate-900 to-slate-950 text-slate-100">
      <header className="mx-auto w-full max-w-6xl px-4 pb-3 pt-5">
        <h1 className="flex items-center gap-2 text-2xl font-bold text-cyan-300 sm:text-3xl">
          <Stethoscope className="h-7 w-7" /> DermaFoto
        </h1>
        <p className="mt-1 text-sm text-slate-300">Zrob ostre zdjecie zmiany, sprawdz boxy i wynik analizy.</p>
      </header>

      <div className="mx-auto grid w-full max-w-6xl grid-cols-1 gap-4 px-3 pb-6 sm:px-4 lg:grid-cols-[1.2fr_0.8fr]">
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
                  <div className="absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-black/40 to-transparent" />
                  <div className="absolute inset-x-0 bottom-0 h-24 bg-gradient-to-t from-black/50 to-transparent" />
                  <div className="absolute left-1/2 top-1/2 h-[62%] w-[78%] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-white/45" />
                </div>
              </>
            ) : (
              <>
                <img ref={previewImageRef} src={imgSrc} alt="Capture" className="h-full w-full object-contain" />
                {renderBoxes()}
              </>
            )}

            {!imgSrc && (
              <button
                onClick={capture}
                className="absolute bottom-4 left-1/2 -translate-x-1/2 rounded-full bg-white p-4 text-cyan-700 shadow-xl active:scale-95"
                aria-label="Zrob zdjecie"
              >
                <Camera size={28} />
              </button>
            )}

            {imgSrc && (
              <button
                onClick={() => {
                  setImgSrc(null);
                  resetAnalysis();
                }}
                className="absolute right-3 top-3 rounded-full bg-black/60 p-2 text-white"
                aria-label="Usun zdjecie"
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
                <p className="text-xs text-slate-400">To urzadzenie/przegladarka nie wspiera sprzetowego zoomu kamery.</p>
              )}
            </div>
          )}
        </section>

        <section className="rounded-2xl border border-slate-700/60 bg-slate-900/70 p-4">
          <div className="space-y-3">
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg bg-slate-100 p-3 text-slate-900 transition hover:bg-white">
              <Upload size={18} />
              <span className="text-sm font-semibold">Wgraj zdjecie z dysku</span>
              <input type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
            </label>

            {imgSrc && (
              <button
                onClick={analyzeImage}
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 py-3 font-semibold text-slate-950 shadow-md hover:bg-cyan-400 disabled:opacity-50"
              >
                {loading ? <Loader2 className="animate-spin" /> : 'Analizuj obraz'}
              </button>
            )}

            {analysisMode === 'classification' && uncertain && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
                Wynik niepewny (top-1 &lt; {(confidenceThreshold * 100).toFixed(0)}%).
              </div>
            )}
          </div>

          <div className="mt-4">
            <h3 className="mb-2 border-b border-slate-700 pb-2 font-semibold text-slate-200">Wyniki analizy</h3>

            {analysisMode === 'classification' && topPredictions.length > 0 && (
              <div className="space-y-2">
                {topPredictions.map((pred, idx) => (
                  <button
                    key={`${pred.label}-${idx}`}
                    onClick={() => getExplanation(pred.label)}
                    className={`w-full rounded-lg border p-3 text-left transition ${selectedLabel === pred.label ? 'border-cyan-300 bg-cyan-950/40' : 'border-slate-700 hover:border-cyan-500'}`}
                  >
                    <div className="mb-1 flex items-center justify-between">
                      <span className="font-bold capitalize text-slate-100">{pred.label}</span>
                      <span className="rounded bg-slate-700 px-2 py-0.5 text-xs text-slate-200">{(pred.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <p className="flex items-center gap-1 text-xs text-slate-400">
                      <Info size={12} /> Kliknij aby zobaczyc opis
                    </p>
                  </button>
                ))}
              </div>
            )}

            {analysisMode === 'detection' && detections.length > 0 && (
              <div className="space-y-2">
                {detections.map((det, idx) => (
                  <button
                    key={`${det.label}-${idx}`}
                    onClick={() => getExplanation(det.label)}
                    className={`w-full rounded-lg border p-3 text-left transition ${selectedLabel === det.label ? 'border-cyan-300 bg-cyan-950/40' : 'border-slate-700 hover:border-cyan-500'}`}
                  >
                    <div className="mb-1 flex items-center justify-between">
                      <span className="font-bold capitalize text-slate-100">{det.label}</span>
                      <span className="rounded bg-slate-700 px-2 py-0.5 text-xs text-slate-200">{(det.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <p className="flex items-center gap-1 text-xs text-slate-400">
                      <Info size={12} /> Kliknij aby zobaczyc opis
                    </p>
                  </button>
                ))}
              </div>
            )}

            {!loading && topPredictions.length === 0 && detections.length === 0 && (
              <p className="text-sm italic text-slate-400">Brak wynikow analizy.</p>
            )}
          </div>

          {selectedLabel && (
            <div className="mt-4 rounded-xl border border-cyan-900 bg-cyan-950/30 p-4">
              <h4 className="mb-2 font-semibold text-cyan-200">Asystent AI</h4>
              {explaining ? (
                <div className="space-y-2">
                  <div className="h-2 w-3/4 animate-pulse rounded bg-cyan-900" />
                  <div className="h-2 w-1/2 animate-pulse rounded bg-cyan-900" />
                </div>
              ) : (
                <p className="text-sm leading-relaxed text-cyan-50">{explanation || 'Brak opisu.'}</p>
              )}
            </div>
          )}
        </section>
      </div>
    </main>
  );
}

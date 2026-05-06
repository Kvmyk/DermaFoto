'use client';

import React, { useState, useRef, useCallback } from 'react';
import Webcam from 'react-webcam';
import { Camera, Upload, X, Loader2, Stethoscope, Info } from 'lucide-react';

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

  const resetAnalysis = () => {
    setDetections([]);
    setTopPredictions([]);
    setAnalysisMode(null);
    setUncertain(false);
    setSelectedLabel(null);
    setExplanation(null);
  };

  const capture = useCallback(() => {
    const imageSrc = webcamRef.current?.getScreenshot();
    if (imageSrc) {
      setImgSrc(imageSrc);
      resetAnalysis();
    }
  }, [webcamRef]);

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

  return (
    <main className="min-h-screen bg-slate-50 px-3 py-6 font-sans text-slate-900 sm:px-4 sm:py-8 lg:py-10">
      <header className="mx-auto mb-6 w-full max-w-6xl text-center sm:mb-8">
        <h1 className="flex items-center justify-center gap-2 text-3xl font-bold text-teal-600 sm:text-4xl">
          <Stethoscope className="h-8 w-8 sm:h-10 sm:w-10" /> DermaFoto
        </h1>
        <p className="mt-2 text-sm text-slate-500 sm:text-base">Inteligentna analiza zmian skórnych</p>
      </header>

      <div className="mx-auto flex w-full max-w-6xl flex-col overflow-hidden rounded-2xl bg-white shadow-xl xl:flex-row">
        <div className="w-full p-3 sm:p-4 xl:w-2/3 xl:p-6">
          <div className="group relative w-full overflow-hidden rounded-xl bg-black shadow-inner aspect-[4/3] sm:aspect-[3/2] xl:aspect-[4/3]">
          {!imgSrc ? (
            <Webcam
              audio={false}
              ref={webcamRef}
              screenshotFormat="image/jpeg"
              className="h-full w-full object-cover"
              videoConstraints={{ facingMode: 'environment' }}
            />
          ) : (
            <>
              <img ref={previewImageRef} src={imgSrc} alt="Capture" className="h-full w-full object-contain" />
              {analysisMode === 'detection' && detections.length > 0 && previewImageRef.current && (
                (() => {
                  const img = previewImageRef.current!;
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
                        const width = Math.max(1, (x2 - x1) * scale);
                        const height = Math.max(1, (y2 - y1) * scale);
                        return (
                          <div
                            key={`box-${idx}`}
                            className="absolute border-2 border-teal-400 bg-teal-400/10"
                            style={{ left, top, width, height }}
                          >
                            <div className="absolute -top-6 left-0 rounded bg-teal-500 px-2 py-0.5 text-xs font-semibold text-white">
                              {det.label} {(det.confidence * 100).toFixed(0)}%
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  );
                })()
              )}
            </>
          )}

          {!imgSrc && (
            <button
              onClick={capture}
              className="absolute bottom-4 left-1/2 -translate-x-1/2 rounded-full bg-white/90 p-3 text-teal-600 shadow-lg transition-all hover:scale-105 sm:bottom-6 sm:p-4"
            >
              <Camera size={28} className="sm:h-8 sm:w-8" />
            </button>
          )}

          {imgSrc && (
            <button
              onClick={() => {
                setImgSrc(null);
                resetAnalysis();
              }}
              className="absolute right-3 top-3 rounded-full bg-black/50 p-2 text-white hover:bg-black/70 sm:right-4 sm:top-4"
            >
              <X size={20} />
            </button>
          )}
          </div>
        </div>

        <div className="flex w-full flex-col gap-4 border-t border-slate-100 p-4 sm:p-6 xl:w-1/3 xl:border-l xl:border-t-0">
          <div className="space-y-4">
            <label className="flex cursor-pointer items-center gap-2 rounded-lg bg-slate-100 p-3 transition-colors hover:bg-slate-200">
              <Upload size={20} className="text-slate-600" />
              <span className="text-sm font-medium">Wgraj zdjecie z dysku</span>
              <input type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
            </label>

            {imgSrc && (
              <button
                onClick={analyzeImage}
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-600 py-3 font-semibold text-white shadow-md hover:bg-teal-700 disabled:opacity-50"
              >
                {loading ? <Loader2 className="animate-spin" /> : 'Analizuj obraz'}
              </button>
            )}
          </div>

          {analysisMode === 'classification' && uncertain && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
              Wynik niepewny (top-1 &lt; {(confidenceThreshold * 100).toFixed(0)}%).
              Traktuj to orientacyjnie i skonsultuj z dermatologiem.
            </div>
          )}

          <div className="mt-2 flex-1 overflow-y-auto xl:max-h-[50vh]">
            <h3 className="mb-2 border-b pb-2 font-semibold text-slate-700">Wyniki analizy</h3>

            {analysisMode === 'classification' && topPredictions.length > 0 && (
              <div className="space-y-3 pb-1">
                {topPredictions.map((pred, idx) => (
                  <button
                    key={`${pred.label}-${idx}`}
                    onClick={() => getExplanation(pred.label)}
                    className={`w-full rounded-lg border p-3 text-left transition-all ${selectedLabel === pred.label ? 'border-teal-500 bg-teal-50' : 'border-slate-200 hover:border-teal-300'}`}
                  >
                    <div className="mb-1 flex items-center justify-between">
                      <span className="font-bold capitalize text-slate-800">{pred.label}</span>
                      <span className="rounded bg-slate-200 px-2 py-0.5 text-xs text-slate-600">
                        {(pred.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="flex items-center gap-1 text-xs text-slate-500">
                      <Info size={12} /> Kliknij aby zobaczyc opis
                    </p>
                  </button>
                ))}
              </div>
            )}

            {analysisMode === 'detection' && detections.length > 0 && (
              <div className="space-y-3 pb-1">
                {detections.map((det, idx) => (
                  <button
                    key={`${det.label}-${idx}`}
                    onClick={() => getExplanation(det.label)}
                    className={`w-full rounded-lg border p-3 text-left transition-all ${selectedLabel === det.label ? 'border-teal-500 bg-teal-50' : 'border-slate-200 hover:border-teal-300'}`}
                  >
                    <div className="mb-1 flex items-center justify-between">
                      <span className="font-bold capitalize text-slate-800">{det.label}</span>
                      <span className="rounded bg-slate-200 px-2 py-0.5 text-xs text-slate-600">
                        {(det.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="flex items-center gap-1 text-xs text-slate-500">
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
            <div className="mt-2 rounded-xl border border-blue-100 bg-blue-50 p-4 xl:mt-auto">
              <div className="mb-2 flex items-center gap-2">
                <div className="h-2 w-2 animate-pulse rounded-full bg-blue-500"></div>
                <h4 className="font-semibold text-blue-800">Asystent AI</h4>
              </div>
              {explaining ? (
                <div className="space-y-2">
                  <div className="h-2 w-3/4 animate-pulse rounded bg-blue-200"></div>
                  <div className="h-2 w-1/2 animate-pulse rounded bg-blue-200"></div>
                </div>
              ) : (
                <div>
                  <p className="text-sm leading-relaxed text-blue-900">{explanation || 'Brak opisu.'}</p>
                  <a
                    href="https://www.znanylekarz.pl/szukaj?q=dermatolog"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-3 block rounded bg-blue-600 py-2 text-center text-xs font-bold text-white transition-colors hover:bg-blue-700"
                  >
                    Umow wizyte (ZnanyLekarz)
                  </a>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </main>
  );
}

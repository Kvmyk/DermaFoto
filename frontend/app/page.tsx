'use client';

import React, { useState, useRef, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import { Camera, Upload, AlertCircle, X, Loader2, Stethoscope, MapPin } from 'lucide-react';

// Types matching Backend
interface Detection {
  label: string;
  confidence: number;
  box: [number, number, number, number]; // x1, y1, x2, y2
  description?: string;
}

interface AnalysisResponse {
  detections: Detection[];
}

export default function Home() {
  const webcamRef = useRef<Webcam>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [loading, setLoading] = useState(false);
  const [selectedDetection, setSelectedDetection] = useState<Detection | null>(null);
  const [explanation, setExplanation] = useState<string | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [imageDimensions, setImageDimensions] = useState<{ width: number, height: number } | null>(null);

  // Handle image load to get displayed dimensions
  const handleImageLoad = () => {
    if (imgRef.current) {
      setImageDimensions({
        width: imgRef.current.clientWidth,
        height: imgRef.current.clientHeight
      });
    }
  };

  // Handle window resize and element resize to recalculate bounding box positions
  useEffect(() => {
    if (!imgRef.current) return;

    const updateDimensions = () => {
      if (imgRef.current) {
        setImageDimensions({
          width: imgRef.current.clientWidth,
          height: imgRef.current.clientHeight
        });
      }
    };

    // Initial measure
    updateDimensions();

    // ResizeObserver for element-level changes
    const resizeObserver = new ResizeObserver(() => {
      updateDimensions();
    });

    resizeObserver.observe(imgRef.current);

    // Fallback window listener
    window.addEventListener('resize', updateDimensions);

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener('resize', updateDimensions);
    };
  }, [imgSrc, detections]);

  // Calculate bounding box position and size
  const calculateBoxStyle = (box: [number, number, number, number]) => {
    if (!imgRef.current || !imageDimensions) {
      // Fallback to centered box if dimensions not available yet
      return {
        left: '50%',
        top: '50%',
        transform: 'translate(-50%, -50%)',
        width: '20%',
        height: '20%'
      };
    }

    const img = imgRef.current;
    const naturalWidth = img.naturalWidth;
    const naturalHeight = img.naturalHeight;
    const { width: containerWidth, height: containerHeight } = imageDimensions;

    if (!naturalWidth || !naturalHeight) return {};

    // Calculate the actual rendered dimensions of the image (object-fit: contain)
    const imageRatio = naturalWidth / naturalHeight;
    const containerRatio = containerWidth / containerHeight;

    let renderedWidth, renderedHeight, offsetX, offsetY;

    if (containerRatio > imageRatio) {
      // Container is wider than image -> black bars on sides
      renderedHeight = containerHeight;
      renderedWidth = containerHeight * imageRatio;
      offsetY = 0;
      offsetX = (containerWidth - renderedWidth) / 2;
    } else {
      // Container is taller than image -> black bars on top/bottom
      renderedWidth = containerWidth;
      renderedHeight = containerWidth / imageRatio;
      offsetX = 0;
      offsetY = (containerHeight - renderedHeight) / 2;
    }

    // Calculate scaling factor (uniform because object-fit: contain maintains aspect ratio)
    const scale = renderedWidth / naturalWidth;

    // YOLO coordinates: [x1, y1, x2, y2] in pixels
    const [x1, y1, x2, y2] = box;

    // Scale coordinates and add offsets
    const scaledX1 = x1 * scale + offsetX;
    const scaledY1 = y1 * scale + offsetY;
    const scaledWidth = (x2 - x1) * scale;
    const scaledHeight = (y2 - y1) * scale;

    return {
      left: `${scaledX1}px`,
      top: `${scaledY1}px`,
      width: `${scaledWidth}px`,
      height: `${scaledHeight}px`
    };
  };

  // Capture photo
  const capture = useCallback(() => {
    const imageSrc = webcamRef.current?.getScreenshot();
    if (imageSrc) {
      setImgSrc(imageSrc);
      setDetections([]);
      setExplanation(null);
      setSelectedDetection(null);
    }
  }, [webcamRef]);

  // Upload photo
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        setImgSrc(reader.result as string);
        setDetections([]);
        setExplanation(null);
        setSelectedDetection(null);
      };
      reader.readAsDataURL(file);
    }
  };

  // Analyze API Call
  const analyzeImage = async () => {
    if (!imgSrc) return;
    setLoading(true);

    try {
      // Convert base64 to blob
      const res = await fetch(imgSrc);
      const blob = await res.blob();
      const file = new File([blob], "capture.jpg", { type: "image/jpeg" });

      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch("http://localhost:8000/analyze", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) throw new Error("Analysis failed");

      const data: AnalysisResponse = await response.json();
      setDetections(data.detections);

      if (data.detections.length === 0) {
        alert("Nie wykryto żadnych zmian skórnych (dla modelu testowego).");
      }

    } catch (error) {
      console.error(error);
      alert("Błąd połączenia z serwerem. Upewnij się, że backend działa (port 8000).");
    } finally {
      setLoading(false);
    }
  };

  // Gemini Explanation Call
  const getExplanation = async (detection: Detection) => {
    setSelectedDetection(detection);
    setExplanation(null); // Reset previous
    setExplaining(true);

    try {
      const response = await fetch("http://localhost:8000/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: detection.label }),
      });

      const data = await response.json();
      setExplanation(data.description);
    } catch (error) {
      console.error(error);
      setExplanation("Nie udało się pobrać opisu.");
    } finally {
      setExplaining(false);
    }
  };

  return (
    <main className="min-h-screen bg-slate-50 flex flex-col items-center py-10 px-4 font-sans text-slate-900">

      {/* Header */}
      <header className="mb-8 text-center">
        <h1 className="text-4xl font-bold text-teal-600 flex items-center gap-2 justify-center">
          <Stethoscope className="w-10 h-10" /> DermaFoto
        </h1>
        <p className="text-slate-500 mt-2">Inteligentne wykrywanie zmian skórnych</p>
      </header>

      {/* Main Content */}
      <div className="w-full max-w-4xl bg-white rounded-2xl shadow-xl overflow-hidden flex flex-col md:flex-row">

        {/* Left: Camera/Image Area */}
        <div className="relative w-full md:w-2/3 bg-black min-h-[400px] flex items-center justify-center overflow-hidden group">

          {!imgSrc ? (
            <Webcam
              audio={false}
              ref={webcamRef}
              screenshotFormat="image/jpeg"
              className="w-full h-full object-cover"
              videoConstraints={{ facingMode: "environment" }}
            />
          ) : (
            <div className="relative w-full h-full">
              {/* Image Display */}
              <img
                ref={imgRef}
                src={imgSrc}
                alt="Capture"
                className="w-full h-full object-contain"
                onLoad={handleImageLoad}
              />

              {/* Bounding Boxes with Dynamic Positioning */}
              {detections.map((det, idx) => (
                <div
                  key={idx}
                  className="absolute border-2 border-red-500 bg-red-500/20 hover:bg-red-500/40 cursor-pointer transition-all"
                  style={calculateBoxStyle(det.box)}
                  onClick={() => getExplanation(det)}
                >
                  <div className="absolute -top-8 left-1/2 -translate-x-1/2 bg-red-600 text-white text-xs px-2 py-1 rounded whitespace-nowrap">
                    {det.label} ({(det.confidence * 100).toFixed(0)}%)
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Camera Controls */}
          {!imgSrc && (
            <button
              onClick={capture}
              className="absolute bottom-6 left-1/2 -translate-x-1/2 bg-white/90 p-4 rounded-full shadow-lg hover:scale-105 transition-all text-teal-600"
            >
              <Camera size={32} />
            </button>
          )}

          {/* Reset Button */}
          {imgSrc && (
            <button
              onClick={() => setImgSrc(null)}
              className="absolute top-4 right-4 bg-black/50 text-white p-2 rounded-full hover:bg-black/70"
            >
              <X size={20} />
            </button>
          )}
        </div>

        {/* Right: Controls & Results */}
        <div className="w-full md:w-1/3 p-6 flex flex-col gap-4 border-l border-slate-100">

          <div className="space-y-4">
            <label className="flex items-center gap-2 cursor-pointer bg-slate-100 p-3 rounded-lg hover:bg-slate-200 transition-colors">
              <Upload size={20} className="text-slate-600" />
              <span className="text-sm font-medium">Wgraj zdjęcie z dysku</span>
              <input type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
            </label>

            {imgSrc && (
              <button
                onClick={analyzeImage}
                disabled={loading}
                className="w-full py-3 bg-teal-600 hover:bg-teal-700 text-white rounded-lg font-semibold shadow-md disabled:opacity-50 flex items-center justify-center gap-2"
              >
                {loading ? <Loader2 className="animate-spin" /> : "Analizuj obraz"}
              </button>
            )}
          </div>

          <div className="flex-1 overflow-y-auto mt-4">
            <h3 className="font-semibold text-slate-700 mb-2 border-b pb-2">Wyniki analizy</h3>

            {detections.length === 0 && !loading && (
              <p className="text-sm text-slate-400 italic">Brak wykrytych zmian lub nie przeprowadzono analizy.</p>
            )}

            <div className="space-y-3">
              {detections.map((det, idx) => (
                <div
                  key={idx}
                  onClick={() => getExplanation(det)}
                  className={`p-3 rounded-lg border cursor-pointer transition-all ${selectedDetection === det ? 'border-teal-500 bg-teal-50' : 'border-slate-200 hover:border-teal-300'}`}
                >
                  <div className="flex justify-between items-center mb-1">
                    <span className="font-bold text-slate-800 capitalize">{det.label}</span>
                    <span className="text-xs bg-slate-200 px-2 py-0.5 rounded text-slate-600">
                      {(det.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 flex items-center gap-1">
                    <MapPin size={12} /> Kliknij aby zobaczyć opis
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* AI Explanation Box */}
          {selectedDetection && (
            <div className="mt-auto bg-blue-50 p-4 rounded-xl border border-blue-100 animate-in fade-in slide-in-from-bottom-4">
              <div className="flex items-center gap-2 mb-2">
                <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse"></div>
                <h4 className="font-semibold text-blue-800">Asystent AI</h4>
              </div>
              {explaining ? (
                <div className="space-y-2">
                  <div className="h-2 bg-blue-200 rounded w-3/4 animate-pulse"></div>
                  <div className="h-2 bg-blue-200 rounded w-1/2 animate-pulse"></div>
                </div>
              ) : (
                <div>
                  <p className="text-sm text-blue-900 leading-relaxed">
                    {explanation || "Błąd generowania opisu."}
                  </p>

                  {/* DocPlanner Link */}
                  <a
                    href={`https://www.znanylekarz.pl/szukaj?q=dermatolog`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="block mt-3 text-center py-2 bg-blue-600 text-white text-xs font-bold rounded hover:bg-blue-700 transition-colors"
                  >
                    Umów wizytę (ZnanyLekarz)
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

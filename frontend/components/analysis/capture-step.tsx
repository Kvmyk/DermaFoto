'use client';

import { useCallback, useRef, useState } from 'react';
import type { DragEvent, ChangeEvent } from 'react';
import Webcam from 'react-webcam';
import { Camera, CameraOff, ImageUp, Minus, Plus } from 'lucide-react';
import { useCameraZoom } from '@/hooks/use-camera-zoom';
import { GUIDE_FRAME_RATIO, cropToGuideFrame, readImageFile } from '@/lib/capture';
import { AbcdeGuide } from './abcde-guide';

const PHOTO_TIPS = [
  'Trzymaj aparat 10–15 cm od skóry, prostopadle do zmiany.',
  'Umieść zmianę w środku ramki. Zdjęcie zostanie do niej przycięte.',
  'Zadbaj o równomierne, dzienne światło bez cieni i odblasków.',
  'Usuń włosy, kosmetyki i opatrunki z okolicy zmiany.',
];

type CameraState = 'pending' | 'ready' | 'unavailable';

interface CaptureStepProps {
  onImageSelected: (imageDataUrl: string) => void;
}

export function CaptureStep({ onImageSelected }: CaptureStepProps) {
  const webcamRef = useRef<Webcam>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const [cameraState, setCameraState] = useState<CameraState>('pending');
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const { zoom, range, setZoom, attachStream } = useCameraZoom();

  const handleUserMedia = useCallback(
    (stream: MediaStream) => {
      attachStream(stream);
      setCameraState('ready');
    },
    [attachStream],
  );

  const capture = useCallback(async () => {
    const screenshot = webcamRef.current?.getScreenshot();
    const viewport = viewportRef.current;
    if (!screenshot || !viewport) return;
    try {
      onImageSelected(await cropToGuideFrame(screenshot, viewport.clientWidth, viewport.clientHeight));
    } catch (error) {
      setUploadError((error as Error).message);
    }
  }, [onImageSelected]);

  const acceptFile = useCallback(
    async (file: File | undefined) => {
      if (!file) return;
      setUploadError(null);
      try {
        onImageSelected(await readImageFile(file));
      } catch (error) {
        setUploadError((error as Error).message);
      }
    },
    [onImageSelected],
  );

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    void acceptFile(event.target.files?.[0]);
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragActive(false);
    void acceptFile(event.dataTransfer.files?.[0]);
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <section aria-label="Aparat" className="self-start overflow-hidden rounded-lg border border-line bg-surface">
        <div ref={viewportRef} className="relative aspect-[3/4] overflow-hidden bg-[#0e1213] sm:aspect-[4/3]">
          {cameraState !== 'unavailable' && (
            <Webcam
              audio={false}
              ref={webcamRef}
              screenshotFormat="image/jpeg"
              screenshotQuality={0.95}
              forceScreenshotSourceSize
              className="h-full w-full object-cover"
              videoConstraints={{ facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1440 } }}
              onUserMedia={handleUserMedia}
              onUserMediaError={() => setCameraState('unavailable')}
            />
          )}

          {cameraState === 'ready' && <GuideFrame />}

          {cameraState === 'pending' && (
            <p className="absolute inset-0 flex items-center justify-center px-6 text-center text-sm text-white/60">
              Uruchamianie aparatu…
            </p>
          )}

          {cameraState === 'unavailable' && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-8 text-center">
              <CameraOff className="text-white/50" size={32} strokeWidth={1.5} />
              <p className="text-sm font-medium text-white/85">Aparat jest niedostępny</p>
              <p className="max-w-xs text-sm text-white/55">
                Zezwól przeglądarce na dostęp do aparatu (wymaga HTTPS lub localhost) albo prześlij
                zdjęcie z urządzenia.
              </p>
            </div>
          )}

          {cameraState === 'ready' && range && (
            <div className="absolute right-3 top-3 flex items-center gap-1 rounded-md bg-black/55 p-1 text-white backdrop-blur-sm">
              <button
                type="button"
                onClick={() => setZoom(zoom - range.step * 5)}
                className="flex h-9 w-9 items-center justify-center rounded hover:bg-white/10"
                aria-label="Oddal"
              >
                <Minus size={16} />
              </button>
              <span className="w-12 text-center font-mono text-xs tabular-nums">{zoom.toFixed(1)}×</span>
              <button
                type="button"
                onClick={() => setZoom(zoom + range.step * 5)}
                className="flex h-9 w-9 items-center justify-center rounded hover:bg-white/10"
                aria-label="Przybliż"
              >
                <Plus size={16} />
              </button>
            </div>
          )}
        </div>

        <div className="flex items-center justify-between gap-4 border-t border-line px-4 py-3">
          <p className="text-sm text-ink-muted">
            {cameraState === 'ready' ? 'Wyceluj zmianę w ramkę i wykonaj zdjęcie.' : 'Możesz też przesłać gotowe zdjęcie.'}
          </p>
          <button
            type="button"
            onClick={() => void capture()}
            disabled={cameraState !== 'ready'}
            className="flex h-14 w-14 shrink-0 items-center justify-center rounded-full border-4 border-brand-soft bg-brand text-white shadow-sm transition-colors hover:bg-brand-strong disabled:border-line disabled:bg-line-strong"
            aria-label="Wykonaj zdjęcie"
          >
            <Camera size={22} />
          </button>
        </div>
      </section>

      <div className="space-y-4">
        <label
          onDragOver={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={`flex cursor-pointer flex-col items-center gap-2 rounded-lg border border-dashed px-5 py-6 text-center transition-colors ${
            dragActive ? 'border-brand bg-brand-soft' : 'border-line-strong bg-surface hover:border-brand hover:bg-surface-muted'
          }`}
        >
          <ImageUp className="text-brand" size={24} strokeWidth={1.75} />
          <span className="text-sm font-medium text-ink">Prześlij zdjęcie z urządzenia</span>
          <span className="text-xs text-ink-subtle">JPEG, PNG lub WebP · do 15 MB · przeciągnij lub wybierz</span>
          <input type="file" accept="image/jpeg,image/png,image/webp" className="sr-only" onChange={handleInputChange} />
        </label>
        {uploadError && (
          <p role="alert" className="rounded-md border border-risk-high/30 bg-risk-high-soft px-3 py-2 text-sm text-risk-high">
            {uploadError}
          </p>
        )}

        <section className="rounded-lg border border-line bg-surface p-5">
          <h2 className="text-sm font-semibold text-ink">Jak wykonać wiarygodne zdjęcie</h2>
          <ol className="mt-3 space-y-2.5">
            {PHOTO_TIPS.map((tip, index) => (
              <li key={tip} className="flex gap-3 text-sm text-ink-muted">
                <span className="font-mono text-xs leading-5 text-ink-subtle">{String(index + 1).padStart(2, '0')}</span>
                {tip}
              </li>
            ))}
          </ol>
        </section>

        <AbcdeGuide />
      </div>
    </div>
  );
}

function GuideFrame() {
  const side = `${GUIDE_FRAME_RATIO * 100}cqmin`;
  const corner = 'absolute h-6 w-6 border-white';

  return (
    <div className="pointer-events-none absolute inset-0 [container-type:size]" aria-hidden>
      <div
        className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-sm shadow-[0_0_0_9999px_rgba(0,0,0,0.38)]"
        style={{ width: side, height: side }}
      >
        <span className={`${corner} left-0 top-0 border-l-2 border-t-2`} />
        <span className={`${corner} right-0 top-0 border-r-2 border-t-2`} />
        <span className={`${corner} bottom-0 left-0 border-b-2 border-l-2`} />
        <span className={`${corner} bottom-0 right-0 border-b-2 border-r-2`} />
        <span className="absolute left-1/2 top-1/2 h-4 w-px -translate-x-1/2 -translate-y-1/2 bg-white/60" />
        <span className="absolute left-1/2 top-1/2 h-px w-4 -translate-x-1/2 -translate-y-1/2 bg-white/60" />
      </div>
    </div>
  );
}

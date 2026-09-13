'use client';

import { useCallback, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import Webcam from 'react-webcam';
import { Camera, CameraOff, ImageUp, Minus, Plus } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useCameraZoom } from '@/hooks/use-camera-zoom';
import { GUIDE_FRAME_RATIO, cropToGuideFrame, readImageFile } from '@/lib/capture';
import { AbcdeGuide } from './abcde-guide';

const PHOTO_TIPS = [
  'Trzymaj telefon ok. 10-15 cm od skóry, na wprost zmiany.',
  'Ustaw zmianę w środku ramki. Do analizy trafi tylko to, co jest w ramce.',
  'Najlepiej sprawdza się światło dzienne. Unikaj cieni i lampy błyskowej.',
  'Jeśli możesz, odsuń włosy i zmyj krem albo makijaż z tego miejsca.',
];

type CameraState = 'pending' | 'ready' | 'unavailable';

interface CaptureStepProps {
  onImageSelected: (imageDataUrl: string) => void;
}

export function CaptureStep({ onImageSelected }: CaptureStepProps) {
  const webcamRef = useRef<Webcam>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [cameraState, setCameraState] = useState<CameraState>('pending');
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const { zoom, range, setZoom, attachStream } = useCameraZoom();

  const cameraReady = cameraState === 'ready';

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
    setError(null);
    try {
      onImageSelected(await cropToGuideFrame(screenshot, viewport.clientWidth, viewport.clientHeight));
    } catch (caught) {
      setError((caught as Error).message);
    }
  }, [onImageSelected]);

  const acceptFile = useCallback(
    async (file: File | undefined) => {
      if (!file) return;
      setError(null);
      try {
        onImageSelected(await readImageFile(file));
      } catch (caught) {
        setError((caught as Error).message);
      }
    },
    [onImageSelected],
  );

  const openFilePicker = () => fileInputRef.current?.click();

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    void acceptFile(event.target.files?.[0]);
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLElement>) => {
    event.preventDefault();
    setDragActive(false);
    void acceptFile(event.dataTransfer.files?.[0]);
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="sr-only"
        tabIndex={-1}
        aria-hidden
        onChange={handleInputChange}
      />

      <section
        aria-label="Aparat"
        onDragOver={(event) => {
          event.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        className={`relative self-start overflow-hidden rounded-lg border bg-surface ${dragActive ? 'border-brand ring-2 ring-brand' : 'border-line'}`}
      >
        <div ref={viewportRef} className="relative aspect-square overflow-hidden bg-[#0e1213] sm:aspect-[4/3]">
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

          {cameraReady && <GuideFrame />}

          {cameraState === 'pending' && (
            <p className="absolute inset-0 flex items-center justify-center px-6 text-center text-sm text-white/60">
              Uruchamiamy aparat...
            </p>
          )}

          {cameraState === 'unavailable' && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-8 text-center">
              <CameraOff className="text-white/50" size={32} strokeWidth={1.5} />
              <p className="text-base font-medium text-white/90">Nie mamy dostępu do aparatu</p>
              <p className="max-w-xs text-sm text-white/60">
                Zezwól przeglądarce na użycie aparatu albo po prostu wybierz zdjęcie z galerii.
              </p>
            </div>
          )}

          {cameraReady && range && (
            <div className="absolute right-3 top-3 flex items-center gap-1 rounded-md bg-black/55 p-1 text-white backdrop-blur-sm">
              <button
                type="button"
                onClick={() => setZoom(zoom - range.step * 5)}
                className="flex h-10 w-10 items-center justify-center rounded hover:bg-white/10"
                aria-label="Oddal"
              >
                <Minus size={18} />
              </button>
              <span className="w-12 text-center font-mono text-xs tabular-nums">{zoom.toFixed(1)}x</span>
              <button
                type="button"
                onClick={() => setZoom(zoom + range.step * 5)}
                className="flex h-10 w-10 items-center justify-center rounded hover:bg-white/10"
                aria-label="Przybliż"
              >
                <Plus size={18} />
              </button>
            </div>
          )}

          {dragActive && (
            <div className="absolute inset-0 flex items-center justify-center bg-brand/80 text-lg font-medium text-white">
              Upuść zdjęcie tutaj
            </div>
          )}
        </div>

        {/* Tablet and desktop: large actions right under the camera. */}
        <div className="hidden gap-3 p-4 sm:grid sm:grid-cols-2">
          <Button size="xl" onClick={() => void capture()} disabled={!cameraReady}>
            <Camera size={22} />
            Zrób zdjęcie
          </Button>
          <Button size="xl" variant={cameraReady ? 'secondary' : 'primary'} onClick={openFilePicker}>
            <ImageUp size={22} />
            Wybierz z urządzenia
          </Button>
          <p className="col-span-2 text-center text-xs text-ink-subtle">
            Możesz też przeciągnąć zdjęcie prosto na podgląd aparatu.
          </p>
        </div>
      </section>

      {error && (
        <p role="alert" className="rounded-md border border-risk-high/30 bg-risk-high-soft px-3 py-2 text-sm text-risk-high lg:col-start-1">
          {error}
        </p>
      )}

      <div className="space-y-4 lg:col-start-2 lg:row-start-1">
        <section className="rounded-lg border border-line bg-surface p-5">
          <h2 className="text-base font-semibold text-ink">Jak zrobić dobre zdjęcie</h2>
          <ol className="mt-3 space-y-2.5">
            {PHOTO_TIPS.map((tip, index) => (
              <li key={tip} className="flex gap-3 text-sm text-ink-muted">
                <span className="font-mono text-xs leading-5 text-ink-subtle">{index + 1}.</span>
                {tip}
              </li>
            ))}
          </ol>
        </section>

        <AbcdeGuide />
      </div>

      {/* Phone: fixed action bar in thumb reach, like a native camera app. */}
      <div
        data-mobile-actions
        className="fixed inset-x-0 bottom-0 z-30 border-t border-line bg-surface/95 backdrop-blur sm:hidden"
      >
        <div className="mx-auto grid max-w-md grid-cols-[1fr_auto_1fr] items-end px-6 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-3">
          {cameraReady ? (
            <>
              <button
                type="button"
                onClick={openFilePicker}
                className="flex flex-col items-center gap-1 justify-self-start text-ink"
              >
                <span className="flex h-14 w-14 items-center justify-center rounded-xl border border-line-strong bg-surface">
                  <ImageUp size={24} />
                </span>
                <span className="text-xs font-medium">Galeria</span>
              </button>
              <button type="button" onClick={() => void capture()} className="flex flex-col items-center gap-1 text-ink">
                <span className="flex h-[76px] w-[76px] items-center justify-center rounded-full bg-brand text-white shadow-md ring-4 ring-brand-soft active:scale-95">
                  <Camera size={30} />
                </span>
                <span className="text-xs font-medium">Zrób zdjęcie</span>
              </button>
              <span aria-hidden />
            </>
          ) : (
            <button
              type="button"
              onClick={openFilePicker}
              className="col-span-3 flex h-14 items-center justify-center gap-2 rounded-lg bg-brand text-base font-medium text-white shadow-md active:scale-[0.98]"
            >
              <ImageUp size={22} />
              Wybierz zdjęcie z galerii
            </button>
          )}
        </div>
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

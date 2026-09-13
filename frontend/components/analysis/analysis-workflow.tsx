'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { AnalysisError, analyzeImage } from '@/lib/api';
import type { AnalysisResponse, WorkflowStep } from '@/lib/types';
import { CaptureStep } from './capture-step';
import { ReportStep } from './report-step';
import { ReviewStep } from './review-step';
import { StepIndicator } from './step-indicator';

const STEP_COPY: Record<WorkflowStep, { title: string; lead: string }> = {
  capture: {
    title: 'Zrób zdjęcie zmiany',
    lead: 'Skieruj aparat na pieprzyk lub inną zmianę na skórze albo wybierz zdjęcie z galerii. Jeśli na zdjęciu jest kilka zmian, ocenimy każdą.',
  },
  review: {
    title: 'Sprawdź, czy zdjęcie jest dobre',
    lead: 'Ostre i dobrze oświetlone zdjęcie to podstawa wiarygodnego wyniku.',
  },
  report: {
    title: 'Wynik analizy',
    lead: 'To wstępna ocena, a nie diagnoza. Kliknij zmianę na zdjęciu albo jej opis, żeby ją podświetlić.',
  },
};

interface AnalysisState {
  imageSrc: string | null;
  result: AnalysisResponse | null;
  generatedAt: Date | null;
}

const INITIAL_STATE: AnalysisState = { imageSrc: null, result: null, generatedAt: null };

export function AnalysisWorkflow() {
  const [state, setState] = useState<AnalysisState>(INITIAL_STATE);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  const step: WorkflowStep = !state.imageSrc ? 'capture' : !state.result ? 'review' : 'report';

  const isFirstRender = useRef(true);
  useEffect(() => {
    if (isFirstRender.current) {
      isFirstRender.current = false;
      return;
    }
    headingRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, [step]);

  const selectImage = useCallback((imageSrc: string) => {
    setError(null);
    setState({ imageSrc, result: null, generatedAt: null });
  }, []);

  const restart = useCallback(() => {
    setError(null);
    setState(INITIAL_STATE);
  }, []);

  const runAnalysis = useCallback(async () => {
    if (!state.imageSrc) return;
    setLoading(true);
    setError(null);
    try {
      const result = await analyzeImage(state.imageSrc);
      setState((current) => ({ ...current, result, generatedAt: new Date() }));
    } catch (caught) {
      setError(caught instanceof AnalysisError ? caught.message : 'Coś poszło nie tak. Spróbuj ponownie.');
    } finally {
      setLoading(false);
    }
  }, [state.imageSrc]);

  return (
    <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
      <div className="mb-6 flex flex-col gap-4 border-b border-line pb-6 md:flex-row md:items-end md:justify-between">
        <div className="max-w-2xl">
          <h1 ref={headingRef} tabIndex={-1} className="text-2xl font-semibold tracking-tight text-ink outline-none sm:text-[28px]">
            {STEP_COPY[step].title}
          </h1>
          <p className="mt-2 text-[15px] leading-relaxed text-ink-muted">{STEP_COPY[step].lead}</p>
        </div>
        <StepIndicator current={step} />
      </div>

      {step === 'capture' && <CaptureStep onImageSelected={selectImage} />}
      {step === 'review' && state.imageSrc && (
        <ReviewStep
          imageSrc={state.imageSrc}
          loading={loading}
          error={error}
          onAnalyze={() => void runAnalysis()}
          onRetake={restart}
        />
      )}
      {step === 'report' && state.imageSrc && state.result && state.generatedAt && (
        <ReportStep
          imageSrc={state.imageSrc}
          result={state.result}
          generatedAt={state.generatedAt}
          onRestart={restart}
        />
      )}
    </div>
  );
}

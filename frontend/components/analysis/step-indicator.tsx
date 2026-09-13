import { Check } from 'lucide-react';
import type { WorkflowStep } from '@/lib/types';

const STEPS: { id: WorkflowStep; label: string }[] = [
  { id: 'capture', label: 'Zdjęcie' },
  { id: 'review', label: 'Weryfikacja' },
  { id: 'report', label: 'Raport' },
];

interface StepIndicatorProps {
  current: WorkflowStep;
}

export function StepIndicator({ current }: StepIndicatorProps) {
  const currentIndex = STEPS.findIndex((step) => step.id === current);

  return (
    <ol className="flex items-center gap-2 text-sm" aria-label="Postęp analizy">
      {STEPS.map((step, index) => {
        const done = index < currentIndex;
        const active = index === currentIndex;
        return (
          <li key={step.id} className="flex items-center gap-2">
            <span
              aria-current={active ? 'step' : undefined}
              className={`flex h-6 w-6 items-center justify-center rounded-full text-xs font-semibold ${
                active
                  ? 'bg-brand text-white'
                  : done
                    ? 'bg-brand-soft text-brand'
                    : 'border border-line-strong text-ink-subtle'
              }`}
            >
              {done ? <Check size={13} strokeWidth={3} /> : index + 1}
            </span>
            <span className={active ? 'font-medium text-ink' : 'hidden text-ink-subtle sm:inline'}>
              {step.label}
            </span>
            {index < STEPS.length - 1 && <span className="h-px w-6 bg-line-strong sm:w-10" aria-hidden />}
          </li>
        );
      })}
    </ol>
  );
}

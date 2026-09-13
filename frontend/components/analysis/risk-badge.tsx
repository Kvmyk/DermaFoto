import { RISK_INFO } from '@/lib/lesion-classes';
import type { RiskLevel } from '@/lib/types';

const BADGE_CLASSES: Record<RiskLevel, string> = {
  high: 'bg-risk-high-soft text-risk-high',
  moderate: 'bg-risk-moderate-soft text-risk-moderate',
  low: 'bg-risk-low-soft text-risk-low',
};

const DOT_CLASSES: Record<RiskLevel, string> = {
  high: 'bg-risk-high',
  moderate: 'bg-risk-moderate',
  low: 'bg-risk-low',
};

export function RiskBadge({ risk }: { risk: RiskLevel }) {
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-medium ${BADGE_CLASSES[risk]}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${DOT_CLASSES[risk]}`} aria-hidden />
      {RISK_INFO[risk].label}
    </span>
  );
}

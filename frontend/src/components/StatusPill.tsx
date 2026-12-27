import type { ReactNode } from 'react';

export type PillTone = 'neutral' | 'brand' | 'ok' | 'warn' | 'danger' | 'info';

const TONE_CLASSES: Record<PillTone, string> = {
  neutral: 'bg-[#F3F4F6] text-[#374151] border-[#E5E7EB]',
  brand: 'bg-[#EBF4F6] text-[#0F4C5C] border-[#C5DFE5]',
  ok: 'bg-[#ECFDF5] text-[#065F46] border-[#A7F3D0]',
  warn: 'bg-[#FFFBEB] text-[#92400E] border-[#FDE68A]',
  danger: 'bg-[#FEF2F2] text-[#991B1B] border-[#FECACA]',
  info: 'bg-[#EFF6FF] text-[#1E40AF] border-[#BFDBFE]',
};

export function StatusPill({
  children,
  tone = 'neutral',
  className = '',
}: {
  children: ReactNode;
  tone?: PillTone;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium leading-4 whitespace-nowrap ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function toneForDecision(decision: string): PillTone {
  switch (decision) {
    case 'route':
      return 'ok';
    case 'needs_arguments':
    case 'clarify':
      return 'warn';
    case 'abstain':
    case 'no_tool':
    case 'multi_intent_defer':
      return 'danger';
    default:
      return 'neutral';
  }
}

export function toneForRisk(risk: string): PillTone {
  switch (risk) {
    case 'low':
    case 'read_only':
      return 'ok';
    case 'medium':
      return 'warn';
    case 'high':
    case 'critical':
      return 'danger';
    default:
      return 'neutral';
  }
}

export function toneForExecutionStatus(status: string): PillTone {
  switch (status) {
    case 'success':
      return 'ok';
    case 'dry_run_preview':
      return 'info';
    case 'confirmation_required':
    case 'needs_arguments':
      return 'warn';
    case 'permission_denied':
    case 'confirmation_expired':
    case 'confirmation_invalid':
    case 'validation_failure':
    case 'business_rule_violation':
    case 'resource_conflict':
    case 'resource_not_found':
    case 'unsupported_execution':
    case 'internal_error':
    case 'abstained':
      return 'danger';
    default:
      return 'neutral';
  }
}

import { CheckCircle2, CircleDashed, MinusCircle, ShieldAlert, XCircle } from 'lucide-react';

export type StageState = 'completed' | 'skipped' | 'warning' | 'blocked' | 'pending';

export interface PipelineStage {
  id: string;
  label: string;
  state: StageState;
  detail: string;
}

const STATE_STYLES: Record<StageState, { box: string; icon: typeof CheckCircle2; text: string }> = {
  completed: {
    box: 'border-[#A7F3D0] bg-[#ECFDF5]',
    icon: CheckCircle2,
    text: 'text-[#065F46]',
  },
  warning: {
    box: 'border-[#FDE68A] bg-[#FFFBEB]',
    icon: ShieldAlert,
    text: 'text-[#92400E]',
  },
  blocked: {
    box: 'border-[#FECACA] bg-[#FEF2F2]',
    icon: XCircle,
    text: 'text-[#991B1B]',
  },
  skipped: {
    box: 'border-[#E2E6EC] bg-[#F9FAFB]',
    icon: MinusCircle,
    text: 'text-[#6B7280]',
  },
  pending: {
    box: 'border-[#E2E6EC] bg-[#FFFFFF]',
    icon: CircleDashed,
    text: 'text-[#9CA3AF]',
  },
};

export function PipelineStrip({ stages }: { stages: PipelineStage[] }) {
  return (
    <div className="panel p-3.5" aria-label="Decision pipeline status">
      <div className="flex items-center justify-between mb-2.5">
        <h2 className="text-[11.5px] font-semibold uppercase tracking-wider text-[#4B5563]">
          Decision Pipeline
        </h2>
        <div className="hidden sm:flex items-center gap-3 text-[10.5px] text-[#6B7280]">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-[#0F766E]" /> Completed
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-[#B45309]" /> Action needed
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-[#B91C1C]" /> Blocked
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-[#9CA3AF]" /> Skipped
          </span>
        </div>
      </div>

      <ol className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-2">
        {stages.map((stage, idx) => {
          const style = STATE_STYLES[stage.state];
          const Icon = style.icon;
          return (
            <li
              key={stage.id}
              className={`rounded-md border px-2.5 py-2 transition-colors ${style.box}`}
              title={`${stage.label}: ${stage.detail}`}
            >
              <div className="flex items-center justify-between gap-1 mb-1">
                <span className="text-[10px] font-mono text-[#6B7280]">{idx + 1}</span>
                <Icon className={`h-3.5 w-3.5 shrink-0 ${style.text}`} />
              </div>
              <div className={`text-[11.5px] font-semibold leading-tight ${style.text}`}>
                {stage.label}
              </div>
              <div className="mt-0.5 text-[10px] text-[#4B5563] truncate">{stage.detail}</div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

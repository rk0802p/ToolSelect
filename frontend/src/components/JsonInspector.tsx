import { useState } from 'react';
import { Check, ChevronDown, ChevronRight, Copy } from 'lucide-react';

export function JsonInspector({
  title,
  data,
  defaultOpen = false,
  maxHeightClass = 'max-h-96',
}: {
  title: string;
  data: unknown;
  defaultOpen?: boolean;
  maxHeightClass?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const [copied, setCopied] = useState(false);

  const jsonText = JSON.stringify(data, null, 2);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(jsonText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <div className="panel overflow-hidden">
      <div className="flex items-center justify-between px-3.5 py-2.5 bg-[#F9FAFB] border-b border-[#E2E6EC]">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="flex items-center gap-1.5 text-xs font-semibold text-[#374151] hover:text-[#111827] cursor-pointer"
          aria-expanded={open}
        >
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          {title}
        </button>
        {open && (
          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium text-[#4B5563] hover:bg-[#E5E7EB] hover:text-[#111827] cursor-pointer"
          >
            {copied ? <Check className="h-3 w-3 text-[#0F766E]" /> : <Copy className="h-3 w-3" />}
            {copied ? 'Copied' : 'Copy JSON'}
          </button>
        )}
      </div>
      {open && (
        <pre
          className={`overflow-auto p-3.5 text-[11.5px] leading-relaxed font-mono text-[#1F2937] bg-[#FFFFFF] ${maxHeightClass}`}
        >
          {jsonText}
        </pre>
      )}
    </div>
  );
}

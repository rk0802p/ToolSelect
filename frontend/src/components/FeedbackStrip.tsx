import { useState } from 'react';
import { CheckCircle2, Flag } from 'lucide-react';
import { ApiClientError, toolselectApi } from '../api/client';
import { useAuth } from '../context/AuthContext';

export function FeedbackStrip({
  correlationId,
  requestExcerpt,
  predictedToolId,
}: {
  correlationId: string;
  requestExcerpt: string;
  predictedToolId: string | null;
}) {
  const { token, isExpired } = useAuth();
  const [open, setOpen] = useState(false);
  const [feedbackType, setFeedbackType] = useState('correct_tool_selection');
  const [expectedToolId, setExpectedToolId] = useState('');
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [doneMsg, setDoneMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!token || isExpired) {
    return null;
  }

  const handleSubmit = async () => {
    setSubmitting(true);
    setErrorMsg(null);
    setDoneMsg(null);
    try {
      const res = await toolselectApi.submitFeedback(
        {
          feedback_type: feedbackType,
          request_excerpt: requestExcerpt,
          correlation_id: correlationId,
          predicted_tool_id: predictedToolId,
          expected_tool_id: expectedToolId.trim() || null,
          notes: notes.trim() || null,
          source_kind: 'user_submitted',
        },
        token,
      );
      setDoneMsg(`Recorded feedback ${res.feedback.feedback_id} (review required; not human-verified).`);
      setOpen(false);
      setExpectedToolId('');
      setNotes('');
    } catch (err) {
      setErrorMsg(err instanceof ApiClientError ? err.message : 'Failed to submit feedback.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="rounded-lg border border-[#E2E6EC] bg-white p-3.5 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[12px] text-[#374151]">
          <Flag className="h-3.5 w-3.5 text-[#0F4C5C]" />
          <span className="font-medium">Report prediction feedback</span>
          <span className="hidden sm:inline text-[#6B7280] text-[11px]">
            Redacted before storage; never auto-trains models
          </span>
        </div>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="rounded-md border border-[#E2E6EC] bg-[#F9FAFB] px-2.5 py-1 text-[11.5px] font-medium text-[#111827] hover:bg-[#F3F4F6] cursor-pointer"
        >
          {open ? 'Close' : 'Submit Feedback'}
        </button>
      </div>

      {doneMsg && (
        <div className="flex items-center gap-1.5 text-[11.5px] text-[#065F46]">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span>{doneMsg}</span>
        </div>
      )}

      {errorMsg && <div className="text-[11.5px] text-[#991B1B]">{errorMsg}</div>}

      {open && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1 border-t border-[#F3F4F6]">
          <select
            value={feedbackType}
            onChange={(e) => setFeedbackType(e.target.value)}
            className="rounded-md border border-[#E2E6EC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
            aria-label="Feedback type"
          >
            <option value="correct_tool_selection">correct_tool_selection</option>
            <option value="incorrect_tool_selection">incorrect_tool_selection</option>
            <option value="unnecessary_abstention">unnecessary_abstention</option>
            <option value="incorrect_clarification">incorrect_clarification</option>
            <option value="argument_extraction_error">argument_extraction_error</option>
            <option value="unexpected_execution_behavior">unexpected_execution_behavior</option>
          </select>
          <input
            type="text"
            value={expectedToolId}
            onChange={(e) => setExpectedToolId(e.target.value)}
            placeholder="Expected tool_id (optional)"
            className="rounded-md border border-[#E2E6EC] bg-white px-2.5 py-1.5 text-[12px] font-mono text-[#111827]"
          />
          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional review note (redacted automatically)"
            className="sm:col-span-2 rounded-md border border-[#E2E6EC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
          />
          <div className="sm:col-span-2 flex justify-end">
            <button
              type="button"
              disabled={submitting}
              onClick={() => void handleSubmit()}
              className="rounded-md bg-[#0F4C5C] px-3 py-1.5 text-[12px] font-semibold text-white hover:bg-[#0B3A46] disabled:opacity-50 cursor-pointer"
            >
              {submitting ? 'Submitting…' : 'Send to Review Queue'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

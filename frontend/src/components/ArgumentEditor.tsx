import { useState } from 'react';
import { AlertTriangle, CheckCircle2, RefreshCw, Sparkles, UserCog } from 'lucide-react';
import type {
  ExtractionResult,
  SchemaProperty,
  ToolRequirementsResponse,
  ValidationResult,
} from '../api/types';
import { StatusPill } from './StatusPill';

interface ArgumentEditorProps {
  requirements: ToolRequirementsResponse | null;
  extraction: ExtractionResult | null;
  editedArgs: Record<string, unknown>;
  userEditedFields: Set<string>;
  validation: ValidationResult | null;
  validating: boolean;
  onChangeArg: (field: string, value: unknown) => void;
  onRemoveArg: (field: string) => void;
  onRevalidate: () => void;
}

function getPropertyType(prop: SchemaProperty | undefined): string {
  if (!prop?.type) return 'string';
  if (Array.isArray(prop.type)) {
    return prop.type.find((t) => t !== 'null') ?? prop.type[0] ?? 'string';
  }
  return prop.type;
}

function formatInputValue(value: unknown, type: string): string {
  if (value === undefined || value === null) return '';
  if (type === 'object' || type === 'array') {
    return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
  }
  return String(value);
}

export function ArgumentEditor({
  requirements,
  extraction,
  editedArgs,
  userEditedFields,
  validation,
  validating,
  onChangeArg,
  onRemoveArg,
  onRevalidate,
}: ArgumentEditorProps) {
  const [jsonDrafts, setJsonDrafts] = useState<Record<string, string>>({});
  const [jsonErrors, setJsonErrors] = useState<Record<string, string>>({});

  if (!requirements && !extraction) {
    return null;
  }

  const schemaProps = requirements?.argument_schema.properties ?? {};
  const requiredSet = new Set(requirements?.required_arguments ?? []);
  const allFieldNames = Array.from(
    new Set([
      ...(requirements?.required_arguments ?? []),
      ...(requirements?.optional_arguments ?? []),
      ...Object.keys(editedArgs),
    ]),
  );

  const evidenceByField = new Map(
    (extraction?.evidence ?? []).map((ev) => [ev.field_name, ev]),
  );
  const missingSet = new Set([
    ...(validation?.missing_required ?? extraction?.missing_fields ?? []),
  ]);
  const activeValidation = validation ?? extraction?.validation ?? null;

  return (
    <div className="panel overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-[#E2E6EC] bg-[#F9FAFB]">
        <div className="flex items-center gap-2">
          <h3 className="text-[13px] font-semibold text-[#111827]">
            Argument Inspection &amp; Schema Validation
          </h3>
          {activeValidation && (
            <StatusPill tone={activeValidation.is_execution_ready ? 'ok' : 'warn'}>
              {activeValidation.is_execution_ready ? (
                <CheckCircle2 className="h-3 w-3" />
              ) : (
                <AlertTriangle className="h-3 w-3" />
              )}
              {activeValidation.is_execution_ready ? 'Schema valid' : 'Needs attention'}
            </StatusPill>
          )}
        </div>
        <button
          type="button"
          onClick={onRevalidate}
          disabled={validating}
          className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1 text-[12px] font-medium text-[#111827] hover:bg-[#F3F4F6] disabled:opacity-60 cursor-pointer"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${validating ? 'animate-spin' : ''}`} />
          Revalidate Arguments
        </button>
      </div>

      {/* Clarification questions & conflicts */}
      {extraction &&
        (extraction.clarification_questions.length > 0 ||
          extraction.conflicts.length > 0 ||
          extraction.unresolved_relative_dates.length > 0) && (
          <div className="border-b border-[#E2E6EC] bg-[#FFFBEB] px-4 py-3 space-y-2 text-[12px] text-[#92400E]">
            {extraction.clarification_questions.length > 0 && (
              <div>
                <div className="font-semibold mb-1">Clarification required:</div>
                <ul className="list-disc pl-5 space-y-0.5">
                  {extraction.clarification_questions.map((q, i) => (
                    <li key={i}>{q}</li>
                  ))}
                </ul>
              </div>
            )}
            {extraction.conflicts.length > 0 && (
              <div>
                <div className="font-semibold mb-1">Conflicting values detected:</div>
                <ul className="list-disc pl-5 space-y-0.5">
                  {extraction.conflicts.map((c, i) => (
                    <li key={i}>
                      <span className="font-mono font-medium">{c.field_name}</span>: {c.reason} (
                      {c.values.map((v) => JSON.stringify(v)).join(' vs ')})
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {extraction.unresolved_relative_dates.length > 0 && (
              <div>
                <span className="font-semibold">Unresolved relative dates:</span>{' '}
                {extraction.unresolved_relative_dates.join(', ')} — supply an explicit ISO-8601
                reference datetime above or enter exact dates below.
              </div>
            )}
          </div>
        )}

      {/* Conditional requirements banner */}
      {requirements && requirements.conditional_requirements.length > 0 && (
        <div className="border-b border-[#E2E6EC] bg-[#EFF6FF] px-4 py-2 text-[11.5px] text-[#1E40AF]">
          <span className="font-semibold">Conditional requirement (anyOf):</span>{' '}
          Provide at least one group:{' '}
          {requirements.conditional_requirements
            .map((g) => {
              const req = (g as { required?: string[] }).required;
              return req ? `[${req.join(' + ')}]` : JSON.stringify(g);
            })
            .join(' OR ')}
        </div>
      )}

      {/* Fields table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-[12.5px]">
          <thead>
            <tr className="border-b border-[#E2E6EC] bg-[#F9FAFB] text-[11px] font-semibold uppercase tracking-wide text-[#6B7280]">
              <th className="px-4 py-2.5">Field</th>
              <th className="px-3 py-2.5">Type</th>
              <th className="px-3 py-2.5">Source</th>
              <th className="px-3 py-2.5 min-w-[230px]">Value</th>
              <th className="px-4 py-2.5">Evidence / Notes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E2E6EC]">
            {allFieldNames.map((field) => {
              const prop = schemaProps[field];
              const type = getPropertyType(prop);
              const isRequired = requiredSet.has(field);
              const isMissing = missingSet.has(field);
              const isUserEdited = userEditedFields.has(field);
              const ev = evidenceByField.get(field);
              const currentVal = editedArgs[field];
              const hasValue = currentVal !== undefined && currentVal !== null && currentVal !== '';

              const isUnknown = !(field in schemaProps);
              return (
                <tr key={field} className={isMissing && !hasValue ? 'bg-[#FFFBEB]/40' : 'bg-white'}>
                  <td className="px-4 py-2.5 align-top">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-mono text-[12px] font-medium text-[#111827]">
                        {field}
                      </span>
                      {isRequired && <StatusPill tone="danger">required</StatusPill>}
                      {isUnknown && <StatusPill tone="warn">unknown</StatusPill>}
                    </div>
                    {prop?.description && (
                      <p className="mt-0.5 text-[11px] text-[#6B7280] leading-snug max-w-[240px]">
                        {prop.description}
                      </p>
                    )}
                  </td>

                  <td className="px-3 py-2.5 align-top">
                    <span className="font-mono text-[11px] text-[#4B5563]">
                      {prop?.enum ? `enum(${prop.enum.length})` : type}
                    </span>
                  </td>

                  <td className="px-3 py-2.5 align-top">
                    {isUserEdited ? (
                      <StatusPill tone="info">
                        <UserCog className="h-3 w-3" /> User-edited
                      </StatusPill>
                    ) : ev ? (
                      <StatusPill tone="brand">
                        <Sparkles className="h-3 w-3" /> Extracted
                      </StatusPill>
                    ) : isMissing && !hasValue ? (
                      <StatusPill tone="warn">Missing</StatusPill>
                    ) : (
                      <span className="text-[11px] text-[#9CA3AF]">Unset</span>
                    )}
                  </td>

                  <td className="px-3 py-2.5 align-top">
                    {prop?.enum ? (
                      <select
                        aria-label={`Argument ${field}`}
                        value={hasValue ? String(currentVal) : ''}
                        onChange={(e) => {
                          if (e.target.value === '') onRemoveArg(field);
                          else {
                            const matched = prop.enum?.find((item) => String(item) === e.target.value);
                            onChangeArg(field, matched ?? e.target.value);
                          }
                        }}
                        className="w-full rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
                      >
                        <option value="">— select value —</option>
                        {prop.enum.map((opt) => (
                          <option key={String(opt)} value={String(opt)}>
                            {String(opt)}
                          </option>
                        ))}
                      </select>
                    ) : type === 'boolean' ? (
                      <select
                        aria-label={`Argument ${field}`}
                        value={currentVal === true ? 'true' : currentVal === false ? 'false' : ''}
                        onChange={(e) => {
                          if (e.target.value === '') onRemoveArg(field);
                          else onChangeArg(field, e.target.value === 'true');
                        }}
                        className="w-full rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
                      >
                        <option value="">— unset —</option>
                        <option value="true">true</option>
                        <option value="false">false</option>
                      </select>
                    ) : type === 'integer' || type === 'number' ? (
                      <input
                        type="number"
                        step={type === 'integer' ? '1' : 'any'}
                        aria-label={`Argument ${field}`}
                        value={hasValue ? String(currentVal) : ''}
                        placeholder={isRequired ? 'Required' : 'Optional'}
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === '') onRemoveArg(field);
                          else {
                            const parsed = type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
                            if (!Number.isNaN(parsed)) onChangeArg(field, parsed);
                          }
                        }}
                        className="w-full rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] font-mono text-[#111827]"
                      />
                    ) : type === 'object' || type === 'array' ? (
                      <div>
                        <textarea
                          rows={2}
                          aria-label={`Argument ${field}`}
                          value={jsonDrafts[field] ?? formatInputValue(currentVal, type)}
                          placeholder={type === 'array' ? '["item"]' : '{"key": "value"}'}
                          onChange={(e) => {
                            const raw = e.target.value;
                            setJsonDrafts((prev) => ({ ...prev, [field]: raw }));
                            if (!raw.trim()) {
                              setJsonErrors((prev) => {
                                const next = { ...prev };
                                delete next[field];
                                return next;
                              });
                              onRemoveArg(field);
                              return;
                            }
                            try {
                              const parsed = JSON.parse(raw) as unknown;
                              setJsonErrors((prev) => {
                                const next = { ...prev };
                                delete next[field];
                                return next;
                              });
                              onChangeArg(field, parsed);
                            } catch {
                              setJsonErrors((prev) => ({ ...prev, [field]: 'Invalid JSON syntax' }));
                            }
                          }}
                          className="w-full rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[11.5px] font-mono text-[#111827]"
                        />
                        {jsonErrors[field] && (
                          <div className="mt-0.5 text-[10.5px] text-[#B91C1C]">{jsonErrors[field]}</div>
                        )}
                      </div>
                    ) : (
                      <input
                        type="text"
                        aria-label={`Argument ${field}`}
                        value={hasValue ? String(currentVal) : ''}
                        placeholder={isRequired ? 'Required' : 'Optional'}
                        onChange={(e) => {
                          if (e.target.value === '') onRemoveArg(field);
                          else onChangeArg(field, e.target.value);
                        }}
                        className="w-full rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
                      />
                    )}
                  </td>

                  <td className="px-4 py-2.5 align-top text-[11.5px] text-[#4B5563]">
                    {ev && !isUserEdited ? (
                      <div className="space-y-0.5">
                        <div className="font-mono text-[11px] text-[#111827]">
                          &ldquo;{ev.source_text}&rdquo;
                        </div>
                        <div className="text-[10.5px] text-[#6B7280]">
                          {ev.method}
                          {ev.char_start !== null && ev.char_end !== null
                            ? ` [${ev.char_start}:${ev.char_end}]`
                            : ''}
                          {' · '}conf {ev.confidence.toFixed(2)}
                        </div>
                        {ev.uncertainty_note && (
                          <div className="text-[10.5px] text-[#B45309]">{ev.uncertainty_note}</div>
                        )}
                      </div>
                    ) : isUserEdited ? (
                      <span className="text-[#1E40AF] text-[11px]">
                        Manually supplied/edited — not model-extracted evidence.
                      </span>
                    ) : (
                      <span className="text-[#9CA3AF]">—</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Validation issues */}
      {activeValidation && activeValidation.issues.length > 0 && (
        <div className="border-t border-[#E2E6EC] bg-[#FEF2F2] px-4 py-2.5 text-[12px] text-[#991B1B]">
          <div className="font-semibold mb-1">Schema validation issues:</div>
          <ul className="space-y-0.5">
            {activeValidation.issues.map((issue, i) => (
              <li key={i} className="font-mono text-[11px]">
                [{issue.code}] {issue.path || 'root'}: {issue.message}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

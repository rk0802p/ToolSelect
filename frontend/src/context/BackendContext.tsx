import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { toolselectApi } from '../api/client';
import type { ReadinessResponse, ServiceMetaResponse, ToolSummary } from '../api/types';

interface BackendContextValue {
  readiness: ReadinessResponse | null;
  meta: ServiceMetaResponse | null;
  tools: ToolSummary[];
  loading: boolean;
  error: string | null;
  online: boolean;
  refresh: () => Promise<void>;
}

const BackendContext = createContext<BackendContextValue | null>(null);

export function BackendProvider({ children }: { children: ReactNode }) {
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [meta, setMeta] = useState<ServiceMetaResponse | null>(null);
  const [tools, setTools] = useState<ToolSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [readyData, metaData, toolsData] = await Promise.all([
        toolselectApi.getReadiness(),
        toolselectApi.getMeta(),
        toolselectApi.listTools({ limit: 100 }),
      ]);
      setReadiness(readyData);
      setMeta(metaData);
      setTools(toolsData.tools);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach backend service.');
      setReadiness(null);
      setMeta(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const value = useMemo<BackendContextValue>(
    () => ({
      readiness,
      meta,
      tools,
      loading,
      error,
      online: readiness !== null && error === null,
      refresh,
    }),
    [readiness, meta, tools, loading, error, refresh],
  );

  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>;
}

export function useBackend(): BackendContextValue {
  const ctx = useContext(BackendContext);
  if (!ctx) {
    throw new Error('useBackend must be used inside BackendProvider');
  }
  return ctx;
}

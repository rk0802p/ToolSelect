import { createContext, useCallback, useContext, useMemo, useState } from 'react';
import type { ReactNode } from 'react';

const STORAGE_KEY = 'toolselect_session_token';

export interface TokenDisplayClaims {
  sub?: string;
  role?: string;
  sandbox_id?: string;
  exp?: number;
  isStatic?: boolean;
}

interface AuthContextValue {
  token: string | null;
  claims: TokenDisplayClaims | null;
  isExpired: boolean;
  sessionNotice: string | null;
  setToken: (raw: string) => void;
  clearToken: (notice?: string) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

function parseDisplayClaims(rawToken: string): TokenDisplayClaims {
  if (!rawToken.startsWith('ts1.')) {
    return { isStatic: true };
  }
  const parts = rawToken.split('.');
  if (parts.length !== 3) {
    return { isStatic: true };
  }
  try {
    const padded = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const padLen = (4 - (padded.length % 4)) % 4;
    const decoded = atob(padded + '='.repeat(padLen));
    const parsed = JSON.parse(decoded) as Record<string, unknown>;
    return {
      sub: typeof parsed.sub === 'string' ? parsed.sub : undefined,
      role: typeof parsed.role === 'string' ? parsed.role : undefined,
      sandbox_id: typeof parsed.sandbox_id === 'string' ? parsed.sandbox_id : undefined,
      exp: typeof parsed.exp === 'number' ? parsed.exp : undefined,
      isStatic: false,
    };
  } catch {
    return { isStatic: true };
  }
}

function readStoredToken(): string | null {
  try {
    const val = sessionStorage.getItem(STORAGE_KEY);
    return val && val.trim() ? val.trim() : null;
  } catch {
    return null;
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setTokenState] = useState<string | null>(() => readStoredToken());
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);

  const setToken = useCallback((raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    try {
      sessionStorage.setItem(STORAGE_KEY, trimmed);
    } catch {
      // ignore storage quota / privacy mode errors
    }
    setSessionNotice(null);
    setTokenState(trimmed);
  }, []);

  const clearToken = useCallback((notice?: string) => {
    try {
      sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
    setTokenState(null);
    setSessionNotice(notice ?? null);
  }, []);

  const claims = useMemo(() => (token ? parseDisplayClaims(token) : null), [token]);
  const isExpired = useMemo(() => {
    if (!claims?.exp) return false;
    return Date.now() / 1000 >= claims.exp;
  }, [claims]);

  const value = useMemo<AuthContextValue>(
    () => ({ token, claims, isExpired, sessionNotice, setToken, clearToken }),
    [token, claims, isExpired, sessionNotice, setToken, clearToken],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}

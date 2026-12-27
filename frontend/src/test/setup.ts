import '@testing-library/jest-dom/vitest';
import { vi } from 'vitest';

// Minimal ResizeObserver mock for Recharts inside jsdom
class ResizeObserverMock {
  observe = vi.fn();
  unobserve = vi.fn();
  disconnect = vi.fn();
}

globalThis.ResizeObserver = ResizeObserverMock as unknown as typeof ResizeObserver;

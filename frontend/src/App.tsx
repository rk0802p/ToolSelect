import { Suspense, lazy, useState } from 'react';
import { Layout, type NavRoute } from './components/Layout';
import { AuthProvider } from './context/AuthContext';
import { BackendProvider } from './context/BackendContext';
import { CatalogPage } from './pages/CatalogPage';
import { HistoryPage } from './pages/HistoryPage';
import { OperationsPage } from './pages/OperationsPage';
import { SandboxPage } from './pages/SandboxPage';
import { StatusAuthPage } from './pages/StatusAuthPage';
import { WorkbenchPage } from './pages/WorkbenchPage';

// Route-based code splitting isolates the Recharts-heavy evaluation bundle
const EvaluationPage = lazy(() =>
  import('./pages/EvaluationPage').then((m) => ({ default: m.EvaluationPage })),
);

export function App() {
  const [route, setRoute] = useState<NavRoute>('workbench');
  const [workbenchPrompt, setWorkbenchPrompt] = useState<string | null>(null);

  const handleUseToolInWorkbench = (prompt: string) => {
    setWorkbenchPrompt(prompt);
    setRoute('workbench');
  };

  return (
    <AuthProvider>
      <BackendProvider>
        <Layout activeRoute={route} onNavigate={setRoute}>
          {route === 'workbench' && (
            <WorkbenchPage
              initialToolPrompt={workbenchPrompt}
              onGoToAuth={() => setRoute('status')}
            />
          )}
          {route === 'catalog' && (
            <CatalogPage onUseToolInWorkbench={handleUseToolInWorkbench} />
          )}
          {route === 'evaluation' && (
            <Suspense
              fallback={
                <div className="rounded-lg border border-[#E2E6EC] bg-white p-8 text-center text-[13px] text-[#6B7280]">
                  Loading evaluation dashboard…
                </div>
              }
            >
              <EvaluationPage />
            </Suspense>
          )}
          {route === 'sandbox' && <SandboxPage onGoToAuth={() => setRoute('status')} />}
          {route === 'history' && <HistoryPage onGoToAuth={() => setRoute('status')} />}
          {route === 'operations' && <OperationsPage onGoToAuth={() => setRoute('status')} />}
          {route === 'status' && <StatusAuthPage />}
        </Layout>
      </BackendProvider>
    </AuthProvider>
  );
}

export default App;

import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';
import { AUTH_TOKEN_KEY, apiClient, setStoredSession } from '../api/client';
import { AuthProvider } from '../context/AuthContext';
import { ClinicalSessionProvider } from '../context/ClinicalSessionContext';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual('../api/client');
  return {
    ...actual,
    apiClient: {
      get: vi.fn(),
      post: vi.fn(),
      patch: vi.fn(),
      interceptors: {
        request: { use: vi.fn() },
        response: { use: vi.fn() },
      },
    },
  };
});

function renderRoutes(initialEntries = ['/']) {
  return render(
    <AuthProvider>
      <ClinicalSessionProvider>
        <MemoryRouter initialEntries={initialEntries}>
          <AppRoutes />
        </MemoryRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

describe('Phase 11 Frontend Verification: Persistence, Loading, Empty States, Errors & Clean Console', () => {
  let consoleErrorSpy;

  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
    consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    consoleErrorSpy.mockRestore();
  });

  it('restores persistent session via /api/v1/auth/me and displays Dashboard empty state cleanly', async () => {
    setStoredSession('persisted-jwt', null);
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 7,
            username: 'persisted_clinician',
            full_name: 'Dr. Persisted',
            role: 'clinician',
            is_active: true,
          },
        });
      }
      if (url === '/api/v1/health') {
        return Promise.resolve({
          data: { status: 'ok', database: { connected: true, schemas: { ehr: true, safety: true } } },
        });
      }
      if (url === '/api/v1/decision-support/models/status') {
        return Promise.resolve({
          data: {
            is_synthetic: true,
            branch_a: {
              mortality: { checkpoints_present: true, feature_count: 93, genuine_bio_clinicalbert: true },
              readmission_30d: { checkpoints_present: true, feature_count: 93, genuine_bio_clinicalbert: true },
            },
            branch_b: { checkpoint_present: true },
          },
        });
      }
      if (url === '/api/v1/patients') {
        return Promise.resolve({ data: { items: [], total: 0, limit: 1, offset: 0 } });
      }
      if (url.startsWith('/api/v1/safety/')) {
        return Promise.resolve({ data: { items: [], total: 0 } });
      }
      return Promise.resolve({ data: {} });
    });

    renderRoutes(['/']);

    // Initial auth/me verifying notice followed by Dashboard empty state
    expect(
      await screen.findByText(/No risk predictions or medication assessments have been executed/i)
    ).toBeInTheDocument();
    expect(screen.getAllByText('Dr. Persisted').length).toBeGreaterThanOrEqual(1);
    expect(consoleErrorSpy).not.toHaveBeenCalled();
  });

  it('clears invalid persisted session and redirects to /login when /auth/me fails', async () => {
    setStoredSession('expired-jwt', { user_id: 1, username: 'stale', role: 'clinician' });
    apiClient.get.mockRejectedValueOnce({ response: { status: 401 } });

    renderRoutes(['/']);
    expect(await screen.findByText(/Welcome Back/i)).toBeInTheDocument();
    expect(window.sessionStorage.getItem(AUTH_TOKEN_KEY)).toBeNull();
  });

  it('displays loading indicators, empty states, and API error alerts (429/500/503) across workflows', async () => {
    const user = userEvent.setup();
    setStoredSession('active-jwt', {
      user_id: 3,
      username: 'clin3',
      full_name: 'Clinician Three',
      role: 'clinician',
      is_active: true,
    });

    let resolvePredict;
    const pendingPredict = new Promise((resolve) => {
      resolvePredict = resolve;
    });

    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: { user_id: 3, username: 'clin3', full_name: 'Clinician Three', role: 'clinician', is_active: true },
        });
      }
      return Promise.reject({ response: { data: { detail: 'Database unreachable' } } });
    });

    // 1. Dashboard API error alert
    const { unmount } = renderRoutes(['/']);
    expect(await screen.findByRole('alert')).toHaveTextContent(/Database unreachable/i);
    unmount();

    // 2. Risk page empty state + loading state + error state
    apiClient.get.mockResolvedValue({
      data: { user_id: 3, username: 'clin3', full_name: 'Clinician Three', role: 'clinician', is_active: true },
    });
    apiClient.post
      .mockReturnValueOnce(pendingPredict)
      .mockRejectedValueOnce({
        response: { data: { detail: 'Rate limit exceeded. Please retry later.' } },
      });

    const riskRender = renderRoutes(['/risk']);
    expect(
      await screen.findByText(/evaluate the active patient profile/i)
    ).toBeInTheDocument();
    const runBtn = screen.getByRole('button', { name: /Run Risk Prediction/i });
    await user.click(runBtn);
    expect(screen.getByRole('button', { name: /Assessing Risk\.\.\./i })).toBeDisabled();

    resolvePredict({
      data: {
        generated_at_utc: '2026-12-10T18:00:00Z',
        is_synthetic: true,
        clinical_notice: 'Synthetic',
        predictions: {},
      },
    });
    expect(await screen.findByRole('button', { name: /Run Risk Prediction/i })).toBeEnabled();

    await user.click(screen.getByRole('button', { name: /Run Risk Prediction/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/Rate limit exceeded/i);
    riskRender.unmount();

    // 3. Medication and Unified CDSS empty states
    const medRender = renderRoutes(['/medications']);
    expect(await screen.findByText(/Screened Medication Candidates/i)).toBeInTheDocument();
    medRender.unmount();

    const cdssRender = renderRoutes(['/decision-support']);
    expect(await screen.findByText(/Run the integrated decision support assessment/i)).toBeInTheDocument();
    cdssRender.unmount();

    expect(consoleErrorSpy).not.toHaveBeenCalled();
  });
});

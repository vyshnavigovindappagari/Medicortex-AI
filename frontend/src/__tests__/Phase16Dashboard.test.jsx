import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';
import { apiClient, setStoredSession } from '../api/client';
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

function renderAtDashboard(initialEntries = ['/']) {
  setStoredSession('valid-jwt', {
    user_id: 2,
    username: 'clinician1',
    full_name: 'Dr. Clinician',
    role: 'clinician',
    is_active: true,
  });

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

function baseTelemetryHandlers(overrides = {}) {
  apiClient.get.mockImplementation((url) => {
    if (url === '/api/v1/auth/me') {
      return Promise.resolve({
        data: {
          user_id: 2,
          username: 'clinician1',
          full_name: 'Dr. Clinician',
          role: 'clinician',
          is_active: true,
        },
      });
    }
    if (overrides[url]) {
      return overrides[url]();
    }
    if (url === '/api/v1/health') {
      return Promise.resolve({
        data: {
          status: 'ok',
          database: { connected: true, schemas: { ehr: true, safety: true } },
        },
      });
    }
    if (url === '/api/v1/decision-support/models/status') {
      return Promise.resolve({
        data: {
          is_synthetic: true,
          branch_a: {
            mortality: { checkpoints_present: true, loaded_in_memory: true },
            readmission_30d: { checkpoints_present: true, loaded_in_memory: false },
          },
          branch_b: { checkpoint_present: true, loaded_in_memory: true },
        },
      });
    }
    if (url === '/api/v1/patients') {
      return Promise.resolve({ data: { items: [], total: 24, limit: 1, offset: 0 } });
    }
    if (url === '/api/v1/safety/status') {
      return Promise.resolve({
        data: {
          active_rule_source: 'synthetic_reference_csv',
          is_synthetic_rules: true,
          available: true,
          db_connected: true,
          db_ingredient_count: 0,
          db_ddi_rule_count: 0,
          db_contraindication_rule_count: 0,
          active_ingredient_count: 8,
          active_ddi_rule_count: 6,
          active_contraindication_rule_count: 5,
          db_error: null,
        },
      });
    }
    if (url === '/api/v1/predictions/history') {
      return Promise.resolve({ data: { items: [], total: 0, limit: 50, offset: 0 } });
    }
    return Promise.resolve({ data: {} });
  });
}

describe('Phase 16.1 Dashboard Live Data Consistency', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
  });

  it('displays empty dashboard state accurately with registered patient count and synthetic safety status', async () => {
    baseTelemetryHandlers();
    renderAtDashboard(['/']);

    expect(await screen.findByText(/24 stored patient records/i)).toBeInTheDocument();
    expect(screen.getAllByText('N/A').length).toBe(2);
    expect(screen.getByText(/Latest: None recorded/i)).toBeInTheDocument();
    expect(screen.getByText(/No candidates screened yet/i)).toBeInTheDocument();
    expect(screen.getByText(/Synthetic Data Models/i)).toBeInTheDocument();
    expect(screen.getAllByText('Ready').length).toBe(3);
    expect(screen.getByText(/Active \(Synthetic Fixtures\)/i)).toBeInTheDocument();
    expect(screen.getByText(/6 DDI \/ 5 contraindication/i)).toBeInTheDocument();
  });

  it('populates dashboard metrics from server history after one assessment and updates latest across multiple assessments', async () => {
    const user = userEvent.setup();
    baseTelemetryHandlers({
      '/api/v1/predictions/history': () =>
        Promise.resolve({
          data: {
            total: 1,
            items: [
              {
                record_id: 'rec_1',
                recorded_at_utc: '2026-12-14T14:00:00Z',
                request_type: 'unified_cdss',
                endpoint: 'mortality',
                calibrated_probability: 0.41,
                eligible_candidate_count: 2,
                flagged_candidate_count: 1,
                unresolved_candidate_count: 1,
                is_synthetic: true,
              },
            ],
          },
        }),
    });

    const { unmount } = renderAtDashboard(['/']);
    expect((await screen.findAllByText('41.0%')).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('N/A').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/14:00:00 UTC/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('2 Eligible')).toBeInTheDocument();
    expect(screen.getByText('1 Flagged')).toBeInTheDocument();
    expect(screen.getByText('1 Unresolved')).toBeInTheDocument();
    unmount();

    // Multiple sequential assessments: Mortality first, then Readmission-only.
    // Must retain Mortality (32.0%) AND update Readmission (61.0%) + latest history count (3)!
    baseTelemetryHandlers({
      '/api/v1/predictions/history': () =>
        Promise.resolve({
          data: {
            total: 3,
            items: [
              {
                record_id: 'rec_3',
                recorded_at_utc: '2026-12-14T15:30:00Z',
                request_type: 'risk_prediction',
                endpoint: 'readmission_30d',
                calibrated_probability: 0.61,
                eligible_candidate_count: null,
                flagged_candidate_count: null,
                unresolved_candidate_count: null,
                is_synthetic: true,
              },
              {
                record_id: 'rec_2',
                recorded_at_utc: '2026-12-14T15:20:00Z',
                request_type: 'risk_prediction',
                endpoint: 'mortality',
                calibrated_probability: 0.32,
                eligible_candidate_count: null,
                flagged_candidate_count: null,
                unresolved_candidate_count: null,
                is_synthetic: true,
              },
              {
                record_id: 'rec_1',
                recorded_at_utc: '2026-12-14T14:00:00Z',
                request_type: 'unified_cdss',
                endpoint: 'mortality',
                calibrated_probability: 0.41,
                eligible_candidate_count: 2,
                flagged_candidate_count: 1,
                unresolved_candidate_count: 1,
                is_synthetic: true,
              },
            ],
          },
        }),
    });

    renderAtDashboard(['/']);
    expect((await screen.findAllByText('32.0%')).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('61.0%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/15:30:00 UTC/i).length).toBeGreaterThanOrEqual(1);

    // Also run a sequential Readmission-only risk assessment in session via /risk and navigate back to /
    apiClient.post.mockResolvedValueOnce({
      data: {
        generated_at_utc: '2026-12-14T16:00:00Z',
        is_synthetic: true,
        clinical_notice: 'Synthetic',
        predictions: {
          readmission_30d: {
            endpoint: 'readmission_30d',
            p_gbm: 0.68,
            p_text: null,
            late_fusion_raw_prob: 0.68,
            calibrated_probability: 0.64,
            calibration_method: 'platt',
            calibration_status: 'fitted_on_validation',
            missing_note_fallback_used: true,
            missing_information_warnings: [],
            is_synthetic: true,
            data_source: 'synthetic',
          },
        },
      },
    });

    await user.click(screen.getByRole('link', { name: /Risk Prediction/i }));
    await user.click(await screen.findByRole('button', { name: /Run Risk Prediction/i }));
    await waitFor(() => expect(apiClient.post).toHaveBeenCalledTimes(1));

    await user.click(screen.getByRole('link', { name: /^Dashboard$/i }));
    expect((await screen.findAllByText('64.0%')).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('32.0%').length).toBeGreaterThanOrEqual(1);
  });

  it('distinguishes degraded database, missing safety-rule source, and unavailable model readiness without failing other panels', async () => {
    // Case 1: DB 503 Degraded + /patients rejected, while Models & Synthetic Safety remain available
    baseTelemetryHandlers({
      '/api/v1/health': () =>
        Promise.reject({
          response: {
            status: 503,
            data: {
              status: 'degraded',
              database: { connected: false, schemas: { ehr: false, safety: false }, error: 'Connection refused' },
            },
          },
        }),
      '/api/v1/patients': () => Promise.reject({ response: { status: 503, data: { detail: 'DB offline' } } }),
      '/api/v1/safety/status': () =>
        Promise.resolve({
          data: {
            active_rule_source: 'synthetic_reference_csv',
            is_synthetic_rules: true,
            available: true,
            db_connected: false,
            db_ingredient_count: null,
            db_ddi_rule_count: null,
            db_contraindication_rule_count: null,
            active_ingredient_count: 8,
            active_ddi_rule_count: 6,
            active_contraindication_rule_count: 5,
            db_error: 'OperationalError',
          },
        }),
    });

    const { unmount } = renderAtDashboard(['/']);
    expect(await screen.findByText(/Database Degraded/i)).toBeInTheDocument();
    expect(screen.getByText(/Patient registry unavailable/i)).toBeInTheDocument();
    expect(screen.getByText('Disconnected')).toBeInTheDocument();
    expect(screen.getAllByText('Ready').length).toBe(3);
    expect(screen.getByText(/Active \(Synthetic Fixtures\)/i)).toBeInTheDocument();
    unmount();

    // Case 2: Safety source unavailable + Model readiness endpoint failed
    baseTelemetryHandlers({
      '/api/v1/decision-support/models/status': () =>
        Promise.reject({ response: { status: 500, data: { detail: 'Artifact registry failed' } } }),
      '/api/v1/safety/status': () =>
        Promise.resolve({
          data: {
            active_rule_source: 'unavailable',
            is_synthetic_rules: false,
            available: false,
            db_connected: true,
            db_ingredient_count: 0,
            db_ddi_rule_count: 0,
            db_contraindication_rule_count: 0,
            active_ingredient_count: 0,
            active_ddi_rule_count: 0,
            active_contraindication_rule_count: 0,
            db_error: null,
          },
        }),
    });

    renderAtDashboard(['/']);
    expect(await screen.findByText(/Model status unavailable: Artifact registry failed/i)).toBeInTheDocument();
    expect(screen.getAllByText('Unavailable').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/0 stored patient records|24 stored patient records/i)).toBeInTheDocument();
  });
});

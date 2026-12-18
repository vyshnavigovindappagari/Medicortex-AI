import { render, screen } from '@testing-library/react';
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

function renderAt(initialEntries = ['/']) {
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

describe('Phase 13 Pages: Patients, Knowledge RAG, History, Models & Profile', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
    setStoredSession('tok-clinician', {
      user_id: 2,
      username: 'clinician1',
      full_name: 'Dr. Test Clinician',
      email: 'clinician1@medicortex.test',
      role: 'clinician',
      is_active: true,
    });
  });

  it('renders EHR Patients directory and handles empty state cleanly', async () => {
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 2,
            username: 'clinician1',
            full_name: 'Dr. Test Clinician',
            email: 'clinician1@medicortex.test',
            role: 'clinician',
            is_active: true,
          },
        });
      }
      if (url === '/api/v1/patients') {
        return Promise.resolve({ data: { items: [], total: 0, limit: 25, offset: 0 } });
      }
      return Promise.resolve({ data: {} });
    });

    renderAt(['/patients']);
    expect(await screen.findByText(/Patient Directory/i)).toBeInTheDocument();
    expect(await screen.findByText(/zero preloaded patient records/i)).toBeInTheDocument();
  });

  it('renders Knowledge RAG Assistant and executes grounded citation query', async () => {
    const user = userEvent.setup();
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: { user_id: 2, username: 'clinician1', role: 'clinician', is_active: true },
        });
      }
      if (url === '/api/v1/rag/sources') {
        return Promise.resolve({
          data: {
            total_sources: 2,
            total_chunks: 12,
            sources: [
              {
                source_path: 'docs/leakage_controls.md',
                category: 'leakage_governance',
                chunk_count: 6,
                is_synthetic_reference: false,
                sha256: 'abc',
              },
            ],
            notice: 'Offline RAG',
          },
        });
      }
      return Promise.resolve({ data: {} });
    });
    apiClient.post.mockResolvedValueOnce({
      data: {
        answer: 'Grounded findings: subject_id grouping enforces zero patient overlap.',
        grounded: true,
        insufficient_evidence: false,
        blocked_prompt_injection: false,
        top_similarity: 0.62,
        citations: [
          {
            chunk_id: 'leakage_controls::c001',
            source_path: 'docs/leakage_controls.md',
            category: 'leakage_governance',
            section_title: 'Patient Split Isolation',
            similarity: 0.62,
            excerpt: 'Patients are grouped strictly by subject_id.',
            sha256: 'def',
            is_synthetic_reference: false,
          },
        ],
        warning: 'Extractive offline response only.',
        is_synthetic_knowledge_base: true,
      },
    });

    renderAt(['/rag']);
    expect(await screen.findByText(/Available Knowledge Sources/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Search Knowledge/i }));
    expect(await screen.findByText(/Grounded findings/i)).toBeInTheDocument();
    expect(screen.getByText(/Temporal Safety & Data Separation Guide — Patient Split Isolation/i)).toBeInTheDocument();
    expect(screen.getByText(/leakage_controls::c001/i)).toBeInTheDocument();
  });

  it('renders Prediction History, Model Provenance, and Profile pages', async () => {
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 2,
            username: 'clinician1',
            full_name: 'Dr. Test Clinician',
            email: 'clinician1@medicortex.test',
            role: 'clinician',
            is_active: true,
          },
        });
      }
      if (url === '/api/v1/predictions/history') {
        return Promise.resolve({
          data: {
            items: [
              {
                record_id: 'rec_abc123',
                recorded_at_utc: '2026-12-12T12:00:00Z',
                request_type: 'risk_mortality',
                endpoint: 'mortality',
                calibrated_probability: 0.34,
                model_version: '6.1.0',
                preprocessing_version: '5C.1.0',
                feature_schema_hash: 'deadbeef1234',
                eligible_candidate_count: null,
                flagged_candidate_count: null,
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
            is_synthetic: true,
          },
        });
      }
      if (url === '/api/v1/models/metadata') {
        return Promise.resolve({
          data: {
            registry_loaded_at_utc: '2026-12-12T12:00:00Z',
            is_synthetic: true,
            clinical_disclaimer: 'Research software trained on synthetic data only.',
            branch_a: {
              mortality: {
                endpoint: 'mortality',
                model_version: '6.1.0',
                preprocessing_version: '5C.1.0',
                feature_schema_hash: 'f'.repeat(64),
                feature_count: 93,
                calibration_method: 'platt',
                calibration_status: 'experimental_small_sample',
                clinical_bert_genuine: true,
                limitations: ['Synthetic cohort only'],
              },
            },
            branch_b: {
              branch_b_version: '7.1.0',
              task_name: 'readmission_30d',
              num_medications: 11,
              num_diagnoses: 40,
              safety_rule_separation: 'Deterministic screener cannot be overridden.',
            },
          },
        });
      }
      return Promise.resolve({ data: {} });
    });

    const hist = renderAt(['/history']);
    expect(await screen.findByText(/rec_abc123/i)).toBeInTheDocument();
    hist.unmount();

    const mods = renderAt(['/models']);
    expect(await screen.findByText(/Model Information & Technical Provenance/i)).toBeInTheDocument();
    expect(await screen.findByText(/11 normalized medication nodes/i)).toBeInTheDocument();
    mods.unmount();

    renderAt(['/profile']);
    expect(
      await screen.findByRole('heading', { level: 2, name: /My Profile/i })
    ).toBeInTheDocument();
  });
});

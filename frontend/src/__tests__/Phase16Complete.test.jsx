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

function renderAuthenticated(initialPath) {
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
        <MemoryRouter initialEntries={[initialPath]}>
          <AppRoutes />
        </MemoryRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

describe('Phase 16 Complete Refinements (16.2–16.6)', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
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
      if (url === '/api/v1/rag/sources') {
        return Promise.resolve({
          data: {
            total_sources: 1,
            total_chunks: 4,
            sources: [
              {
                source_path: 'docs/leakage_controls.md',
                category: 'leakage_governance',
                chunk_count: 4,
                is_synthetic_reference: false,
                sha256: 'abc',
              },
            ],
            notice: 'Offline RAG corpus.',
          },
        });
      }
      if (url === '/api/v1/predictions/history') {
        return Promise.resolve({
          data: {
            total: 2,
            items: [
              {
                record_id: 'rec_unified_1',
                recorded_at_utc: '2026-12-14T16:10:00Z',
                prediction_created_at_utc: '2026-12-14T16:09:59Z',
                assessment_index_time_utc: '2026-01-11T08:00:00Z',
                request_type: 'unified_cdss',
                endpoint: 'unified_both',
                endpoints_summary: { mortality: 0.34, readmission_30d: 0.56 },
                calibrated_probability: null,
                model_version: '6.1.0',
                eligible_candidate_count: 2,
                flagged_candidate_count: 1,
                unresolved_candidate_count: 1,
                is_synthetic: true,
              },
              {
                record_id: 'rec_bad_ts',
                recorded_at_utc: 'invalid-date',
                prediction_created_at_utc: null,
                assessment_index_time_utc: null,
                request_type: 'risk_prediction',
                endpoint: 'mortality',
                calibrated_probability: 0.29,
                model_version: '6.1.0',
                eligible_candidate_count: null,
                flagged_candidate_count: null,
                unresolved_candidate_count: null,
                is_synthetic: true,
              },
            ],
          },
        });
      }
      return Promise.resolve({ data: {} });
    });
  });

  it('replaces raw not_found status with readable safety labels and displays candidate ranking rationale', async () => {
    const user = userEvent.setup();
    apiClient.post.mockResolvedValueOnce({
      data: {
        output_label: 'Medication Candidates (For Clinician Review)',
        generated_at_utc: '2026-12-14T16:00:00Z',
        inductive_retraining_required: false,
        top_k_considered: 1,
        safety_rule_source: 'synthetic_reference_csv',
        is_synthetic: true,
        is_synthetic_rules: true,
        missing_information_warnings: [],
        clinical_notice: 'Decision support only.',
        eligible_candidates: [
          {
            candidate_ingredient_id: 4,
            candidate_ingredient_name: 'synth_lisinopril',
            candidate_rank: 1,
            model_score: 1.42,
            ddi_status: 'not_found',
            contraindication_status: 'not_found',
            severity: null,
            rule_identifiers: [],
            interacting_ingredients: [],
            explanation: ['No configured safety rule was triggered.'],
            ddi_disclaimer: 'No rule triggered in synthetic reference screening.',
            missing_clinical_information: [],
            final_eligibility_decision: 'eligible',
            is_eligible: true,
            rule_source: 'synthetic_reference_csv',
            is_synthetic_rules: true,
            ranking_evidence_available: true,
            explanation_status: 'available',
            ranking_explanation: 'Ranked #1 via GraphSAGE + BPR diagnosis association.',
            supporting_graph_relationships: [
              { relation: 'diagnosis_associated_with_medication', source: 'diagnosis:4019', target: 'synth_lisinopril' },
            ],
            safety_explanation_summary: 'No configured safety rule triggered. Not proof of clinical safety.',
            clinician_review_status: 'Eligible for Clinician Review',
          },
        ],
        flagged_candidates: [],
        unresolved_candidates: [],
      },
    });

    renderAuthenticated('/medications');
    await user.click(await screen.findByRole('button', { name: /Review Medication Candidates/i }));
    expect(await screen.findAllByText('No rule triggered')).toBeTruthy();
    expect(screen.queryByText('not_found')).not.toBeInTheDocument();
    expect(screen.getByText(/Synthetic Reference CSV Fixtures/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /View Details/i }));
    expect(await screen.findByText(/Model Ranking Context/i)).toBeInTheDocument();
    expect(screen.getByText(/Graph Evidence Available/i)).toBeInTheDocument();
  });

  it('displays human-readable feature terminology and clean 6-section RAG responses', async () => {
    const user = userEvent.setup();
    apiClient.post.mockResolvedValueOnce({
      data: {
        endpoint: 'mortality',
        explainer: 'shap.TreeExplainer',
        predicted_p_gbm: 0.44,
        shap_base_value: -0.1,
        top_contributing_features: [
          {
            feature_name: 'spo2_max',
            standardized_feature_value: 0.9,
            shap_value: -0.18,
            direction: 'decreases_risk',
          },
        ],
        is_synthetic: true,
      },
    });

    const { unmount } = renderAuthenticated('/xai');
    await user.click(
      await screen.findByRole('button', { name: /Generate TreeSHAP Explanation/i })
    );
    expect(await screen.findByText(/Maximum Oxygen Saturation \(%\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Model attribution only; not independent causation/i)).toBeInTheDocument();
    unmount();

    apiClient.post.mockResolvedValueOnce({
      data: {
        answer: '## Leakage Prevention\n**Patient grouping** prevents overlap across splits.',
        grounded: true,
        insufficient_evidence: false,
        blocked_prompt_injection: false,
        top_similarity: 0.72,
        citations: [
          {
            chunk_id: 'leakage_controls::c001',
            source_path: 'docs/leakage_controls.md',
            category: 'leakage_governance',
            section_title: 'Patient Split Isolation',
            similarity: 0.72,
            excerpt: '## Strict Rule: Patients grouped by subject_id.',
            sha256: 'abc',
            is_synthetic_reference: false,
          },
        ],
        warning: 'Offline retrieval only.',
        is_synthetic_knowledge_base: true,
      },
    });

    renderAuthenticated('/rag');
    await user.click(await screen.findByRole('button', { name: /Search Knowledge/i }));
    expect(await screen.findByText(/1\. Direct Answer/i)).toBeInTheDocument();
    expect(screen.getByText(/2\. Supporting Evidence & 3\. Retrieved Sources/i)).toBeInTheDocument();
    expect(screen.getByText(/4\. Source References/i)).toBeInTheDocument();
    expect(screen.getByText(/5\. Additional Technical Details/i)).toBeInTheDocument();
    expect(screen.getByText(/6\. Evidence Limitations/i)).toBeInTheDocument();
    expect(screen.queryByText(/##/)).not.toBeInTheDocument();
    expect(screen.queryByText(/\*\*Patient/)).not.toBeInTheDocument();
  });

  it('organizes Assessment form into 8 sections with confirmation review and displays consolidated History timestamps', async () => {
    const user = userEvent.setup();
    const { unmount } = renderAuthenticated('/assessment');
    expect(await screen.findByText(/1\. Patient Demographics/i)).toBeInTheDocument();
    expect(screen.getByText(/2\. Vital Signs/i)).toBeInTheDocument();
    expect(screen.getByText(/3\. Laboratory Results/i)).toBeInTheDocument();
    expect(screen.getByText(/4\. Diagnosis Information/i)).toBeInTheDocument();
    expect(screen.getByText(/5\. Current Medications/i)).toBeInTheDocument();
    expect(screen.getByText(/6\. Medication History/i)).toBeInTheDocument();
    expect(screen.getByText(/7\. Clinical Notes/i)).toBeInTheDocument();
    expect(screen.getByText(/8\. Assessment Review/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Review & Run Unified CDSS/i }));
    expect(await screen.findByRole('button', { name: /Confirm & Open Unified CDSS/i })).toBeInTheDocument();
    unmount();

    renderAuthenticated('/history');
    expect(await screen.findByText('rec_unified_1')).toBeInTheDocument();
    expect(screen.getByText('Unified CDSS')).toBeInTheDocument();
    expect(screen.getByText('34.0%')).toBeInTheDocument();
    expect(screen.getByText('56.0%')).toBeInTheDocument();
    expect(screen.getByText('2 / 1 / 1')).toBeInTheDocument();
    expect(screen.getAllByText(/Timestamp unavailable/i).length).toBeGreaterThanOrEqual(1);
  });
});

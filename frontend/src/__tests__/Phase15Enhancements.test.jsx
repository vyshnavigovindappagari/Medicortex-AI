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

function renderAuthenticatedAt(path) {
  setStoredSession('valid-jwt', {
    user_id: 2,
    username: 'clinician1',
    full_name: 'Dr. Clinician',
    role: 'clinician',
    is_active: true,
  });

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
    return Promise.resolve({ data: {} });
  });

  return render(
    <AuthProvider>
      <ClinicalSessionProvider>
        <MemoryRouter initialEntries={[path]}>
          <AppRoutes />
        </MemoryRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

describe('Phase 15 XAI Narratives & Enhanced Medication Decision Support UI', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
  });

  it('renders Late-Fusion narrative and SHAP/IG/GNN explanations including missing-note unavailable notice', async () => {
    const user = userEvent.setup();

    apiClient.post.mockResolvedValueOnce({
      data: {
        generated_at_utc: '2026-12-14T10:00:00Z',
        is_synthetic: true,
        clinical_notice: 'Synthetic prototype only.',
        predictions: {
          mortality: {
            endpoint: 'mortality',
            p_gbm: 0.48,
            p_text: 0.31,
            late_fusion_raw_prob: 0.44,
            calibrated_probability: 0.39,
            calibration_method: 'isotonic',
            calibration_status: 'fitted_on_validation',
            missing_note_fallback_used: false,
            missing_information_warnings: [],
            is_synthetic: true,
            data_source: 'synthetic',
            late_fusion_explanation: {
              available: true,
              summary: 'Structured clinical signals outweighed text branch (48.0% vs 31.0%). Raw fusion 44.0% calibrated to 39.0%.',
              calibration_distinction_note: 'Raw fusion score is uncalibrated and distinct from calibrated risk probability.',
            },
          },
        },
      },
    });

    const { unmount } = renderAuthenticatedAt('/risk');
    await user.click(await screen.findByRole('button', { name: /Run Risk Prediction/i }));
    expect(await screen.findByText(/Structured clinical signals outweighed text branch/i)).toBeInTheDocument();
    expect(screen.getByText(/Raw fusion score is uncalibrated/i)).toBeInTheDocument();
    unmount();

    apiClient.post
      .mockResolvedValueOnce({
        data: {
          endpoint: 'mortality',
          explainer: 'shap.TreeExplainer',
          predicted_p_gbm: 0.48,
          shap_base_value: -0.12,
          top_contributing_features: [
            {
              feature_name: 'creatinine_max',
              standardized_feature_value: 1.5,
              shap_value: 0.24,
              direction: 'increases_risk',
            },
          ],
          narrative: {
            available: true,
            summary: 'Creatinine max shifted structured mortality risk higher (+0.240).',
            evidence_vs_causation_note: 'Statistical attribution only; not clinical causation.',
          },
          is_synthetic: true,
        },
      })
      .mockResolvedValueOnce({
        data: {
          endpoint: 'mortality',
          explainer: 'captum.attr.LayerIntegratedGradients',
          status: 'no_eligible_clinical_notes',
          predicted_p_text: null,
          convergence_delta: null,
          top_attributed_tokens: [],
          narrative: {
            available: false,
            summary: 'Explanation unavailable: No eligible pre-index clinical note was provided.',
          },
          phi_protection: 'Raw clinical note text never echoed in API responses.',
          is_synthetic: true,
        },
      });

    renderAuthenticatedAt('/xai');
    await user.click(
      await screen.findByRole('button', { name: /Generate TreeSHAP Explanation/i })
    );
    expect(await screen.findByText(/Creatinine max shifted structured mortality risk higher/i)).toBeInTheDocument();
    expect(screen.getByText(/not clinical causation/i)).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: /Integrated Gradients – Clinical Notes/i }));
    await user.click(
      screen.getByRole('button', { name: /Generate Clinical Note Attribution/i })
    );
    expect(await screen.findByText(/Explanation unavailable: No eligible pre-index clinical note/i)).toBeInTheDocument();
  });

  it('renders enhanced medication candidate ranking table, expandable rationale, and Clinician Review Summary', async () => {
    const user = userEvent.setup();

    apiClient.post.mockResolvedValueOnce({
      data: {
        output_label: 'Medication Candidates (For Clinician Review)',
        generated_at_utc: '2026-12-14T10:05:00Z',
        inductive_retraining_required: false,
        top_k_considered: 2,
        safety_rule_source: 'synthetic_reference_fixtures',
        is_synthetic: true,
        is_synthetic_rules: true,
        missing_information_warnings: [],
        clinical_notice: 'Decision support only.',
        clinician_review_summary: {
          total_candidates_reviewed: 2,
          eligible_count: 1,
          flagged_count: 1,
          unresolved_count: 0,
          review_status: '1 candidate(s) eligible for clinician review; 1 flagged; 0 unresolved.',
          review_guidance: 'Verify dosing and active orders prior to prescribing.',
          safety_concerns: ['synth_aspirin: major (DDI_1_2) — Flagged severe DDI exclusion.'],
          no_autonomous_prescribing_notice: 'Decision support only: no medication order or prescription is generated automatically.',
        },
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
            explanation: ['No rule matched.'],
            ddi_disclaimer: 'No interaction found in reference database; does not guarantee safety.',
            missing_clinical_information: [],
            final_eligibility_decision: 'eligible',
            is_eligible: true,
            rule_source: 'synthetic_reference_fixtures',
            is_synthetic_rules: true,
            ranking_explanation: 'Ranked #1 via diagnosis 4019 graph association.',
            supporting_graph_relationships: [
              { relation: 'diagnosis_associated_with_medication', source: 'diagnosis:4019', target: 'synth_lisinopril' },
            ],
            safety_explanation_summary: 'Passed available DDI and contraindication rules.',
            clinician_review_status: 'Eligible for Clinician Review',
          },
        ],
        flagged_candidates: [
          {
            candidate_ingredient_id: 2,
            candidate_ingredient_name: 'synth_aspirin',
            candidate_rank: 2,
            model_score: 1.15,
            ddi_status: 'flagged',
            contraindication_status: 'not_found',
            severity: 'major',
            rule_identifiers: ['DDI_1_2'],
            interacting_ingredients: ['synth_warfarin'],
            explanation: ['Additive bleeding risk.'],
            ddi_disclaimer: null,
            missing_clinical_information: [],
            final_eligibility_decision: 'flagged_excluded_severe',
            is_eligible: false,
            rule_source: 'synthetic_reference_fixtures',
            is_synthetic_rules: true,
            ranking_explanation: 'Ranked #2 based on baseline patient comorbidity embedding.',
            supporting_graph_relationships: [],
            safety_explanation_summary: 'Excluded due to major DDI_1_2 with synth_warfarin.',
            clinician_review_status: 'Flagged — Excluded Due to Severe Safety Rule',
          },
        ],
        unresolved_candidates: [],
      },
    });

    renderAuthenticatedAt('/medications');
    await user.click(await screen.findByRole('button', { name: /Review Medication Candidates/i }));

    expect(await screen.findByText(/Medication Screening Table/i)).toBeInTheDocument();
    expect(screen.getByText(/Clinician Review Summary/i)).toBeInTheDocument();
    expect(screen.getByText(/no medication order or prescription is generated automatically/i)).toBeInTheDocument();

    const detailButtons = screen.getAllByRole('button', { name: /View Details/i });
    await user.click(detailButtons[0]);
    expect(await screen.findByText(/Passed available DDI and contraindication rules/i)).toBeInTheDocument();
    expect(screen.getByText(/diagnosis:4019/i)).toBeInTheDocument();
  });
});

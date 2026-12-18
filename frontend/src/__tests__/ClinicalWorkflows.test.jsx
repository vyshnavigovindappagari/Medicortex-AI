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

describe('Clinical Assessment, Risk, Medication Safety, XAI, and Unified CDSS Workflows', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
  });

  it('validates clinical inputs, supports clearing missing labs, and surfaces temporal leakage 422 errors', async () => {
    const user = userEvent.setup();

    apiClient.post
      .mockResolvedValueOnce({
        data: {
          valid: true,
          normalized_feature_summary: { age_at_admission: 64, provided_vitals_labs: 0 },
          missing_clinical_fields: ['heart_rate', 'creatinine'],
          leakage_checks_passed: true,
          is_synthetic_model_context: true,
          clinical_notice: 'Synthetic prototype only',
        },
      })
      .mockRejectedValueOnce({
        response: {
          data: {
            detail:
              "Temporal leakage rejected: diagnosis '4019' recorded_time >= prediction_index_time.",
          },
        },
      });

    renderAuthenticatedAt('/assessment');
    expect(await screen.findByText(/Patient Clinical Assessment/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Clear All Labs\/Vitals/i }));
    await user.click(screen.getByRole('button', { name: /Validate Clinical Inputs/i }));

    expect(await screen.findByText(/Clinical Input Validation Summary/i)).toBeInTheDocument();
    expect(screen.getByText(/Missing Clinical Information \(2\)/i)).toBeInTheDocument();

    // Now test backend temporal leakage rejection feedback
    await user.click(screen.getByRole('button', { name: /Validate Clinical Inputs/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/Temporal leakage rejected/i);
  });

  it('renders Branch A calibrated risk predictions and missing-information warnings', async () => {
    const user = userEvent.setup();
    apiClient.post.mockResolvedValueOnce({
      data: {
        generated_at_utc: '2026-12-10T17:00:00Z',
        is_synthetic: true,
        clinical_notice: 'Synthetic research output',
        predictions: {
          mortality: {
            endpoint: 'mortality',
            p_gbm: 0.41,
            p_text: 0.38,
            late_fusion_raw_prob: 0.44,
            calibrated_probability: 0.39,
            calibration_method: 'isotonic',
            calibration_status: 'fitted_on_validation',
            missing_note_fallback_used: false,
            missing_information_warnings: [],
            is_synthetic: true,
            data_source: 'synthetic',
          },
          readmission_30d: {
            endpoint: 'readmission_30d',
            p_gbm: 0.52,
            p_text: null,
            late_fusion_raw_prob: 0.49,
            calibrated_probability: 0.47,
            calibration_method: 'platt',
            calibration_status: 'fitted_on_validation',
            missing_note_fallback_used: true,
            missing_information_warnings: ['Optional note fallback applied.'],
            is_synthetic: true,
            data_source: 'synthetic',
          },
        },
      },
    });

    renderAuthenticatedAt('/risk');
    await user.click(await screen.findByRole('button', { name: /Run Risk Prediction/i }));

    expect(await screen.findByText('39.0%')).toBeInTheDocument();
    expect(screen.getByText('47.0%')).toBeInTheDocument();
    expect(screen.getByText(/Optional note fallback applied/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Risk Contribution & Calibration Comparison/i)
    ).toBeInTheDocument();
  });

  it('displays Medication Candidates (For Clinician Review) strictly separated into eligible, flagged, and unresolved', async () => {
    const user = userEvent.setup();
    apiClient.post.mockResolvedValueOnce({
      data: {
        output_label: 'Medication Candidates (For Clinician Review)',
        generated_at_utc: '2026-12-10T17:05:00Z',
        inductive_retraining_required: false,
        top_k_considered: 3,
        safety_rule_source: 'synthetic_reference_fixtures',
        is_synthetic: true,
        is_synthetic_rules: true,
        missing_information_warnings: ['Serum potassium missing for hyperkalemia checks.'],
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
            explanation: ['No interaction rule matched.'],
            ddi_disclaimer: 'No interaction found in reference database; does not guarantee safety.',
            missing_clinical_information: [],
            final_eligibility_decision: 'eligible',
            is_eligible: true,
            rule_source: 'synthetic_reference_fixtures',
            is_synthetic_rules: true,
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
            explanation: ['Additive anticoagulation bleeding risk.'],
            ddi_disclaimer: null,
            missing_clinical_information: [],
            final_eligibility_decision: 'flagged_excluded_severe',
            is_eligible: false,
            rule_source: 'synthetic_reference_fixtures',
            is_synthetic_rules: true,
          },
        ],
        unresolved_candidates: [
          {
            candidate_ingredient_id: 6,
            candidate_ingredient_name: 'synth_metformin',
            candidate_rank: 3,
            model_score: 0.88,
            ddi_status: 'not_found',
            contraindication_status: 'unresolved',
            severity: null,
            rule_identifiers: [],
            interacting_ingredients: [],
            explanation: ['Serum creatinine required for renal threshold check.'],
            ddi_disclaimer: 'No interaction found in reference database; does not guarantee safety.',
            missing_clinical_information: ['creatinine'],
            final_eligibility_decision: 'unresolved',
            is_eligible: false,
            rule_source: 'synthetic_reference_fixtures',
            is_synthetic_rules: true,
          },
        ],
      },
    });

    renderAuthenticatedAt('/medications');
    await user.click(await screen.findByRole('button', { name: /Review Medication Candidates/i }));

    expect(
      await screen.findByRole('heading', { name: /Screened Medication Candidates/i })
    ).toBeInTheDocument();
    expect(screen.getAllByText(/Review Eligible/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Flagged/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Unresolved/i).length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText(
        /Medication candidates are provided for research and clinician review only\. Screening does not guarantee medication safety\./i
      )
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /prescribe|override/i })).not.toBeInTheDocument();

    const detailButtons = screen.getAllByRole('button', { name: /View Details/i });
    await user.click(detailButtons[0]);
    expect(
      await screen.findByText(/No interaction found in reference database; does not guarantee safety/i)
    ).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Close candidate details/i }));

    await user.click(detailButtons[1]);
    expect(await screen.findByText(/synth_warfarin/i)).toBeInTheDocument();
  });

  it('renders SHAP, Integrated Gradients (PHI redacted), and GNNExplainer separately on XAI and Unified CDSS', async () => {
    const user = userEvent.setup();
    apiClient.post
      .mockResolvedValueOnce({
        data: {
          endpoint: 'mortality',
          explainer: 'shap.TreeExplainer',
          predicted_p_gbm: 0.42,
          shap_base_value: -0.15,
          top_contributing_features: [
            {
              feature_name: 'creatinine_max',
              standardized_feature_value: 1.4,
              shap_value: 0.25,
              direction: 'increases_risk',
            },
            {
              feature_name: 'spo2_mean',
              standardized_feature_value: 0.8,
              shap_value: -0.12,
              direction: 'decreases_risk',
            },
          ],
          is_synthetic: true,
        },
      })
      .mockResolvedValueOnce({
        data: {
          endpoint: 'mortality',
          explainer: 'captum.attr.LayerIntegratedGradients',
          status: 'attributed',
          predicted_p_text: 0.37,
          convergence_delta: 0.00041,
          top_attributed_tokens: [
            { token: 'dyspnea', attribution: 0.19, direction: 'increases_risk' },
            { token: 'stable', attribution: -0.09, direction: 'decreases_risk' },
          ],
          phi_protection: 'Raw clinical note text redacted and omitted from response.',
          is_synthetic: true,
        },
      })
      .mockResolvedValueOnce({
        data: {
          explainer: 'HeteroGNNExplainer',
          model_evidence: {
            target_ingredient_id: 1,
            target_ingredient_name: 'synth_warfarin',
            original_bpr_score: 1.05,
            score_after_xai: 1.05,
            prediction_invariance_diff: 0.0,
            top_graph_relationships: [
              { edge_type: 'patient->diagnosis', source: 'patient', target: '42731', importance: 0.91 },
            ],
            patient_feature_importances: [{ feature_name: 'age_norm', importance: 0.72 }],
          },
          safety_rules: {
            ddi_status: 'not_found',
            contraindication_status: 'not_found',
            severity: null,
            rule_identifiers: [],
            final_eligibility_decision: 'eligible',
            is_eligible: true,
            overridden_by_xai: false,
          },
          missing_information: [],
          is_synthetic: true,
          is_synthetic_rules: true,
        },
      });

    const { unmount } = renderAuthenticatedAt('/xai');
    const shapBtn = await screen.findByRole('button', { name: /Generate TreeSHAP Explanation/i });
    expect(screen.getAllByRole('tab')).toHaveLength(3);
    await user.click(shapBtn);
    expect(await screen.findByText(/creatinine_max/i)).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: /Integrated Gradients – Clinical Notes/i }));
    await user.click(
      screen.getByRole('button', { name: /Generate Clinical Note Attribution/i })
    );
    expect(
      await screen.findByText(/Raw clinical note text redacted and omitted/i)
    ).toBeInTheDocument();
    expect(screen.getAllByText('dyspnea').length).toBeGreaterThanOrEqual(1);

    await user.click(screen.getByRole('tab', { name: /GNNExplainer – Medication Ranking/i }));
    await user.click(
      screen.getByRole('button', { name: /Generate Medication Ranking Explanation/i })
    );
    expect(await screen.findByText(/Safety Screening Independent/i)).toBeInTheDocument();
    expect(screen.getByText(/overridden_by_xai: false/i)).toBeInTheDocument();
    expect(
      screen.getByRole('img', { name: /Graph explanation subgraph for synth_warfarin/i })
    ).toBeInTheDocument();
    unmount();

    // Verify Unified CDSS combines everything while keeping output_label and sections separated
    apiClient.post.mockResolvedValueOnce({
      data: {
        output_label: 'Medication Candidates (For Clinician Review)',
        generated_at_utc: '2026-12-10T17:10:00Z',
        decision_support_disclaimer: 'Not a prescribing tool.',
        is_synthetic: true,
        is_synthetic_rules: true,
        missing_information_warnings: ['Missing INR value.'],
        risk_assessment: {
          mortality: {
            endpoint: 'mortality',
            p_gbm: 0.35,
            p_text: 0.3,
            late_fusion_raw_prob: 0.34,
            calibrated_probability: 0.33,
            calibration_method: 'isotonic',
            calibration_status: 'fitted_on_validation',
            missing_note_fallback_used: false,
            missing_information_warnings: [],
            is_synthetic: true,
            data_source: 'synthetic',
          },
        },
        medication_candidates: {
          output_label: 'Medication Candidates (For Clinician Review)',
          eligible_candidates: [],
          flagged_candidates: [],
          unresolved_candidates: [],
          safety_rule_source: 'synthetic_reference_fixtures',
          is_synthetic_rules: true,
        },
        risk_prediction_explanations: {},
        medication_ranking_explanations: {},
      },
    });

    renderAuthenticatedAt('/decision-support');
    await user.click(await screen.findByRole('button', { name: /Run Decision Support Assessment/i }));
    expect(await screen.findByText('33.0%')).toBeInTheDocument();
    expect(screen.getAllByText(/Medication Candidates \(For Clinician Review\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Missing INR value/i)).toBeInTheDocument();
  });
});

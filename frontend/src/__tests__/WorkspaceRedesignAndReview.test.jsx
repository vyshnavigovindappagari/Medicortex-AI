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

function renderAt(path, role = 'clinician') {
  setStoredSession('valid-jwt', {
    user_id: 2,
    username: `${role}_user`,
    full_name: `Dr. ${role}`,
    email: `${role}@medicortex.test`,
    role,
    is_active: true,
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

describe('Workspace Redesign, Context Preservation & Clinician Review Workflow', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 2,
            username: 'clinician_user',
            full_name: 'Dr. clinician',
            email: 'clinician@medicortex.test',
            role: 'clinician',
            is_active: true,
          },
        });
      }
      if (url.startsWith('/api/v1/decision-support/reviews/by-assessment/')) {
        return Promise.reject({ response: { status: 404, data: { detail: 'Not found' } } });
      }
      return Promise.resolve({ data: {} });
    });
  });

  it('routes top-right profile menu items cleanly and supports backward-compatible route redirects', async () => {
    const user = userEvent.setup();
    renderAt('/medication-review');

    expect(
      await screen.findByRole('heading', { level: 2, name: /Medication Decision Support/i })
    ).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Profile & Security/i })).not.toBeInTheDocument();

    // Navigate via top-right profile menu to Security
    await user.click(screen.getByRole('button', { name: /Open profile menu/i }));
    await user.click(screen.getByRole('menuitem', { name: /Security/i }));
    expect(
      await screen.findByRole('heading', { level: 2, name: /Security & Session Controls/i })
    ).toBeInTheDocument();

    // Navigate via top-right profile menu to My Profile
    await user.click(screen.getByRole('button', { name: /Open profile menu/i }));
    await user.click(screen.getByRole('menuitem', { name: /My Profile/i }));
    expect(
      await screen.findByRole('heading', { level: 2, name: /My Profile/i })
    ).toBeInTheDocument();
  });

  it('runs concise Decision Support summary, saves & updates Clinician Review, and preserves context across navigation', async () => {
    const user = userEvent.setup();

    apiClient.post
      .mockResolvedValueOnce({
        data: {
          assessment_id: 'cdss-unit-001',
          output_label: 'Medication Candidates (For Clinician Review)',
          generated_at_utc: '2026-12-14T18:00:00Z',
          decision_support_disclaimer: 'Research prototype only.',
          is_synthetic: true,
          is_synthetic_rules: true,
          missing_information_warnings: [],
          risk_assessment: {
            mortality: {
              endpoint: 'mortality',
              p_gbm: 0.35,
              p_text: 0.28,
              late_fusion_raw_prob: 0.33,
              calibrated_probability: 0.31,
              calibration_method: 'isotonic',
              calibration_status: 'fitted_on_validation',
              missing_note_fallback_used: false,
              missing_information_warnings: [],
              is_synthetic: true,
              data_source: 'synthetic',
            },
            readmission_30d: {
              endpoint: 'readmission_30d',
              p_gbm: 0.44,
              p_text: 0.4,
              late_fusion_raw_prob: 0.43,
              calibrated_probability: 0.42,
              calibration_method: 'platt',
              calibration_status: 'fitted_on_validation',
              missing_note_fallback_used: false,
              missing_information_warnings: [],
              is_synthetic: true,
              data_source: 'synthetic',
            },
          },
          medication_candidates: {
            output_label: 'Medication Candidates (For Clinician Review)',
            safety_rule_source: 'synthetic_reference_csv',
            is_synthetic_rules: true,
            eligible_candidates: [
              {
                candidate_ingredient_id: 4,
                candidate_ingredient_name: 'synth_lisinopril',
                candidate_rank: 1,
                model_score: 1.4,
                ddi_status: 'not_found',
                contraindication_status: 'not_found',
                allergy_status: 'not_found',
                severity: null,
                rule_identifiers: [],
                interacting_ingredients: [],
                explanation: ['No rule matched.'],
                ddi_disclaimer: 'No interaction found in reference database; does not guarantee safety.',
                missing_clinical_information: [],
                final_eligibility_decision: 'eligible',
                is_eligible: true,
                rule_source: 'synthetic_reference_csv',
                rule_source_versions: ['SYNTHETIC_TEST_FIXTURE_V1'],
                is_synthetic_rules: true,
                ddi_details: [],
                contraindication_details: [],
                allergy_details: [],
                patient_specific_safety_factors: ['Active medications checked: 1 ingredient(s)'],
              },
            ],
            flagged_candidates: [],
            unresolved_candidates: [],
            clinician_review_summary: {
              safety_concerns: [],
            },
          },
          risk_prediction_explanations: {
            mortality: {
              structured_shap: {
                endpoint: 'mortality',
                explainer: 'shap.TreeExplainer',
                predicted_p_gbm: 0.35,
                shap_base_value: -0.2,
                top_contributing_features: [
                  {
                    feature_name: 'creatinine_max',
                    standardized_feature_value: 0.9,
                    shap_value: 0.14,
                    direction: 'increases_risk',
                  },
                ],
                is_synthetic: true,
              },
              clinical_note_integrated_gradients: {
                endpoint: 'mortality',
                status: 'attributed',
                predicted_p_text: 0.28,
                top_attributed_tokens: [
                  { token: 'dyspnea', attribution: 0.12, direction: 'increases_risk' },
                ],
                is_synthetic: true,
              },
            },
          },
          medication_ranking_explanations: {
            model_evidence: {
              target_ingredient_id: 4,
              target_ingredient_name: 'synth_lisinopril',
              original_bpr_score: 1.4,
              score_after_xai: 1.4,
              prediction_invariance_diff: 0.0,
              top_graph_relationships: [
                { edge_type: 'patient->diagnosis', source: 'diagnosis:4019', target: 'synth_lisinopril', importance: 0.88 },
              ],
            },
            safety_rules: {
              ddi_status: 'not_found',
              contraindication_status: 'not_found',
              final_eligibility_decision: 'eligible',
              is_eligible: true,
              overridden_by_xai: false,
            },
          },
          unified_narrative_summary: {
            executive_summary: 'Patient-level summary across risk and medication screening.',
          },
        },
      })
      .mockResolvedValueOnce({
        data: {
          review_id: 17,
          patient_identifier: 'session-patient-1',
          subject_id: null,
          assessment_identifier: 'cdss-unit-001',
          clinician_user_id: 2,
          clinician_username: 'clinician_user',
          clinician_full_name: 'Dr. clinician',
          clinician_role: 'clinician',
          risk_review_status: 'Reviewed',
          medication_reviews: [
            {
              candidate_ingredient_id: 4,
              candidate_ingredient_name: 'synth_lisinopril',
              candidate_rank: 1,
              decision: 'Accepted for Further Consideration',
              reason_comment: 'Proceed to team discussion.',
            },
          ],
          clinical_review_notes: 'Reviewed risk scores and safety screening.',
          review_status: 'Completed',
          is_synthetic_context: true,
          non_prescribing_notice: 'Not an automatic prescription.',
          created_at: '2026-12-14T18:01:00Z',
          updated_at: '2026-12-14T18:01:00Z',
        },
      });

    apiClient.patch.mockResolvedValueOnce({
      data: {
        review_id: 17,
        patient_identifier: 'session-patient-1',
        subject_id: null,
        assessment_identifier: 'cdss-unit-001',
        clinician_user_id: 2,
        clinician_username: 'clinician_user',
        clinician_full_name: 'Dr. clinician',
        clinician_role: 'clinician',
        risk_review_status: 'Requires Further Assessment',
        medication_reviews: [
          {
            candidate_ingredient_id: 4,
            candidate_ingredient_name: 'synth_lisinopril',
            candidate_rank: 1,
            decision: 'Accepted for Further Consideration',
            reason_comment: 'Proceed to team discussion.',
          },
        ],
        clinical_review_notes: 'Updated with repeat renal monitoring plan.',
        review_status: 'Requires Further Assessment',
        is_synthetic_context: true,
        non_prescribing_notice: 'Not an automatic prescription.',
        created_at: '2026-12-14T18:01:00Z',
        updated_at: '2026-12-14T18:02:00Z',
      },
    });

    renderAt('/decision-support');
    await user.click(
      await screen.findByRole('button', { name: /Run Decision Support Assessment/i })
    );

    expect(await screen.findByText('31.0%')).toBeInTheDocument();
    expect(screen.getByText('42.0%')).toBeInTheDocument();
    expect(screen.getByText(/Assessment ID: cdss-unit-001/i)).toBeInTheDocument();
    expect(
      screen.getByText(/This system supports clinical decision-making and does not replace professional clinical judgment/i)
    ).toBeInTheDocument();

    // Save Clinician Review
    await user.selectOptions(screen.getByLabelText(/Risk Assessment Review/i), 'Reviewed');
    await user.selectOptions(
      screen.getByLabelText(/Clinician Decision/i),
      'Accepted for Further Consideration'
    );
    await user.type(
      screen.getByLabelText(/Clinical Review Notes/i),
      'Reviewed risk scores and safety screening.'
    );
    await user.click(screen.getByRole('button', { name: /Save Review/i }));
    expect(await screen.findByText(/Clinician review saved to PostgreSQL/i)).toBeInTheDocument();

    // Button switches to Update Review
    await user.selectOptions(
      screen.getByLabelText(/Risk Assessment Review/i),
      'Requires Further Assessment'
    );
    await user.click(screen.getByRole('button', { name: /Update Review/i }));
    expect(await screen.findByText(/Clinician review updated in PostgreSQL/i)).toBeInTheDocument();

    // Navigate via preserved context links -> Risk Prediction & Medication Decision Support
    await user.click(screen.getByRole('link', { name: /View Detailed Risk Prediction/i }));
    expect(await screen.findByText(/Risk Contribution & Calibration Comparison/i)).toBeInTheDocument();
    expect(screen.getByText(/Assessment: cdss-unit-001/i)).toBeInTheDocument();

    await user.click(screen.getByRole('link', { name: /View Decision Support Summary/i }));
    await user.click(await screen.findByRole('link', { name: /View Medication Decision Support/i }));
    expect(
      await screen.findByRole('heading', { name: /Screened Medication Candidates/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/Assessment: cdss-unit-001/i)).toBeInTheDocument();
  });
});

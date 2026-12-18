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
    user_id: role === 'clinician' ? 2 : 3,
    username: `${role}_user`,
    full_name: `Dr. ${role}`,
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

describe('Phase 19 Patient-Centric Medication Support & Cross-Patient Isolation', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.resetAllMocks();
  });

  it('switches patients via clinical-context hydration, separates evidence collapse & model_score=null, and hides catalog from clinicians', async () => {
    const user = userEvent.setup();

    apiClient.get.mockImplementation((url, cfg) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 2,
            username: 'clinician_user',
            full_name: 'Dr. clinician',
            role: 'clinician',
            is_active: true,
          },
        });
      }
      if (url === '/api/v1/patients') {
        return Promise.resolve({
          data: {
            items: [
              { subject_id: 101, gender: 'F', dob: '1965-03-12', split_group: 'test' },
              { subject_id: 202, gender: 'M', dob: '1958-09-24', split_group: 'test' },
            ],
            total: 2,
          },
        });
      }
      if (url === '/api/v1/patients/202/clinical-context') {
        return Promise.resolve({
          data: {
            subject_id: 202,
            patient_key: 'patient-202',
            gender: 'M',
            dob: '1958-09-24',
            age_at_admission: 67.5,
            is_age_89_plus: false,
            hadm_id: 88,
            vitals_and_labs: { creatinine: 1.1, inr: 1.0 },
            timestamped_measurements: [],
            pre_index_diagnoses: [{ icd_code: '25000', is_billing_code: false }],
            historical_medications: [{ ingredient_id: 6, drug_name: 'synth_metformin' }],
            active_ingredient_ids: [6],
            known_allergy_classes: null,
            clinical_note_available: false,
            data_availability: { available_vitals_labs_count: 2, diagnoses_count: 1 },
            missing_fields: ['Allergy history unknown.'],
          },
        });
      }
      if (url === '/api/v1/patient-medication-support/patients/patient-202/assessments') {
        expect(cfg?.params?.subject_id).toBe(202);
        return Promise.resolve({ data: [] });
      }
      return Promise.resolve({ data: [] });
    });

    const assessment202 = {
      assessment_id: 55,
      assessment_uuid: 'med-assess-pt202',
      patient_key: 'patient-202',
      subject_id: 202,
      hadm_id: 88,
      output_label: 'Medication Candidates (For Clinician Review)',
      context_status: 'partial_context',
      context_snapshot: {
        pre_index_diagnoses: ['25000'],
        abnormal_observations: [],
      },
      data_availability: {
        has_diagnoses: true,
        diagnoses_count: 1,
        vitals_labs_count: 2,
        allergies_documented: false,
      },
      missing_information: ['Allergy history undocumented (unknown; never assumed absent).'],
      leakage_checks_passed: true,
      is_synthetic: true,
      clinical_notice: 'Synthetic research scope only.',
      empty_state_reason: null,
      counts_by_source: { model_supported: 1, evidence_supported: 1 },
      counts_by_safety: { eligible: 0, flagged: 0, unresolved: 2 },
      created_at_utc: '2026-12-15T12:00:00Z',
      candidates: [
        {
          patient_candidate_id: 501,
          patient_assessment_id: 55,
          candidate_id: 7,
          patient_key: 'patient-202',
          subject_id: 202,
          ingredient_id: 6,
          generic_name: 'synth_metformin',
          active_ingredient: 'synth_metformin',
          candidate_source: 'model_supported',
          in_trained_model_vocab: true,
          model_score: 1.54,
          model_version: '7.1.0',
          model_provenance: 'branch_b_graphsage_bpr (synthetic vocab)',
          patient_rationale: 'Linked to diagnosis 25000 for Patient 202.',
          supporting_context: { matched_diagnoses: ['25000'] },
          kg_evidence: [],
          safety_status: 'unresolved',
          safety_screening: {
            overall_category: 'unresolved',
            final_eligibility_decision: 'unresolved',
            ddi_status: 'not_found',
            contraindication_status: 'not_found',
            allergy_status: 'unresolved',
            severity: null,
            explanation: [],
            missing_clinical_information: ['Allergy history is undocumented (unknown).'],
            rule_source: 'synthetic_reference_csv',
            is_synthetic_rules: true,
          },
          regulatory_evidence: [],
          missing_information: ['Allergy history is undocumented (unknown).'],
          is_synthetic: true,
          generated_at_utc: '2026-12-15T12:00:00Z',
          current_decision: null,
        },
        {
          patient_candidate_id: 502,
          patient_assessment_id: 55,
          candidate_id: 20,
          patient_key: 'patient-202',
          subject_id: 202,
          ingredient_id: null,
          generic_name: 'PATIENT202-EVIDENCE-ONLY',
          active_ingredient: 'pt202ev',
          candidate_source: 'evidence_supported',
          in_trained_model_vocab: false,
          model_score: null,
          model_version: null,
          model_provenance: 'verified_regulatory_evidence',
          patient_rationale: 'Matched validated ICD 250 for Patient 202.',
          supporting_context: { matched_diagnoses: ['25000'] },
          kg_evidence: [],
          safety_status: 'unresolved',
          safety_screening: {
            overall_category: 'unresolved',
            final_eligibility_decision: 'unresolved',
            ddi_status: 'unresolved',
            contraindication_status: 'unresolved',
            allergy_status: 'unresolved',
            severity: null,
            explanation: [],
            missing_clinical_information: ['No normalized ingredient_id.'],
            rule_source: 'synthetic_reference_csv',
            is_synthetic_rules: true,
          },
          regulatory_evidence: [
            {
              approval_id: 77,
              jurisdiction: 'FDA',
              approval_status: 'newly_approved',
              verification_status: 'verified_official',
              approval_date: '2026-03-01',
              application_or_doc_ref: 'NDA299502',
              official_source_url:
                'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=299502',
              link_scope: 'record_specific',
              source_display_name: 'U.S. FDA Drugs@FDA (Official Approvals Database)',
              document_reference: 'Drugs@FDA Application NDA299502',
              evidence_excerpt: 'Verified indication excerpt for 250.',
              retrieved_at_utc: '2026-12-15T11:00:00Z',
              source_key: 'fda_drugsfda',
            },
          ],
          missing_information: ['Out-of-vocabulary evidence candidate.'],
          is_synthetic: false,
          generated_at_utc: '2026-12-15T12:00:00Z',
          current_decision: null,
        },
      ],
    };

    apiClient.post.mockImplementation((url) => {
      if (url === '/api/v1/patient-medication-support/assessments') {
        return Promise.resolve({ data: assessment202 });
      }
      return Promise.resolve({ data: {} });
    });

    renderAt('/patients', 'clinician');
    expect(await screen.findByText('#202')).toBeInTheDocument();
    // Global Regulatory Catalog link is separated from primary clinician nav
    expect(screen.queryByRole('link', { name: /Regulatory Catalog/i })).not.toBeInTheDocument();

    // Select Patient #202 directly into Medication Support
    const medSupportBtns = screen.getAllByRole('button', { name: /Medication Support/i });
    await user.click(medSupportBtns[1]);

    expect((await screen.findAllByText(/patient-202/i)).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Unknown \/ Undocumented/i)).toBeInTheDocument();

    // Run Patient-Specific Assessment
    await user.click(screen.getByRole('button', { name: /Evaluate Patient Medication Support/i }));

    expect(await screen.findByText('PATIENT202-EVIDENCE-ONLY')).toBeInTheDocument();
    expect(screen.getByText(/Out-of-Vocab \(model_score=null\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Model Score: 1\.540/i)).toBeInTheDocument();

    // View Regulatory Evidence is collapsed by default
    expect(screen.queryByText(/Drugs@FDA Application NDA299502/i)).not.toBeInTheDocument();
    const viewEvBtns = screen.getAllByRole('button', { name: /View Regulatory Evidence/i });
    await user.click(viewEvBtns[1]);
    expect(await screen.findByText(/Drugs@FDA Application NDA299502/i)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /Open Official Source/i })
    ).toHaveAttribute(
      'href',
      'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=299502'
    );
  });

  it('shows explicit empty state without global catalog fallback when patient context yields no candidates', async () => {
    const user = userEvent.setup();
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: { user_id: 3, username: 'res', full_name: 'Sam Res', role: 'researcher', is_active: true },
        });
      }
      return Promise.resolve({ data: [] });
    });
    apiClient.post.mockResolvedValueOnce({
      data: {
        assessment_id: 90,
        assessment_uuid: 'med-assess-empty',
        patient_key: 'session-patient-1',
        subject_id: null,
        hadm_id: null,
        output_label: 'Medication Candidates (For Clinician Review)',
        context_status: 'unresolved_insufficient_context',
        context_snapshot: { abnormal_observations: [] },
        data_availability: { vitals_labs_count: 0, diagnoses_count: 0 },
        missing_information: ['No diagnoses provided.'],
        leakage_checks_passed: true,
        is_synthetic: true,
        clinical_notice: 'Research only.',
        empty_state_reason: 'No diagnoses or medication history exist.',
        counts_by_source: { model_supported: 0, evidence_supported: 0 },
        counts_by_safety: { eligible: 0, flagged: 0, unresolved: 0 },
        candidates: [],
        created_at_utc: '2026-12-15T12:10:00Z',
      },
    });

    renderAt('/medications', 'researcher');
    await user.click(await screen.findByRole('button', { name: /Evaluate Patient Medication Support/i }));

    expect(
      await screen.findByText(
        /No patient-specific medication candidates could be established from the available clinical information/i
      )
    ).toBeInTheDocument();
    expect(screen.getByText(/No diagnoses or medication history exist/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Review Decision/i })).not.toBeInTheDocument();
  });
});

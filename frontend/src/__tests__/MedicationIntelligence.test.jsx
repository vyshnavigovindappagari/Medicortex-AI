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

function renderIntelligencePage(role = 'clinician') {
  setStoredSession('valid-jwt', {
    user_id: 2,
    username: `${role}_user`,
    full_name: `Dr. ${role}`,
    role,
    is_active: true,
  });

  return render(
    <AuthProvider>
      <ClinicalSessionProvider>
        <MemoryRouter initialEntries={['/medication-intelligence']}>
          <AppRoutes />
        </MemoryRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

const SAMPLE_SOURCES = [
  {
    source_id: 1,
    source_key: 'fda_drugsfda',
    source_name: 'U.S. FDA Drugs@FDA (Official Approvals Database)',
    jurisdiction: 'FDA',
    official_url: 'https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda',
    documentation_url: 'https://open.fda.gov/apis/drug/drugsfda/',
    license_or_access_note: 'Public API',
    sync_status: 'synced',
    last_attempt_at_utc: '2026-12-14T18:00:00Z',
    last_successful_sync_at_utc: '2026-12-14T18:00:00Z',
    last_error: null,
    records_synced_count: 1,
  },
  {
    source_id: 2,
    source_key: 'cdsco_approvals',
    source_name: 'CDSCO Official Approved New Drugs Registry',
    jurisdiction: 'CDSCO',
    official_url: 'https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/',
    documentation_url: null,
    license_or_access_note: 'Verified snapshot only',
    sync_status: 'unavailable',
    last_attempt_at_utc: '2026-12-14T18:00:00Z',
    last_successful_sync_at_utc: null,
    last_error: 'CDSCO source unreachable offline.',
    records_synced_count: 0,
  },
];

const SAMPLE_CANDIDATES_RESPONSE = {
  output_label: 'Medication Candidates (For Clinician Review)',
  generated_at_utc: '2026-12-14T18:05:00Z',
  patient_reference: 'session-patient-1',
  clinical_notice: 'Research prototype only.',
  total_candidates: 2,
  counts_by_type: {
    existing_model_supported: 1,
    newly_approved_evidence_supported: 1,
    insufficient_evidence: 0,
  },
  counts_by_safety: {
    eligible: 1,
    flagged: 0,
    unresolved: 1,
  },
  candidates: [
    {
      candidate_id: 1,
      canonical_key: 'ing:synthlisinopril',
      ingredient_id: 4,
      generic_name: 'synth_lisinopril',
      brand_names: [],
      active_ingredient: 'synth_lisinopril',
      drug_class: 'Synthetic Branch B Knowledge Graph Vocabulary',
      dosage_forms: [],
      routes: [],
      approved_indications: [],
      approved_icd_prefixes: [],
      contraindications_summary: '',
      interactions_summary: '',
      candidate_category: 'existing_model_supported',
      in_trained_model_vocab: true,
      model_ranking_status: 'supported',
      model_score: 1.42,
      model_version: '7.1.0',
      provenance_type: 'synthetic_model_vocab',
      is_synthetic: true,
      evidence_completeness_status: 'partial',
      inclusion_rationale: 'Included from trained Branch B synthetic GraphSAGE+BPR vocabulary.',
      graph_relationship_evidence: [],
      regulatory_approvals: [],
      kg_edges: [],
      safety_screening: {
        overall_category: 'eligible',
        final_eligibility_decision: 'eligible',
        ddi_status: 'not_found',
        contraindication_status: 'not_found',
        allergy_status: 'not_found',
        severity: null,
        explanation: ['No configured safety rule matched.'],
        missing_clinical_information: [],
        rule_source: 'synthetic_reference_csv',
        is_synthetic_rules: true,
      },
      missing_data_warnings: [],
      current_decision: null,
    },
    {
      candidate_id: 9,
      canonical_key: 'ing:novelinib',
      ingredient_id: null,
      generic_name: 'NOVELINIB',
      brand_names: ['NOVELIX'],
      active_ingredient: 'NOVELINIB MESYLATE',
      drug_class: 'Kinase Inhibitor [EPC]',
      dosage_forms: ['TABLET'],
      routes: ['ORAL'],
      approved_indications: ['Indicated for adult targeted oncology management.'],
      approved_icd_prefixes: [],
      contraindications_summary: 'Severe hepatic impairment.',
      interactions_summary: 'Strong CYP3A4 inhibitors.',
      candidate_category: 'newly_approved_evidence_supported',
      in_trained_model_vocab: false,
      model_ranking_status: 'unavailable_out_of_vocab',
      model_score: null,
      model_version: null,
      provenance_type: 'verified_regulatory_evidence',
      is_synthetic: false,
      evidence_completeness_status: 'complete',
      inclusion_rationale: 'Included from verified FDA Drugs@FDA approval intelligence.',
      graph_relationship_evidence: [],
      regulatory_approvals: [
        {
          approval_id: 1,
          jurisdiction: 'FDA',
          approval_status: 'newly_approved',
          verification_status: 'verified_official',
          approval_date: '2026-06-15',
          application_or_doc_ref: 'NDA219001',
          official_source_url: 'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=219001',
          document_reference: 'Drugs@FDA Application NDA219001',
          evidence_excerpt: 'Official openFDA ORIG approval record.',
          retrieved_at_utc: '2026-12-14T18:00:00Z',
          source_key: 'fda_drugsfda',
        },
      ],
      kg_edges: [
        {
          edge_id: 5,
          relation_type: 'medication_regulatory_approval',
          target_node_type: 'regulatory_approval',
          target_node_key: 'approval:FDA:NDA219001',
          target_node_label: 'FDA — Drugs@FDA Application NDA219001 (newly_approved)',
          provenance_source: 'fda_drugsfda',
          evidence_url: 'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=219001',
          is_synthetic: false,
          is_verified: true,
          metadata_json: {},
        },
      ],
      safety_screening: {
        overall_category: 'unresolved',
        final_eligibility_decision: 'unresolved',
        ddi_status: 'unresolved',
        contraindication_status: 'unresolved',
        allergy_status: 'unresolved',
        severity: null,
        explanation: [],
        missing_clinical_information: ['Candidate medication lacks a normalized ingredient_id.'],
        rule_source: 'synthetic_reference_csv',
        is_synthetic_rules: true,
      },
      missing_data_warnings: ['Out-of-vocabulary medicine: excluded from frozen GraphSAGE+BPR model scoring.'],
      current_decision: null,
    },
  ],
};

describe('Phase 17 Medication Intelligence Explorer, Evidence, Clinician Approval & RBAC', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.resetAllMocks();
  });

  it('displays FDA/CDSCO source states, candidate evidence modal, and clinician approval confirmation flow', async () => {
    const user = userEvent.setup();

    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: { user_id: 2, username: 'clinician_user', full_name: 'Dr. clinician', role: 'clinician', is_active: true },
        });
      }
      if (url === '/api/v1/medication-intelligence/sources/status') {
        return Promise.resolve({ data: SAMPLE_SOURCES });
      }
      if (url === '/api/v1/medication-reviews/history') {
        return Promise.resolve({ data: { items: [], total: 0, limit: 30, offset: 0 } });
      }
      return Promise.resolve({ data: {} });
    });

    apiClient.post.mockImplementation((url) => {
      if (url === '/api/v1/medication-intelligence/candidates/evaluate') {
        return Promise.resolve({ data: SAMPLE_CANDIDATES_RESPONSE });
      }
      if (url.includes('/api/v1/medication-reviews/') && url.endsWith('/decision')) {
        return Promise.resolve({
          data: {
            decision_id: 41,
            candidate_id: 1,
            candidate_generic_name: 'synth_lisinopril',
            patient_reference: 'session-patient-1',
            subject_id: null,
            assessment_identifier: null,
            clinician_id: 2,
            clinician_username: 'clinician_user',
            clinician_full_name: 'Dr. clinician',
            clinician_role: 'clinician',
            decision_status: 'Approved',
            clinical_justification: 'Electrolytes and BP reviewed; appropriate for discussion.',
            warning_acknowledged: false,
            evidence_snapshot_json: {},
            evidence_snapshot_hash: 'a'.repeat(64),
            safety_review_status: 'eligible',
            candidate_provenance: 'synthetic_model_vocab',
            model_version: '7.1.0',
            supersedes_decision_id: null,
            revision_number: 1,
            non_prescribing_notice: 'Not an automatic prescription.',
            created_at_utc: '2026-12-14T18:10:00Z',
            updated_at_utc: '2026-12-14T18:10:00Z',
          },
        });
      }
      return Promise.resolve({ data: {} });
    });

    renderIntelligencePage('clinician');

    expect(await screen.findByText('NOVELINIB')).toBeInTheDocument();
    expect(screen.getByText(/CDSCO source unreachable offline/i)).toBeInTheDocument();
    expect(screen.getByText(/Out-of-Vocab \(N\/A\)/i)).toBeInTheDocument();
    expect(screen.getByText(/BPR: 1\.420/i)).toBeInTheDocument();

    // Open Evidence Details Modal for NOVELINIB
    const inspectBtns = screen.getAllByRole('button', { name: /Inspect Evidence/i });
    await user.click(inspectBtns[1]);
    expect((await screen.findAllByText(/Drugs@FDA Application NDA219001/i)).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Indicated for adult targeted oncology management/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Close evidence details/i }));

    // Open Clinician Review Dialog for NOVELINIB (unresolved safety -> Approve button disabled!)
    const reviewBtns = screen.getAllByRole('button', { name: /Review Decision/i });
    await user.click(reviewBtns[1]);
    expect(await screen.findByText(/Approval Policy Notice/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Approve Candidate/i })).toBeDisabled();
    await user.click(screen.getByRole('button', { name: /Close decision dialog/i }));

    // Now review eligible candidate synth_lisinopril -> Approve with justification & confirmation
    await user.click(reviewBtns[0]);
    await user.type(
      screen.getByLabelText(/Clinical Justification/i),
      'Electrolytes and BP reviewed; appropriate for discussion.'
    );
    await user.click(screen.getByRole('button', { name: /Review & Confirm Decision/i }));
    expect(await screen.findByText(/Confirm Immutable Decision Submission/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Confirm & Submit Decision/i }));

    expect(await screen.findByText(/Recorded 'Approved' \(Revision #1\)/i)).toBeInTheDocument();
  });

  it('hides clinician decision actions for Admin and Researcher accounts', async () => {
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: { user_id: 1, username: 'admin_user', full_name: 'Dr. admin', role: 'admin', is_active: true },
        });
      }
      if (url === '/api/v1/medication-intelligence/sources/status') {
        return Promise.resolve({ data: SAMPLE_SOURCES });
      }
      if (url === '/api/v1/medication-reviews/history') {
        return Promise.resolve({ data: { items: [], total: 0, limit: 30, offset: 0 } });
      }
      return Promise.resolve({ data: {} });
    });
    apiClient.post.mockImplementation((url) => {
      if (url === '/api/v1/medication-intelligence/candidates/evaluate') {
        return Promise.resolve({ data: SAMPLE_CANDIDATES_RESPONSE });
      }
      return Promise.resolve({ data: {} });
    });

    renderIntelligencePage('admin');
    expect(await screen.findByText('NOVELINIB')).toBeInTheDocument();
    expect(
      screen.getByText(/Only Clinician accounts may approve or reject candidates/i)
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Review Decision/i })).not.toBeInTheDocument();
  });
});

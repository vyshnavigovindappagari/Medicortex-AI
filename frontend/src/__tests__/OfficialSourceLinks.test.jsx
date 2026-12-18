import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';
import { apiClient, setStoredSession } from '../api/client';
import { OfficialSourceLink } from '../components/OfficialSourceLink';
import { AuthProvider } from '../context/AuthContext';
import { ClinicalSessionProvider } from '../context/ClinicalSessionContext';
import { validateOfficialSourceUrl } from '../utils/urlValidation';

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

describe('Phase 18C Official URL Validation & Regulatory Link Rendering', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.resetAllMocks();
  });

  it('allows only HTTPS URLs from approved FDA and CDSCO domains and rejects unsafe inputs', () => {
    expect(
      validateOfficialSourceUrl('https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda').valid
    ).toBe(true);
    expect(validateOfficialSourceUrl('https://open.fda.gov/apis/drug/drugsfda/').valid).toBe(true);
    expect(
      validateOfficialSourceUrl(
        'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=208573'
      ).valid
    ).toBe(true);
    expect(
      validateOfficialSourceUrl('https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/')
        .valid
    ).toBe(true);
    expect(
      validateOfficialSourceUrl('https://www.cdsco.gov.in/opencms/opencms/en/Approval_new/').valid
    ).toBe(true);

    // Reject javascript:, data:, http:, relative URLs, spoofed subdomains, API JSON URL, empty
    expect(validateOfficialSourceUrl('javascript:alert(1)').valid).toBe(false);
    expect(validateOfficialSourceUrl('data:text/html,<script>alert(1)</script>').valid).toBe(false);
    expect(
      validateOfficialSourceUrl('http://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda').valid
    ).toBe(false);
    expect(validateOfficialSourceUrl('/relative/path').valid).toBe(false);
    expect(validateOfficialSourceUrl('https://evil.example.com/drugsfda').valid).toBe(false);
    expect(validateOfficialSourceUrl('https://fda.gov.evil.com/phish').valid).toBe(false);
    expect(validateOfficialSourceUrl('https://api.fda.gov/drug/drugsfda.json').valid).toBe(false);
    expect(validateOfficialSourceUrl('').valid).toBe(false);
    expect(validateOfficialSourceUrl(null).valid).toBe(false);
  });

  it('renders disabled unavailable state for missing, invalid-domain, or malformed URLs', () => {
    render(
      <div>
        <OfficialSourceLink url={null} sourceName="Missing Source" />
        <OfficialSourceLink url="https://untrusted.example.org/drugs" sourceName="Spoofed" />
        <OfficialSourceLink url="javascript:alert(1)" sourceName="XSS" />
      </div>
    );

    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    expect(screen.getAllByText(/Official Source Link Unavailable/i)).toHaveLength(3);
  });

  it('prevents parent container click interception via stopPropagation', async () => {
    const user = userEvent.setup();
    const parentClick = vi.fn();
    render(
      <div onClick={parentClick}>
        <OfficialSourceLink
          url="https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda"
          sourceName="FDA Drugs@FDA"
        />
      </div>
    );

    const anchor = screen.getByRole('link', { name: /Open Official Source: FDA Drugs@FDA/i });
    expect(anchor).toHaveAttribute(
      'href',
      'https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda'
    );
    expect(anchor).toHaveAttribute('target', '_blank');
    expect(anchor).toHaveAttribute('rel', 'noopener noreferrer');

    await user.click(anchor);
    expect(parentClick).not.toHaveBeenCalled();
  });

  it('renders valid FDA, openFDA docs, CDSCO unavailable state, label-only badge, and record-specific links across candidates', async () => {
    setStoredSession('valid-jwt', {
      user_id: 2,
      username: 'clinician_user',
      full_name: 'Dr. Clinician',
      role: 'clinician',
      is_active: true,
    });

    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 2,
            username: 'clinician_user',
            full_name: 'Dr. Clinician',
            role: 'clinician',
            is_active: true,
          },
        });
      }
      if (url === '/api/v1/medication-intelligence/sources/status') {
        return Promise.resolve({
          data: [
            {
              source_id: 1,
              source_key: 'fda_drugsfda',
              source_name: 'U.S. FDA Drugs@FDA (Official Approvals Database)',
              jurisdiction: 'FDA',
              official_url: 'https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda',
              documentation_url: 'https://open.fda.gov/apis/drug/drugsfda/',
              license_or_access_note: 'Public API',
              sync_status: 'synced',
              last_attempt_at_utc: '2026-12-15T09:00:00Z',
              last_successful_sync_at_utc: '2026-12-15T09:00:00Z',
              last_error: null,
              records_synced_count: 2,
            },
            {
              source_id: 2,
              source_key: 'fda_label',
              source_name: 'U.S. FDA Structured Prescribing Labels (Label Evidence Only)',
              jurisdiction: 'FDA',
              official_url: 'https://open.fda.gov/apis/drug/label/',
              documentation_url: null,
              license_or_access_note: 'Label evidence only',
              sync_status: 'synced',
              last_attempt_at_utc: '2026-12-15T09:00:00Z',
              last_successful_sync_at_utc: '2026-12-15T09:00:00Z',
              last_error: null,
              records_synced_count: 1,
            },
            {
              source_id: 3,
              source_key: 'cdsco_approvals',
              source_name: 'CDSCO Official Approved New Drugs Registry',
              jurisdiction: 'CDSCO',
              official_url:
                'https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/',
              documentation_url: null,
              license_or_access_note: 'Verified snapshot only',
              sync_status: 'unavailable',
              last_attempt_at_utc: '2026-12-15T09:00:00Z',
              last_successful_sync_at_utc: null,
              last_error: 'CDSCO portal unreachable.',
              records_synced_count: 0,
            },
          ],
        });
      }
      if (url === '/api/v1/medication-reviews/history') {
        return Promise.resolve({ data: { items: [], total: 0, limit: 30, offset: 0 } });
      }
      return Promise.resolve({ data: {} });
    });

    apiClient.post.mockImplementation((url) => {
      if (url === '/api/v1/medication-intelligence/candidates/evaluate') {
        return Promise.resolve({
          data: {
            output_label: 'Medication Candidates (For Clinician Review)',
            generated_at_utc: '2026-12-15T09:01:00Z',
            patient_reference: 'session-patient-1',
            clinical_notice: 'Synthetic research only.',
            total_candidates: 2,
            counts_by_type: {
              existing_model_supported: 1,
              newly_approved_evidence_supported: 1,
              insufficient_evidence: 0,
            },
            counts_by_safety: { eligible: 1, flagged: 0, unresolved: 1 },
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
                model_score: 1.25,
                model_version: '7.1.0',
                provenance_type: 'synthetic_model_vocab',
                is_synthetic: true,
                evidence_completeness_status: 'partial',
                inclusion_rationale: 'Trained Branch B synthetic vocabulary.',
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
                  explanation: [],
                  missing_clinical_information: [],
                  rule_source: 'synthetic_reference_csv',
                  is_synthetic_rules: true,
                },
                missing_data_warnings: [],
                current_decision: null,
              },
              {
                candidate_id: 10,
                canonical_key: 'ing:venetoclax',
                ingredient_id: null,
                generic_name: 'VENETOCLAX',
                brand_names: ['VENCLEXTA'],
                active_ingredient: 'VENETOCLAX',
                drug_class: 'BCL-2 Inhibitor',
                dosage_forms: ['TABLET'],
                routes: ['ORAL'],
                approved_indications: ['Chronic lymphocytic leukemia.'],
                approved_icd_prefixes: [],
                contraindications_summary: '',
                interactions_summary: '',
                candidate_category: 'newly_approved_evidence_supported',
                in_trained_model_vocab: false,
                model_ranking_status: 'unavailable_out_of_vocab',
                model_score: null,
                model_version: null,
                provenance_type: 'verified_regulatory_evidence',
                is_synthetic: false,
                evidence_completeness_status: 'complete',
                inclusion_rationale: 'Verified FDA approval record.',
                graph_relationship_evidence: [],
                regulatory_approvals: [
                  {
                    approval_id: 1,
                    jurisdiction: 'FDA',
                    approval_status: 'previously_approved',
                    verification_status: 'verified_official',
                    approval_date: '2016-04-11',
                    application_or_doc_ref: 'NDA208573',
                    official_source_url:
                      'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=208573',
                    link_scope: 'record_specific',
                    source_display_name: 'U.S. FDA Drugs@FDA (Official Approvals Database)',
                    document_reference: 'Drugs@FDA Application NDA208573',
                    evidence_excerpt: 'Official Drugs@FDA record.',
                    retrieved_at_utc: '2026-12-15T09:00:00Z',
                    source_key: 'fda_drugsfda',
                  },
                ],
                kg_edges: [],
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
                missing_data_warnings: ['Out-of-vocab.'],
                current_decision: null,
              },
            ],
          },
        });
      }
      return Promise.resolve({ data: {} });
    });

    render(
      <AuthProvider>
        <ClinicalSessionProvider>
          <MemoryRouter initialEntries={['/medication-intelligence']}>
            <AppRoutes />
          </MemoryRouter>
        </ClinicalSessionProvider>
      </AuthProvider>
    );

    expect(await screen.findByText('VENETOCLAX')).toBeInTheDocument();
    expect(screen.getByText('synth_lisinopril')).toBeInTheDocument();
    expect(screen.getByText('Source Unavailable')).toBeInTheDocument();
    expect(screen.getByText(/Label Evidence Only — does not establish FDA approval/i)).toBeInTheDocument();

    const fdaLinks = screen.getAllByRole('link', {
      name: /Open Official Source: U\.S\. FDA Drugs@FDA \(Official Approvals Database\)/i,
    });
    expect(
      fdaLinks.some(
        (a) =>
          a.getAttribute('href') ===
          'https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda'
      )
    ).toBe(true);

    const apiDocsLink = screen.getByRole('link', { name: /openFDA API Docs/i });
    expect(apiDocsLink).toHaveAttribute('href', 'https://open.fda.gov/apis/drug/drugsfda/');

    const cdscoLink = screen.getByRole('link', {
      name: /Open Official Source: CDSCO Official Approved New Drugs Registry/i,
    });
    expect(cdscoLink).toHaveAttribute(
      'href',
      'https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/'
    );

    // Record-specific link on newly discovered candidate row
    const recordLinks = screen.getAllByRole('link', { name: /Open Official Source/i });
    const applLink = recordLinks.find(
      (a) =>
        a.getAttribute('href') ===
        'https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=208573'
    );
    expect(applLink).toBeTruthy();
  });
});

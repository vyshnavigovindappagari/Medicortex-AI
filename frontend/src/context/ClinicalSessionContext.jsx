import { createContext, useCallback, useContext, useMemo, useState } from 'react';
import {
  createHighRiskSyntheticPreset,
  createInitialPatientInput,
  sanitizePatientPayload,
} from '../utils/clinicalDefaults';

const ClinicalSessionContext = createContext(null);

const DEFAULT_PATIENT_CONTEXT = {
  patientIdentifier: 'session-patient-1',
  subjectId: null,
  gender: 'F',
  splitGroup: null,
};

export function ClinicalSessionProvider({ children }) {
  // Clinical data remains strictly in memory for the active browser session;
  // raw clinical notes are never persisted to storage or URL parameters.
  const [patientDraft, setPatientDraft] = useState(() => createInitialPatientInput());
  const [activePatientContext, setActivePatientContext] = useState(DEFAULT_PATIENT_CONTEXT);
  const [currentAssessmentId, setCurrentAssessmentId] = useState(null);
  const [validationResult, setValidationResult] = useState(null);
  const [lastRiskResult, setLastRiskResult] = useState(null);
  const [lastMedResult, setLastMedResult] = useState(null);
  const [lastXaiResult, setLastXaiResult] = useState(null);
  const [lastUnifiedResult, setLastUnifiedResult] = useState(null);
  const [lastPatientAssessment, setLastPatientAssessment] = useState(null);
  const [patientContextMeta, setPatientContextMeta] = useState(null);
  const [lastClinicianReview, setLastClinicianReview] = useState(null);
  const [sessionAssessments, setSessionAssessments] = useState([]);
  const [assessmentVersion, setAssessmentVersion] = useState(0);

  const updatePatientDraft = useCallback((updater) => {
    setPatientDraft((prev) =>
      typeof updater === 'function' ? updater(prev) : { ...prev, ...updater }
    );
    setValidationResult(null);
  }, []);

  const applyPreset = useCallback((presetKey) => {
    if (presetKey === 'high_risk') {
      setPatientDraft(createHighRiskSyntheticPreset());
      setActivePatientContext({
        patientIdentifier: 'synthetic-high-risk-case',
        subjectId: null,
        gender: 'M',
        splitGroup: 'synthetic',
      });
    } else {
      setPatientDraft(createInitialPatientInput());
      setActivePatientContext(DEFAULT_PATIENT_CONTEXT);
    }
    setCurrentAssessmentId(null);
    setLastClinicianReview(null);
    setValidationResult(null);
  }, []);

  const selectPatientRecord = useCallback((patientRecord) => {
    if (!patientRecord || !patientRecord.subject_id) return;
    const subjId = Number(patientRecord.subject_id);
    setActivePatientContext({
      patientIdentifier: `patient-${subjId}`,
      subjectId: subjId,
      gender: patientRecord.gender || null,
      splitGroup: patientRecord.split_group || null,
    });
    if (patientRecord.gender) {
      setPatientDraft((prev) => ({
        ...prev,
        gender: patientRecord.gender,
      }));
    }
    setCurrentAssessmentId(null);
    setLastPatientAssessment(null);
    setLastMedResult(null);
    setLastRiskResult(null);
    setLastXaiResult(null);
    setLastUnifiedResult(null);
    setLastClinicianReview(null);
  }, []);

  const hydratePatientRecordContext = useCallback((patientRecord, clinicalContext) => {
    const subjId = Number(clinicalContext?.subject_id ?? patientRecord?.subject_id);
    if (!subjId) return;

    setActivePatientContext({
      patientIdentifier: clinicalContext?.patient_key || `patient-${subjId}`,
      subjectId: subjId,
      gender: clinicalContext?.gender || patientRecord?.gender || null,
      splitGroup: patientRecord?.split_group || null,
      hadmId: clinicalContext?.hadm_id ?? null,
    });

    const baseDraft = createInitialPatientInput();
    const emptyVitals = {};
    for (const k of Object.keys(baseDraft.vitals_and_labs || {})) {
      emptyVitals[k] = clinicalContext?.vitals_and_labs?.[k] ?? null;
    }

    setPatientDraft({
      ...baseDraft,
      age_at_admission: clinicalContext?.age_at_admission ?? 60,
      gender: clinicalContext?.gender || patientRecord?.gender || 'F',
      is_age_89_plus: Boolean(clinicalContext?.is_age_89_plus),
      has_icu_stay: false,
      icu_stay_count: 0,
      admission_time: clinicalContext?.admission_time || null,
      prediction_index_time: clinicalContext?.prediction_index_time || null,
      vitals_and_labs: emptyVitals,
      timestamped_measurements: clinicalContext?.timestamped_measurements || [],
      pre_index_diagnoses: clinicalContext?.pre_index_diagnoses || [],
      historical_medications: clinicalContext?.historical_medications || [],
      clinical_note_text: null,
      note_charttime: clinicalContext?.clinical_note_charttime || null,
      note_is_discharge_summary: false,
      active_ingredient_ids: clinicalContext?.active_ingredient_ids ?? null,
      known_allergy_classes: clinicalContext?.known_allergy_classes ?? null,
      candidate_dose_mg: null,
      candidate_route: null,
    });

    setPatientContextMeta({
      dataAvailability: clinicalContext?.data_availability || null,
      missingFields: clinicalContext?.missing_fields || [],
      clinicalNoteAvailable: Boolean(clinicalContext?.clinical_note_available),
    });

    setCurrentAssessmentId(null);
    setLastPatientAssessment(null);
    setLastMedResult(null);
    setLastRiskResult(null);
    setLastXaiResult(null);
    setLastUnifiedResult(null);
    setLastClinicianReview(null);
    setValidationResult(null);
  }, []);

  const appendActivitySummary = useCallback((entry) => {
    setSessionAssessments((prev) => [
      {
        id: `${Date.now()}-${prev.length + 1}`,
        timestamp: new Date().toISOString(),
        ...entry,
      },
      ...prev.slice(0, 14),
    ]);
    setAssessmentVersion((v) => v + 1);
  }, []);

  const recordRiskResult = useCallback(
    (res) => {
      if (res?.assessment_id) {
        setCurrentAssessmentId(res.assessment_id);
      }
      setLastRiskResult((prev) => ({
        ...(res || {}),
        predictions: {
          ...(prev?.predictions || {}),
          ...(res?.predictions || {}),
        },
      }));
      const mortality = res?.predictions?.mortality?.calibrated_probability ?? null;
      const readmission = res?.predictions?.readmission_30d?.calibrated_probability ?? null;
      appendActivitySummary({
        type: 'Risk Prediction',
        mortalityProb: mortality,
        readmissionProb: readmission,
        eligibleCount: null,
        flaggedCount: null,
        unresolvedCount: null,
        isSynthetic: Boolean(res?.is_synthetic),
      });
    },
    [appendActivitySummary]
  );

  const recordMedResult = useCallback(
    (res) => {
      if (res?.assessment_id) {
        setCurrentAssessmentId(res.assessment_id);
      }
      setLastMedResult(res);
      appendActivitySummary({
        type: 'Medication Decision Support',
        mortalityProb: null,
        readmissionProb: null,
        eligibleCount: res?.eligible_candidates?.length ?? 0,
        flaggedCount: res?.flagged_candidates?.length ?? 0,
        unresolvedCount: res?.unresolved_candidates?.length ?? 0,
        isSynthetic: Boolean(res?.is_synthetic),
      });
    },
    [appendActivitySummary]
  );

  const recordUnifiedResult = useCallback(
    (res) => {
      const assessId = res?.assessment_id || `cdss-${Date.now()}`;
      setCurrentAssessmentId(assessId);
      setLastUnifiedResult({
        ...(res || {}),
        assessment_id: assessId,
      });
      setLastClinicianReview(null);

      // Keep dedicated pages synchronized with the active unified assessment context
      if (res?.risk_assessment && Object.keys(res.risk_assessment).length > 0) {
        setLastRiskResult({
          assessment_id: assessId,
          generated_at_utc: res.generated_at_utc,
          is_synthetic: Boolean(res.is_synthetic),
          clinical_notice: res.decision_support_disclaimer,
          predictions: res.risk_assessment,
        });
      }

      if (res?.medication_candidates) {
        setLastMedResult({
          assessment_id: assessId,
          generated_at_utc: res.generated_at_utc,
          is_synthetic: Boolean(res.is_synthetic),
          clinical_notice: res.decision_support_disclaimer,
          missing_information_warnings: res.missing_information_warnings || [],
          ...res.medication_candidates,
        });
      }

      const riskXai = res?.risk_prediction_explanations || {};
      const medXai = res?.medication_ranking_explanations || null;
      const shapByEndpoint = {};
      const igByEndpoint = {};
      for (const [ep, bundle] of Object.entries(riskXai)) {
        if (bundle?.structured_shap) shapByEndpoint[ep] = bundle.structured_shap;
        if (bundle?.clinical_note_integrated_gradients) {
          igByEndpoint[ep] = bundle.clinical_note_integrated_gradients;
        }
      }
      const firstEp = Object.keys(shapByEndpoint)[0] || Object.keys(igByEndpoint)[0] || 'mortality';
      const medIngId = medXai?.model_evidence?.target_ingredient_id;
      setLastXaiResult((prev) => ({
        ...(prev || {}),
        shapByEndpoint: { ...(prev?.shapByEndpoint || {}), ...shapByEndpoint },
        igByEndpoint: { ...(prev?.igByEndpoint || {}), ...igByEndpoint },
        gnnByIngredient:
          medXai?.model_evidence && medIngId
            ? { ...(prev?.gnnByIngredient || {}), [medIngId]: medXai }
            : prev?.gnnByIngredient || {},
        shap: shapByEndpoint[firstEp] || prev?.shap || null,
        ig: igByEndpoint[firstEp] || prev?.ig || null,
        gnn: medXai?.model_evidence ? medXai : prev?.gnn || null,
      }));

      const mortality = res?.risk_assessment?.mortality?.calibrated_probability ?? null;
      const readmission = res?.risk_assessment?.readmission_30d?.calibrated_probability ?? null;
      const meds = res?.medication_candidates || {};
      appendActivitySummary({
        type: 'Unified CDSS',
        mortalityProb: mortality,
        readmissionProb: readmission,
        eligibleCount: meds?.eligible_candidates?.length ?? 0,
        flaggedCount: meds?.flagged_candidates?.length ?? 0,
        unresolvedCount: meds?.unresolved_candidates?.length ?? 0,
        isSynthetic: Boolean(res?.is_synthetic),
      });
    },
    [appendActivitySummary]
  );

  const getSanitizedPayload = useCallback(
    () => sanitizePatientPayload(patientDraft),
    [patientDraft]
  );

  const clearClinicalSession = useCallback(() => {
    setActivePatientContext(DEFAULT_PATIENT_CONTEXT);
    setCurrentAssessmentId(null);
    setValidationResult(null);
    setLastRiskResult(null);
    setLastMedResult(null);
    setLastXaiResult(null);
    setLastUnifiedResult(null);
    setLastClinicianReview(null);
    setSessionAssessments([]);
  }, []);

  const value = useMemo(
    () => ({
      patientDraft,
      activePatientContext,
      currentAssessmentId,
      validationResult,
      lastRiskResult,
      lastMedResult,
      lastXaiResult,
      lastUnifiedResult,
      lastPatientAssessment,
      patientContextMeta,
      lastClinicianReview,
      sessionAssessments,
      assessmentVersion,
      updatePatientDraft,
      setActivePatientContext,
      setCurrentAssessmentId,
      selectPatientRecord,
      hydratePatientRecordContext,
      setLastPatientAssessment,
      applyPreset,
      setValidationResult,
      setLastXaiResult,
      setLastClinicianReview,
      recordRiskResult,
      recordMedResult,
      recordUnifiedResult,
      getSanitizedPayload,
      clearClinicalSession,
    }),
    [
      patientDraft,
      activePatientContext,
      currentAssessmentId,
      validationResult,
      lastRiskResult,
      lastMedResult,
      lastXaiResult,
      lastUnifiedResult,
      lastPatientAssessment,
      patientContextMeta,
      lastClinicianReview,
      sessionAssessments,
      assessmentVersion,
      updatePatientDraft,
      selectPatientRecord,
      hydratePatientRecordContext,
      applyPreset,
      recordRiskResult,
      recordMedResult,
      recordUnifiedResult,
      getSanitizedPayload,
      clearClinicalSession,
    ]
  );

  return (
    <ClinicalSessionContext.Provider value={value}>
      {children}
    </ClinicalSessionContext.Provider>
  );
}

export function useClinicalSession() {
  const ctx = useContext(ClinicalSessionContext);
  if (!ctx) {
    throw new Error('useClinicalSession must be used inside ClinicalSessionProvider');
  }
  return ctx;
}

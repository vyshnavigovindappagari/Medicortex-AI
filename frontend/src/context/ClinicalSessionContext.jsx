import { createContext, useCallback, useContext, useMemo, useState } from 'react';
import {
  createHighRiskSyntheticPreset,
  createInitialPatientInput,
  sanitizePatientPayload,
} from '../utils/clinicalDefaults';

const ClinicalSessionContext = createContext(null);

export function ClinicalSessionProvider({ children }) {
  // Clinical data remains strictly in memory for the active browser session;
  // raw clinical notes are never persisted to storage or URL parameters.
  const [patientDraft, setPatientDraft] = useState(() => createInitialPatientInput());
  const [validationResult, setValidationResult] = useState(null);
  const [lastRiskResult, setLastRiskResult] = useState(null);
  const [lastMedResult, setLastMedResult] = useState(null);
  const [lastXaiResult, setLastXaiResult] = useState(null);
  const [lastUnifiedResult, setLastUnifiedResult] = useState(null);
  const [sessionAssessments, setSessionAssessments] = useState([]);

  const updatePatientDraft = useCallback((updater) => {
    setPatientDraft((prev) => (typeof updater === 'function' ? updater(prev) : { ...prev, ...updater }));
    setValidationResult(null);
  }, []);

  const applyPreset = useCallback((presetKey) => {
    if (presetKey === 'high_risk') {
      setPatientDraft(createHighRiskSyntheticPreset());
    } else {
      setPatientDraft(createInitialPatientInput());
    }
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
  }, []);

  const recordRiskResult = useCallback(
    (res) => {
      setLastRiskResult(res);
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
      setLastMedResult(res);
      appendActivitySummary({
        type: 'Medication Screening',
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
      setLastUnifiedResult(res);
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
    setValidationResult(null);
    setLastRiskResult(null);
    setLastMedResult(null);
    setLastXaiResult(null);
    setLastUnifiedResult(null);
    setSessionAssessments([]);
  }, []);

  const value = useMemo(
    () => ({
      patientDraft,
      validationResult,
      lastRiskResult,
      lastMedResult,
      lastXaiResult,
      lastUnifiedResult,
      sessionAssessments,
      updatePatientDraft,
      applyPreset,
      setValidationResult,
      setLastXaiResult,
      recordRiskResult,
      recordMedResult,
      recordUnifiedResult,
      getSanitizedPayload,
      clearClinicalSession,
    }),
    [
      patientDraft,
      validationResult,
      lastRiskResult,
      lastMedResult,
      lastXaiResult,
      lastUnifiedResult,
      sessionAssessments,
      updatePatientDraft,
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

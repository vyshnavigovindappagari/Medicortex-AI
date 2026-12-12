export const MEDICATION_REVIEW_LABEL = 'Medication Candidates (For Clinician Review)';

export const CANONICAL_VITALS_LABS = [
  { key: 'heart_rate', label: 'Heart Rate', unit: 'bpm', step: '1', placeholder: '88' },
  { key: 'systolic_bp', label: 'Systolic BP', unit: 'mmHg', step: '1', placeholder: '124' },
  { key: 'respiratory_rate', label: 'Respiratory Rate', unit: 'breaths/min', step: '1', placeholder: '18' },
  { key: 'temperature', label: 'Temperature', unit: 'C', step: '0.1', placeholder: '37.1' },
  { key: 'spo2', label: 'SpO2', unit: '%', step: '0.5', placeholder: '97' },
  { key: 'creatinine', label: 'Serum Creatinine', unit: 'mg/dL', step: '0.1', placeholder: '1.1' },
  { key: 'glucose', label: 'Glucose', unit: 'mg/dL', step: '1', placeholder: '112' },
  { key: 'sodium', label: 'Sodium', unit: 'mEq/L', step: '1', placeholder: '139' },
  { key: 'hematocrit', label: 'Hematocrit', unit: '%', step: '0.5', placeholder: '38.5' },
  { key: 'wbc', label: 'WBC Count', unit: 'K/uL', step: '0.1', placeholder: '8.4' },
  { key: 'inr', label: 'INR', unit: 'ratio', step: '0.1', placeholder: '1.1' },
];

// Synthetic test fixture catalog from data/reference/drugbank_ddi_sample.csv
export const SYNTHETIC_INGREDIENT_OPTIONS = [
  { id: 1, name: 'synth_warfarin' },
  { id: 2, name: 'synth_aspirin' },
  { id: 3, name: 'synth_amiodarone' },
  { id: 4, name: 'synth_lisinopril' },
  { id: 5, name: 'synth_spironolactone' },
  { id: 6, name: 'synth_metformin' },
  { id: 7, name: 'synth_contrast_agent' },
  { id: 8, name: 'synth_ibuprofen' },
];

export function createInitialPatientInput() {
  return {
    age_at_admission: 64,
    gender: 'F',
    is_age_89_plus: false,
    has_icu_stay: true,
    icu_stay_count: 1,
    admission_time: '2026-01-10T08:00:00Z',
    prediction_index_time: '2026-01-11T08:00:00Z',
    vitals_and_labs: {
      heart_rate: 94,
      systolic_bp: 118,
      respiratory_rate: 20,
      temperature: 37.3,
      spo2: 96,
      creatinine: 1.2,
      glucose: 138,
      sodium: 138,
      hematocrit: 36.0,
      wbc: 10.2,
      inr: 1.1,
    },
    timestamped_measurements: [],
    pre_index_diagnoses: [
      { icd_code: '4019', recorded_time: '2026-01-10T10:00:00Z', is_billing_code: false },
      { icd_code: '42731', recorded_time: '2026-01-10T11:30:00Z', is_billing_code: false },
    ],
    historical_medications: [
      {
        ingredient_id: 1,
        drug_name: 'synth_warfarin',
        starttime: '2026-01-10T12:00:00Z',
        is_historical: true,
        dose_mg: 5,
        route: 'PO',
      },
    ],
    clinical_note_text:
      'Synthetic pre-index progress note: mild dyspnea on exertion, denies acute chest pain, stable hemodynamics.',
    note_charttime: '2026-01-10T20:00:00Z',
    note_is_discharge_summary: false,
    active_ingredient_ids: [1],
    known_allergy_classes: [],
    candidate_dose_mg: 500,
    candidate_route: 'PO',
  };
}

export function createHighRiskSyntheticPreset() {
  return {
    age_at_admission: 79,
    gender: 'M',
    is_age_89_plus: false,
    has_icu_stay: true,
    icu_stay_count: 2,
    admission_time: '2026-01-12T06:00:00Z',
    prediction_index_time: '2026-01-13T06:00:00Z',
    vitals_and_labs: {
      heart_rate: 122,
      systolic_bp: 92,
      respiratory_rate: 26,
      temperature: 38.6,
      spo2: 90,
      creatinine: 2.3,
      glucose: 215,
      sodium: 132,
      hematocrit: 31.0,
      wbc: 16.8,
      inr: 4.3,
    },
    timestamped_measurements: [],
    pre_index_diagnoses: [
      { icd_code: '4280', recorded_time: '2026-01-12T08:00:00Z', is_billing_code: false },
      { icd_code: '5859', recorded_time: '2026-01-12T09:00:00Z', is_billing_code: false },
    ],
    historical_medications: [
      {
        ingredient_id: 1,
        drug_name: 'synth_warfarin',
        starttime: '2026-01-12T10:00:00Z',
        is_historical: true,
        dose_mg: 5,
        route: 'PO',
      },
    ],
    clinical_note_text:
      'Synthetic pre-index ICU note: tachypnea and elevated lactate; monitoring renal function and anticoagulation closely.',
    note_charttime: '2026-01-12T22:00:00Z',
    note_is_discharge_summary: false,
    active_ingredient_ids: [1],
    known_allergy_classes: ['ace_inhibitor'],
    candidate_dose_mg: 500,
    candidate_route: 'PO',
  };
}

export function sanitizePatientPayload(raw) {
  const cleanedVitals = {};
  for (const [k, v] of Object.entries(raw.vitals_and_labs || {})) {
    if (v === '' || v === null || v === undefined || Number.isNaN(Number(v))) {
      cleanedVitals[k] = null;
    } else {
      cleanedVitals[k] = Number(v);
    }
  }

  const parsedAge =
    raw.age_at_admission === '' || raw.age_at_admission === null || raw.age_at_admission === undefined
      ? null
      : Number(raw.age_at_admission);

  const parsedDose =
    raw.candidate_dose_mg === '' || raw.candidate_dose_mg === null || raw.candidate_dose_mg === undefined
      ? null
      : Number(raw.candidate_dose_mg);

  return {
    age_at_admission: parsedAge,
    gender: raw.gender || null,
    is_age_89_plus: Boolean(raw.is_age_89_plus),
    has_icu_stay: Boolean(raw.has_icu_stay),
    icu_stay_count: Number(raw.icu_stay_count || 0),
    admission_time: raw.admission_time || null,
    prediction_index_time: raw.prediction_index_time || null,
    vitals_and_labs: cleanedVitals,
    timestamped_measurements: (raw.timestamped_measurements || []).map((m) => ({
      name: m.name,
      value: Number(m.value),
      charttime: m.charttime || null,
      unit: m.unit || null,
    })),
    pre_index_diagnoses: (raw.pre_index_diagnoses || [])
      .filter((d) => String(d.icd_code || '').trim().length > 0)
      .map((d) => ({
        icd_code: String(d.icd_code).trim(),
        recorded_time: d.recorded_time || null,
        is_billing_code: Boolean(d.is_billing_code),
      })),
    historical_medications: (raw.historical_medications || [])
      .filter((m) => m.ingredient_id || (m.drug_name && m.drug_name.trim()))
      .map((m) => ({
        ingredient_id: m.ingredient_id ? Number(m.ingredient_id) : null,
        drug_name: m.drug_name ? String(m.drug_name).trim() : null,
        starttime: m.starttime || null,
        is_historical: m.is_historical !== false,
        dose_mg: m.dose_mg ? Number(m.dose_mg) : null,
        route: m.route ? String(m.route).trim() : null,
      })),
    clinical_note_text: raw.clinical_note_text ? String(raw.clinical_note_text) : null,
    note_charttime: raw.clinical_note_text ? raw.note_charttime || null : null,
    note_is_discharge_summary: Boolean(raw.note_is_discharge_summary),
    active_ingredient_ids:
      Array.isArray(raw.active_ingredient_ids) && raw.active_ingredient_ids.length > 0
        ? raw.active_ingredient_ids.map((id) => Number(id))
        : null,
    known_allergy_classes:
      Array.isArray(raw.known_allergy_classes) && raw.known_allergy_classes.length > 0
        ? raw.known_allergy_classes.map((c) => String(c).trim()).filter(Boolean)
        : null,
    candidate_dose_mg: parsedDose,
    candidate_route: raw.candidate_route ? String(raw.candidate_route).trim() : null,
  };
}

export function formatPct(prob) {
  if (prob === null || prob === undefined || Number.isNaN(Number(prob))) {
    return 'N/A';
  }
  return `${(Number(prob) * 100).toFixed(1)}%`;
}

export function getRiskTier(prob) {
  if (prob === null || prob === undefined) {
    return { label: 'Unknown', badgeClass: 'bg-slate-100 text-slate-700 border-slate-200' };
  }
  const value = Number(prob);
  if (value >= 0.65) {
    return { label: 'Elevated Signal', badgeClass: 'bg-rose-50 text-rose-800 border-rose-200' };
  }
  if (value >= 0.35) {
    return { label: 'Moderate Signal', badgeClass: 'bg-amber-50 text-amber-800 border-amber-200' };
  }
  return { label: 'Lower Signal', badgeClass: 'bg-teal-50 text-teal-800 border-teal-200' };
}

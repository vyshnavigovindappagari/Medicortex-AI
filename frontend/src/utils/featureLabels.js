const CLINICAL_STEM_TERMINOLOGY = {
  heart_rate: ['Heart Rate Measurement', 'bpm', 'recorded heart rate prior to the landmark'],
  systolic_bp: ['Systolic Blood Pressure', 'mmHg', 'recorded systolic blood pressure'],
  respiratory_rate: ['Respiratory Rate', 'breaths/min', 'recorded respiratory rate'],
  temperature: ['Body Temperature', '°C', 'normalized body temperature measurement'],
  spo2: ['Oxygen Saturation', '%', 'peripheral pulse oximetry saturation'],
  creatinine: ['Creatinine Measurement', 'mg/dL', 'serum creatinine renal filtration marker'],
  glucose: ['Blood Glucose Measurement', 'mg/dL', 'serum blood glucose concentration'],
  sodium: ['Serum Sodium Measurement', 'mEq/L', 'serum sodium electrolyte concentration'],
  hematocrit: ['Hematocrit Level', '%', 'measured red blood cell volume fraction'],
  wbc: ['White Blood Cell Count', 'K/uL', 'circulating leukocyte count'],
  inr: ['INR Coagulation Ratio', 'ratio', 'prothrombin time international normalized ratio'],
};

const AGGREGATION_PREFIXES = {
  last: ['Latest', 'most recent pre-index measurement'],
  mean: ['Average', 'mean of pre-index measurements'],
  min: ['Minimum', 'lowest pre-index value'],
  max: ['Maximum', 'highest pre-index value'],
  count: ['Measurement Count for', 'number of pre-index observations'],
  missing: ['Missing Status for', 'indicator showing missing pre-index measurements'],
  out_of_range_count: ['Out-of-Range Count for', 'count of readings outside reference bounds'],
};

const STATIC_FEATURE_TERMINOLOGY = {
  age_at_admission: [
    'Age at Admission (years)',
    'Patient age at admission (18–89+ de-identified scale).',
  ],
  icu_stay_count: ['Prior ICU Stay Count', 'Count of pre-index intensive care unit stays.'],
  has_icu_stay: ['Prior ICU Stay Indicator', 'Indicates whether an ICU stay occurred pre-index.'],
  gender_is_female: ['Female Sex Indicator', 'Demographic sex flag from patient record.'],
  is_age_89_plus_flag: [
    'Age 89+ De-identification Flag',
    'Privacy-grouped indicator for patients aged 89 or older.',
  ],
  clinical_note_count: [
    'Eligible Clinical Note Count',
    'Count of eligible pre-index progress notes.',
  ],
  clinical_note_missing: [
    'Missing Clinical Note Indicator',
    'Indicates whether no eligible pre-index clinical note was available.',
  ],
  dx_count_pre_index: [
    'Pre-Index Diagnosis Count',
    'Count of non-billing diagnosis codes recorded before landmark.',
  ],
  rx_count_pre_index: ['Pre-Index Medication Orders', 'Total pre-index medication entries.'],
  rx_historical_count_pre_index: [
    'Historical Medication Exposure Count',
    'Count of prior historical medication exposures.',
  ],
  dx_has_chf: [
    'Heart Failure History Indicator',
    'Pre-index diagnosis matching heart failure ICD prefixes (428 / I50).',
  ],
  dx_has_afib: [
    'Atrial Fibrillation History Indicator',
    'Pre-index diagnosis matching atrial fibrillation (42731 / I48).',
  ],
  dx_has_diabetes: [
    'Diabetes History Indicator',
    'Pre-index diagnosis matching diabetes ICD prefixes (250 / E10 / E11).',
  ],
  dx_has_hypertension: [
    'Hypertension History Indicator',
    'Pre-index diagnosis matching hypertension (401 / I10).',
  ],
  dx_has_ckd: [
    'Chronic Kidney Disease Indicator',
    'Pre-index diagnosis matching chronic kidney disease (585 / N18).',
  ],
  dx_has_pneumonia: [
    'Pneumonia History Indicator',
    'Pre-index diagnosis matching pneumonia ICD prefixes (486 / J18).',
  ],
};

export function describeFeatureTerm(featureName) {
  const raw = String(featureName || '').trim();
  if (STATIC_FEATURE_TERMINOLOGY[raw]) {
    const [label, description] = STATIC_FEATURE_TERMINOLOGY[raw];
    return { label, description };
  }

  for (const [suffix, [prefixWord, aggDesc]] of Object.entries(AGGREGATION_PREFIXES)) {
    const token = `_${suffix}`;
    if (raw.endsWith(token)) {
      const stem = raw.slice(0, raw.length - token.length);
      if (CLINICAL_STEM_TERMINOLOGY[stem]) {
        const [stemLabel, unit, stemDesc] = CLINICAL_STEM_TERMINOLOGY[stem];
        const unitSuffix =
          suffix === 'count' || suffix === 'missing' || suffix === 'out_of_range_count'
            ? ''
            : ` (${unit})`;
        return {
          label: `${prefixWord} ${stemLabel}${unitSuffix}`,
          description: `Represents the ${aggDesc} of ${stemDesc}.`,
        };
      }
    }
  }

  const fallback = raw
    .replace(/-/g, '_')
    .split('_')
    .filter(Boolean)
    .map((p) => p.charAt(0).toUpperCase() + p.slice(1))
    .join(' ');
  return {
    label: fallback || raw,
    description: 'Preprocessed pre-index clinical feature evaluated by the risk model.',
  };
}

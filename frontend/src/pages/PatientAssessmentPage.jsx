import { useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  Plus,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import { formatApiError } from '../api/client';
import { clinicalInputService } from '../api/services';
import { ErrorAlert, MissingInfoAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { CANONICAL_VITALS_LABS, SYNTHETIC_INGREDIENT_OPTIONS } from '../utils/clinicalDefaults';

const VITAL_KEYS = new Set(['heart_rate', 'systolic_bp', 'respiratory_rate', 'temperature', 'spo2']);
const VITAL_FIELDS = CANONICAL_VITALS_LABS.filter((item) => VITAL_KEYS.has(item.key));
const LAB_FIELDS = CANONICAL_VITALS_LABS.filter((item) => !VITAL_KEYS.has(item.key));

export function PatientAssessmentPage() {
  const navigate = useNavigate();
  const {
    patientDraft,
    updatePatientDraft,
    applyPreset,
    validationResult,
    setValidationResult,
    getSanitizedPayload,
  } = useClinicalSession();

  const [validating, setValidating] = useState(false);
  const submitGuardRef = useRef(false);
  const [error, setError] = useState('');
  const [newIcd, setNewIcd] = useState('');
  const [newAllergy, setNewAllergy] = useState('');
  const [confirmProceed, setConfirmProceed] = useState(false);

  const missingVitalsLabs = CANONICAL_VITALS_LABS.filter(
    (m) =>
      patientDraft.vitals_and_labs?.[m.key] === null ||
      patientDraft.vitals_and_labs?.[m.key] === undefined ||
      patientDraft.vitals_and_labs?.[m.key] === ''
  );

  const ageInvalid =
    patientDraft.age_at_admission === '' ||
    patientDraft.age_at_admission === null ||
    patientDraft.age_at_admission === undefined ||
    Number(patientDraft.age_at_admission) < 18 ||
    Number(patientDraft.age_at_admission) > 120;

  const indexMs = Date.parse(patientDraft.prediction_index_time || '');
  const admitMs = Date.parse(patientDraft.admission_time || '');
  const timeOrderInvalid =
    !Number.isNaN(indexMs) && !Number.isNaN(admitMs) && indexMs <= admitMs;

  const handleVitalChange = (key, rawVal) => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      vitals_and_labs: {
        ...prev.vitals_and_labs,
        [key]: rawVal === '' ? null : rawVal,
      },
    }));
  };

  const handleToggleActiveIngredient = (id) => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => {
      const current = prev.active_ingredient_ids || [];
      const next = current.includes(id)
        ? current.filter((item) => item !== id)
        : [...current, id].sort((a, b) => a - b);
      return {
        ...prev,
        active_ingredient_ids: next,
      };
    });
  };

  const handleAddDiagnosis = () => {
    const code = newIcd.trim();
    if (!code) return;
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      pre_index_diagnoses: [
        ...prev.pre_index_diagnoses,
        {
          icd_code: code,
          recorded_time: prev.admission_time || '2026-01-10T10:00:00Z',
          is_billing_code: false,
        },
      ],
    }));
    setNewIcd('');
  };

  const handleDiagnosisUpdate = (idx, patch) => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      pre_index_diagnoses: prev.pre_index_diagnoses.map((d, i) =>
        i === idx ? { ...d, ...patch } : d
      ),
    }));
  };

  const handleRemoveDiagnosis = (idx) => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      pre_index_diagnoses: prev.pre_index_diagnoses.filter((_, i) => i !== idx),
    }));
  };

  const handleAddHistoricalMed = () => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      historical_medications: [
        ...prev.historical_medications,
        {
          ingredient_id: 2,
          drug_name: 'synth_aspirin',
          starttime: prev.admission_time || '2026-01-10T11:00:00Z',
          is_historical: true,
          dose_mg: 81,
          route: 'PO',
        },
      ],
    }));
  };

  const handleHistoricalMedUpdate = (idx, patch) => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      historical_medications: prev.historical_medications.map((m, i) =>
        i === idx ? { ...m, ...patch } : m
      ),
    }));
  };

  const handleRemoveHistoricalMed = (idx) => {
    setConfirmProceed(false);
    updatePatientDraft((prev) => ({
      ...prev,
      historical_medications: prev.historical_medications.filter((_, i) => i !== idx),
    }));
  };

  const handleAddAllergy = () => {
    const cleaned = newAllergy.trim().toLowerCase();
    if (!cleaned) return;
    setConfirmProceed(false);
    updatePatientDraft((prev) => {
      const existing = prev.known_allergy_classes || [];
      if (existing.includes(cleaned)) return prev;
      return { ...prev, known_allergy_classes: [...existing, cleaned] };
    });
    setNewAllergy('');
  };

  const handleValidate = async (event) => {
    event.preventDefault();
    if (submitGuardRef.current || validating) return;
    submitGuardRef.current = true;
    setError('');
    setValidating(true);
    try {
      const payload = getSanitizedPayload();
      const res = await clinicalInputService.validate(payload);
      setValidationResult(res);
      setConfirmProceed(false);
    } catch (err) {
      setValidationResult(null);
      setError(
        formatApiError(err, 'Clinical input failed backend temporal or schema validation.')
      );
    } finally {
      setValidating(false);
      submitGuardRef.current = false;
    }
  };

  const loadSyntheticPreset = (key) => {
    setError('');
    setConfirmProceed(false);
    applyPreset(key);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Patient Clinical Assessment
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Enter pre-index patient data across structured clinical sections. All inputs stay in
            memory and remain strictly separated from real clinical EHR tables.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500">Synthetic Demo Fixtures:</span>
          <button
            type="button"
            onClick={() => loadSyntheticPreset('standard')}
            className="rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            Load Standard Case
          </button>
          <button
            type="button"
            onClick={() => loadSyntheticPreset('high_risk')}
            className="rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-900 transition hover:bg-amber-100"
          >
            Load High-Risk Case
          </button>
        </div>
      </div>

      <form onSubmit={handleValidate} className="space-y-5">
        <ErrorAlert message={error} />

        {/* 1. Patient Demographics */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">1. Patient Demographics</h3>
              <p className="text-xs text-slate-500">
                Required age (18–120 years) and assessment reference window for temporal leakage
                gating.
              </p>
            </div>
            {ageInvalid && <StatusBadge status="flagged">Age Check Required</StatusBadge>}
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label htmlFor="age-input" className="block text-xs font-medium text-slate-700">
                Age at Admission (years) <span className="text-rose-600">*</span>
              </label>
              <input
                id="age-input"
                type="number"
                min={18}
                max={120}
                value={patientDraft.age_at_admission ?? ''}
                onChange={(e) => {
                  setConfirmProceed(false);
                  updatePatientDraft({
                    age_at_admission: e.target.value === '' ? '' : Number(e.target.value),
                  });
                }}
                className={`mt-1 w-full rounded-lg border px-3 py-1.5 text-sm ${
                  ageInvalid ? 'border-rose-400 bg-rose-50/40' : 'border-slate-300'
                }`}
              />
              {ageInvalid && (
                <p className="mt-1 text-[11px] text-rose-700">Enter an adult age between 18 and 120.</p>
              )}
            </div>

            <div>
              <label htmlFor="gender-select" className="block text-xs font-medium text-slate-700">
                Gender
              </label>
              <select
                id="gender-select"
                value={patientDraft.gender || ''}
                onChange={(e) => {
                  setConfirmProceed(false);
                  updatePatientDraft({ gender: e.target.value || null });
                }}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              >
                <option value="">Unspecified</option>
                <option value="F">Female (F)</option>
                <option value="M">Male (M)</option>
                <option value="OTHER">Other</option>
              </select>
            </div>

            <div>
              <label htmlFor="admission-time" className="block text-xs font-medium text-slate-700">
                Admission Time (ISO UTC)
              </label>
              <input
                id="admission-time"
                type="text"
                value={patientDraft.admission_time || ''}
                onChange={(e) => {
                  setConfirmProceed(false);
                  updatePatientDraft({ admission_time: e.target.value });
                }}
                placeholder="2026-01-10T08:00:00Z"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs"
              />
            </div>

            <div>
              <label htmlFor="index-time" className="block text-xs font-medium text-slate-700">
                Assessment Reference Time (UTC)
              </label>
              <input
                id="index-time"
                type="text"
                value={patientDraft.prediction_index_time || ''}
                onChange={(e) => {
                  setConfirmProceed(false);
                  updatePatientDraft({ prediction_index_time: e.target.value });
                }}
                placeholder="2026-01-11T08:00:00Z"
                className={`mt-1 w-full rounded-lg border px-3 py-1.5 font-mono text-xs ${
                  timeOrderInvalid ? 'border-rose-400 bg-rose-50/40' : 'border-slate-300'
                }`}
              />
              {timeOrderInvalid && (
                <p className="mt-1 text-[11px] text-rose-700">
                  Reference time must be after admission time.
                </p>
              )}
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-6 text-xs">
            <label className="inline-flex items-center gap-2 text-slate-700">
              <input
                type="checkbox"
                checked={Boolean(patientDraft.has_icu_stay)}
                onChange={(e) => updatePatientDraft({ has_icu_stay: e.target.checked })}
                className="rounded border-slate-300"
              />
              Prior ICU Stay Documented
            </label>

            <label className="inline-flex items-center gap-2 text-slate-700">
              <input
                type="checkbox"
                checked={Boolean(patientDraft.is_age_89_plus)}
                onChange={(e) => updatePatientDraft({ is_age_89_plus: e.target.checked })}
                className="rounded border-slate-300"
              />
              Patient Aged 89+ (De-identified Shift Convention)
            </label>

            <div className="flex items-center gap-2">
              <label htmlFor="icu-count" className="font-medium text-slate-700">
                ICU Stay Count:
              </label>
              <input
                id="icu-count"
                type="number"
                min={0}
                max={20}
                value={patientDraft.icu_stay_count ?? 0}
                onChange={(e) =>
                  updatePatientDraft({ icu_stay_count: Number(e.target.value || 0) })
                }
                className="w-20 rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
              />
            </div>
          </div>
        </section>

        {/* 2. Vital Signs & 3. Laboratory Results */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">2. Vital Signs</h3>
              <p className="text-xs text-slate-500">
                Pre-index bedside observations with explicit measurement units. Blank values trigger
                median imputation warnings during inference.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setConfirmProceed(false);
                updatePatientDraft({
                  vitals_and_labs: Object.fromEntries(
                    CANONICAL_VITALS_LABS.map((item) => [item.key, null])
                  ),
                });
              }}
              className="rounded-md border border-slate-200 px-2.5 py-1 text-xs text-slate-600 hover:bg-slate-50"
            >
              Clear All Labs/Vitals
            </button>
          </div>

          <div className="mt-3 grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5">
            {VITAL_FIELDS.map((metric) => {
              const isEmpty =
                patientDraft.vitals_and_labs?.[metric.key] === null ||
                patientDraft.vitals_and_labs?.[metric.key] === undefined ||
                patientDraft.vitals_and_labs?.[metric.key] === '';
              return (
                <div key={metric.key}>
                  <label
                    htmlFor={`vital-${metric.key}`}
                    className="block text-xs font-medium text-slate-700"
                  >
                    {metric.label} <span className="text-slate-400">({metric.unit})</span>
                  </label>
                  <input
                    id={`vital-${metric.key}`}
                    type="number"
                    step={metric.step}
                    value={patientDraft.vitals_and_labs?.[metric.key] ?? ''}
                    onChange={(e) => handleVitalChange(metric.key, e.target.value)}
                    placeholder={metric.placeholder}
                    className={`mt-1 w-full rounded-lg border px-3 py-1.5 text-sm ${
                      isEmpty ? 'border-amber-300 bg-amber-50/30' : 'border-slate-300'
                    }`}
                  />
                </div>
              );
            })}
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <h3 className="text-base font-semibold text-slate-900">3. Laboratory Results</h3>
          <p className="text-xs text-slate-500">
            Serum chemistry, hematology, and coagulation measurements (e.g., Serum Creatinine and
            INR are also checked by deterministic contraindication rules).
          </p>

          <div className="mt-3 grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-6">
            {LAB_FIELDS.map((metric) => {
              const isEmpty =
                patientDraft.vitals_and_labs?.[metric.key] === null ||
                patientDraft.vitals_and_labs?.[metric.key] === undefined ||
                patientDraft.vitals_and_labs?.[metric.key] === '';
              return (
                <div key={metric.key}>
                  <label
                    htmlFor={`vital-${metric.key}`}
                    className="block text-xs font-medium text-slate-700"
                  >
                    {metric.label} <span className="text-slate-400">({metric.unit})</span>
                  </label>
                  <input
                    id={`vital-${metric.key}`}
                    type="number"
                    step={metric.step}
                    value={patientDraft.vitals_and_labs?.[metric.key] ?? ''}
                    onChange={(e) => handleVitalChange(metric.key, e.target.value)}
                    placeholder={metric.placeholder}
                    className={`mt-1 w-full rounded-lg border px-3 py-1.5 text-sm ${
                      isEmpty ? 'border-amber-300 bg-amber-50/30' : 'border-slate-300'
                    }`}
                  />
                </div>
              );
            })}
          </div>
        </section>

        {/* 4. Diagnosis Information */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <h3 className="text-base font-semibold text-slate-900">4. Diagnosis Information</h3>
          <p className="text-xs text-slate-500">
            Pre-index ICD diagnosis codes recorded strictly before the assessment reference time.
            Billing-only codes are rejected to prevent post-discharge data leakage.
          </p>

          <div className="mt-3 space-y-3">
            <div className="flex max-w-md gap-2">
              <input
                type="text"
                value={newIcd}
                onChange={(e) => setNewIcd(e.target.value)}
                placeholder="Add ICD code (e.g. 5859)"
                aria-label="New ICD diagnosis code"
                className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              />
              <button
                type="button"
                onClick={handleAddDiagnosis}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-900"
              >
                <Plus className="h-3.5 w-3.5" /> Add
              </button>
            </div>

            <div className="space-y-2">
              {patientDraft.pre_index_diagnoses.map((diag, idx) => (
                <div
                  key={`${diag.icd_code}-${idx}`}
                  className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs"
                >
                  <span className="font-mono font-semibold text-slate-900">{diag.icd_code}</span>
                  <input
                    type="text"
                    value={diag.recorded_time || ''}
                    onChange={(e) =>
                      handleDiagnosisUpdate(idx, { recorded_time: e.target.value })
                    }
                    aria-label={`Diagnosis ${diag.icd_code} recorded time`}
                    className="min-w-44 flex-1 rounded border border-slate-300 bg-white px-2 py-1 font-mono text-[11px]"
                  />
                  <label className="inline-flex items-center gap-1 text-slate-700">
                    <input
                      type="checkbox"
                      checked={Boolean(diag.is_billing_code)}
                      onChange={(e) =>
                        handleDiagnosisUpdate(idx, { is_billing_code: e.target.checked })
                      }
                    />
                    Billing Code
                  </label>
                  <button
                    type="button"
                    onClick={() => handleRemoveDiagnosis(idx)}
                    aria-label={`Remove diagnosis ${diag.icd_code}`}
                    className="rounded p-1 text-rose-700 hover:bg-rose-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* 5. Current Medications */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <h3 className="text-base font-semibold text-slate-900">
            5. Current Medications &amp; Safety Context
          </h3>
          <p className="text-xs text-slate-500">
            Active concurrent agents, candidate dosing parameters, and allergies screened against
            deterministic interaction and contraindication rules.
          </p>

          <div className="mt-3 space-y-4">
            <div>
              <p className="text-xs font-medium text-slate-700">Active Concurrent Ingredients</p>
              <div className="mt-1.5 flex flex-wrap gap-2">
                {SYNTHETIC_INGREDIENT_OPTIONS.map((opt) => {
                  const checked = (patientDraft.active_ingredient_ids || []).includes(opt.id);
                  return (
                    <label
                      key={opt.id}
                      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs ${
                        checked
                          ? 'border-blue-600 bg-blue-50 font-semibold text-blue-900'
                          : 'border-slate-200 bg-white text-slate-700'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => handleToggleActiveIngredient(opt.id)}
                        className="sr-only"
                      />
                      <span>
                        #{opt.id} {opt.name}
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="grid max-w-xl grid-cols-2 gap-3">
              <div>
                <label htmlFor="dose-mg" className="block text-xs font-medium text-slate-700">
                  Candidate Dose (mg)
                </label>
                <input
                  id="dose-mg"
                  type="number"
                  min={1}
                  value={patientDraft.candidate_dose_mg ?? ''}
                  onChange={(e) =>
                    updatePatientDraft({
                      candidate_dose_mg: e.target.value === '' ? '' : Number(e.target.value),
                    })
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                />
              </div>
              <div>
                <label htmlFor="route-select" className="block text-xs font-medium text-slate-700">
                  Candidate Route
                </label>
                <select
                  id="route-select"
                  value={patientDraft.candidate_route || ''}
                  onChange={(e) =>
                    updatePatientDraft({ candidate_route: e.target.value || null })
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                >
                  <option value="">Unspecified (Triggers Unresolved Check)</option>
                  <option value="PO">PO (Oral)</option>
                  <option value="IV">IV (Intravenous)</option>
                  <option value="SUBCUT">SUBCUT</option>
                  <option value="IM">IM</option>
                </select>
              </div>
            </div>

            <div className="max-w-xl">
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newAllergy}
                  onChange={(e) => setNewAllergy(e.target.value)}
                  placeholder="Add allergy class (e.g. ace_inhibitor)"
                  aria-label="New allergy class"
                  className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                />
                <button
                  type="button"
                  onClick={handleAddAllergy}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Add Allergy
                </button>
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {(patientDraft.known_allergy_classes || []).map((cls) => (
                  <span
                    key={cls}
                    className="inline-flex items-center gap-1 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 text-xs text-rose-800"
                  >
                    {cls}
                    <button
                      type="button"
                      onClick={() =>
                        updatePatientDraft({
                          known_allergy_classes: patientDraft.known_allergy_classes.filter(
                            (c) => c !== cls
                          ),
                        })
                      }
                      aria-label={`Remove allergy ${cls}`}
                      className="font-bold hover:text-rose-950"
                    >
                      &times;
                    </button>
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* 6. Medication History */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-900">6. Medication History</h3>
              <p className="text-xs text-slate-500">
                Historical medication exposures encoded in the inductive GraphSAGE patient
                neighborhood.
              </p>
            </div>
            <button
              type="button"
              onClick={handleAddHistoricalMed}
              className="inline-flex items-center gap-1 rounded-md border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Plus className="h-3.5 w-3.5" /> Add Historical Med
            </button>
          </div>

          <div className="mt-3 space-y-2">
            {patientDraft.historical_medications.map((med, idx) => (
              <div
                key={idx}
                className="grid gap-2 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs sm:grid-cols-4"
              >
                <select
                  value={med.ingredient_id || ''}
                  onChange={(e) => {
                    const id = Number(e.target.value);
                    const found = SYNTHETIC_INGREDIENT_OPTIONS.find((o) => o.id === id);
                    handleHistoricalMedUpdate(idx, {
                      ingredient_id: id,
                      drug_name: found?.name || med.drug_name,
                    });
                  }}
                  aria-label={`Historical medication ${idx + 1} ingredient`}
                  className="rounded border border-slate-300 bg-white px-2 py-1"
                >
                  {SYNTHETIC_INGREDIENT_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      #{opt.id} {opt.name}
                    </option>
                  ))}
                </select>

                <input
                  type="text"
                  value={med.starttime || ''}
                  onChange={(e) => handleHistoricalMedUpdate(idx, { starttime: e.target.value })}
                  aria-label={`Historical medication ${idx + 1} starttime`}
                  className="rounded border border-slate-300 bg-white px-2 py-1 font-mono text-[11px]"
                />

                <input
                  type="text"
                  value={med.route || 'PO'}
                  onChange={(e) => handleHistoricalMedUpdate(idx, { route: e.target.value })}
                  aria-label={`Historical medication ${idx + 1} route`}
                  className="rounded border border-slate-300 bg-white px-2 py-1"
                />

                <div className="flex items-center justify-end">
                  <button
                    type="button"
                    onClick={() => handleRemoveHistoricalMed(idx)}
                    className="inline-flex items-center gap-1 rounded px-2 py-1 text-rose-700 hover:bg-rose-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> Remove
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* 7. Clinical Notes */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <h3 className="text-base font-semibold text-slate-900">7. Clinical Notes</h3>
          <p className="text-xs text-slate-500">
            Optional pre-assessment progress note kept strictly in memory for Bio_ClinicalBERT
            evaluation and never stored in logs or history.
          </p>

          <div className="mt-3 space-y-3">
            <textarea
              rows={3}
              value={patientDraft.clinical_note_text || ''}
              onChange={(e) => updatePatientDraft({ clinical_note_text: e.target.value })}
              placeholder="Enter synthetic pre-index clinical text (optional)..."
              aria-label="Pre-index clinical note text"
              className="w-full rounded-lg border border-slate-300 p-3 text-sm"
            />

            <div className="flex flex-wrap items-center gap-4 text-xs">
              <div>
                <label htmlFor="note-charttime" className="mr-2 font-medium text-slate-700">
                  Note Charttime (UTC):
                </label>
                <input
                  id="note-charttime"
                  type="text"
                  value={patientDraft.note_charttime || ''}
                  onChange={(e) => updatePatientDraft({ note_charttime: e.target.value })}
                  className="rounded border border-slate-300 px-2.5 py-1 font-mono"
                />
              </div>

              <label className="inline-flex items-center gap-2 font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={Boolean(patientDraft.note_is_discharge_summary)}
                  onChange={(e) =>
                    updatePatientDraft({ note_is_discharge_summary: e.target.checked })
                  }
                />
                Mark as Discharge Summary (Rejected for 24h Mortality Landmark)
              </label>
            </div>
          </div>
        </section>

        {/* 8. Assessment Review */}
        <section className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-base font-semibold text-slate-900">8. Assessment Review</h3>
              <p className="text-xs text-slate-500">
                Verify missing measurements, temporal checks, and medications before launching
                Unified Decision Support.
              </p>
            </div>
            <StatusBadge
              status={
                validationResult?.valid && validationResult?.leakage_checks_passed
                  ? 'eligible'
                  : 'neutral'
              }
            >
              {validationResult?.valid
                ? 'Backend Validation Complete'
                : `${missingVitalsLabs.length} Blank Field(s)`}
            </StatusBadge>
          </div>

          <div className="grid gap-3 rounded-xl bg-[#f6f8fc] p-3.5 text-xs text-slate-700 sm:grid-cols-3">
            <p>
              <strong>Age / Diagnoses:</strong> {patientDraft.age_at_admission || 'Missing'} yrs &bull;{' '}
              {patientDraft.pre_index_diagnoses.length} code(s)
            </p>
            <p>
              <strong>Missing Vitals/Labs:</strong>{' '}
              {missingVitalsLabs.length === 0
                ? 'None'
                : missingVitalsLabs.map((m) => m.label).join(', ')}
            </p>
            <p>
              <strong>Active Meds / Note:</strong>{' '}
              {(patientDraft.active_ingredient_ids || []).length} ingredient(s) &bull;{' '}
              {patientDraft.clinical_note_text?.trim() ? 'Note supplied' : 'No note'}
            </p>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <button
              type="submit"
              disabled={validating}
              className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-5 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
            >
              <ClipboardCheck className="h-4 w-4" aria-hidden="true" />
              {validating ? 'Validating Clinical Inputs...' : 'Validate Clinical Inputs'}
            </button>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => navigate('/risk')}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
              >
                Proceed to Risk Prediction <ArrowRight className="h-3.5 w-3.5" />
              </button>

              {!confirmProceed ? (
                <button
                  type="button"
                  onClick={() => setConfirmProceed(true)}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-teal-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-teal-700"
                >
                  Review &amp; Run Unified CDSS <ArrowRight className="h-3.5 w-3.5" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => navigate('/decision-support')}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-teal-800"
                >
                  Confirm &amp; Open Unified CDSS <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>

          {confirmProceed && (
            <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-3 text-xs text-teal-950">
              <strong>Ready for Unified Decision Support:</strong> Review the summary above and
              click <em>Confirm &amp; Open Unified CDSS</em> to proceed. Synthetic inputs are used for
              research demonstration only.
            </div>
          )}
        </section>
      </form>

      {validationResult && (
        <section
          className="space-y-4 rounded-2xl border border-teal-200 bg-white p-6 shadow-sm"
          aria-label="Validation result"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {validationResult.valid && validationResult.leakage_checks_passed ? (
                <CheckCircle2 className="h-5 w-5 text-teal-700" />
              ) : (
                <ShieldAlert className="h-5 w-5 text-rose-700" />
              )}
              <h3 className="text-base font-semibold text-slate-900">
                Clinical Input Validation Summary
              </h3>
            </div>
            <div className="flex gap-2">
              <StatusBadge status={validationResult.valid ? 'eligible' : 'flagged'}>
                {validationResult.valid ? 'Inputs Valid' : 'Invalid Inputs'}
              </StatusBadge>
              <StatusBadge
                status={validationResult.leakage_checks_passed ? 'eligible' : 'flagged'}
              >
                {validationResult.leakage_checks_passed
                  ? 'Time-Window Checks Passed'
                  : 'Time-Window Violation'}
              </StatusBadge>
            </div>
          </div>

          <MissingInfoAlert warnings={validationResult.missing_clinical_fields || []} />

          <details className="rounded-xl border border-slate-200 bg-[#f6f8fc] p-3 text-xs text-slate-700">
            <summary className="cursor-pointer font-semibold text-slate-900">
              View Normalized Input Details
            </summary>
            <pre className="mt-2 overflow-x-auto font-mono text-[11px]">
              {JSON.stringify(validationResult.normalized_feature_summary, null, 2)}
            </pre>
          </details>
        </section>
      )}
    </div>
  );
}

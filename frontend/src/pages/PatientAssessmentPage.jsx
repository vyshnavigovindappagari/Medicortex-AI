import { useState } from 'react';
import { Link } from 'react-router-dom';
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

export function PatientAssessmentPage() {
  const {
    patientDraft,
    updatePatientDraft,
    applyPreset,
    validationResult,
    setValidationResult,
    getSanitizedPayload,
  } = useClinicalSession();

  const [validating, setValidating] = useState(false);
  const [error, setError] = useState('');
  const [newIcd, setNewIcd] = useState('');
  const [newAllergy, setNewAllergy] = useState('');

  const handleVitalChange = (key, rawVal) => {
    updatePatientDraft((prev) => ({
      ...prev,
      vitals_and_labs: {
        ...prev.vitals_and_labs,
        [key]: rawVal === '' ? null : rawVal,
      },
    }));
  };

  const handleToggleActiveIngredient = (id) => {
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
    updatePatientDraft((prev) => ({
      ...prev,
      pre_index_diagnoses: prev.pre_index_diagnoses.map((d, i) =>
        i === idx ? { ...d, ...patch } : d
      ),
    }));
  };

  const handleRemoveDiagnosis = (idx) => {
    updatePatientDraft((prev) => ({
      ...prev,
      pre_index_diagnoses: prev.pre_index_diagnoses.filter((_, i) => i !== idx),
    }));
  };

  const handleAddHistoricalMed = () => {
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
    updatePatientDraft((prev) => ({
      ...prev,
      historical_medications: prev.historical_medications.map((m, i) =>
        i === idx ? { ...m, ...patch } : m
      ),
    }));
  };

  const handleRemoveHistoricalMed = (idx) => {
    updatePatientDraft((prev) => ({
      ...prev,
      historical_medications: prev.historical_medications.filter((_, i) => i !== idx),
    }));
  };

  const handleAddAllergy = () => {
    const cleaned = newAllergy.trim().toLowerCase();
    if (!cleaned) return;
    updatePatientDraft((prev) => {
      const existing = prev.known_allergy_classes || [];
      if (existing.includes(cleaned)) return prev;
      return { ...prev, known_allergy_classes: [...existing, cleaned] };
    });
    setNewAllergy('');
  };

  const handleValidate = async (event) => {
    event.preventDefault();
    setError('');
    setValidating(true);
    try {
      const payload = getSanitizedPayload();
      const res = await clinicalInputService.validate(payload);
      setValidationResult(res);
    } catch (err) {
      setValidationResult(null);
      setError(
        formatApiError(err, 'Clinical input failed backend temporal or schema validation.')
      );
    } finally {
      setValidating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Patient Clinical Assessment
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Configure pre-index measurements, diagnoses, medications, and optional clinical notes
            under backend temporal leakage controls.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => applyPreset('standard')}
            className="rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            Load Standard Synthetic Case
          </button>
          <button
            type="button"
            onClick={() => applyPreset('high_risk')}
            className="rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-900 transition hover:bg-amber-100"
          >
            Load High-Risk Synthetic Case
          </button>
        </div>
      </div>

      <form onSubmit={handleValidate} className="space-y-6">
        <ErrorAlert message={error} />

        {/* Demographics & Temporal Landmark */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900">
            1. Demographics &amp; Prediction Index Window
          </h3>
          <p className="text-xs text-slate-500">
            All clinical measurements, diagnoses, medications, and notes must precede{' '}
            <code className="font-mono">prediction_index_time</code>.
          </p>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label htmlFor="age-input" className="block text-xs font-medium text-slate-700">
                Age at Admission (18-120)
              </label>
              <input
                id="age-input"
                type="number"
                min={18}
                max={120}
                value={patientDraft.age_at_admission ?? ''}
                onChange={(e) =>
                  updatePatientDraft({
                    age_at_admission: e.target.value === '' ? '' : Number(e.target.value),
                  })
                }
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>

            <div>
              <label htmlFor="gender-select" className="block text-xs font-medium text-slate-700">
                Gender
              </label>
              <select
                id="gender-select"
                value={patientDraft.gender || ''}
                onChange={(e) => updatePatientDraft({ gender: e.target.value || null })}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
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
                onChange={(e) => updatePatientDraft({ admission_time: e.target.value })}
                placeholder="2026-01-10T08:00:00Z"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs"
              />
            </div>

            <div>
              <label htmlFor="index-time" className="block text-xs font-medium text-slate-700">
                Prediction Index Time (ISO UTC)
              </label>
              <input
                id="index-time"
                type="text"
                value={patientDraft.prediction_index_time || ''}
                onChange={(e) => updatePatientDraft({ prediction_index_time: e.target.value })}
                placeholder="2026-01-11T08:00:00Z"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs"
              />
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-6 text-sm">
            <label className="inline-flex items-center gap-2 text-slate-700">
              <input
                type="checkbox"
                checked={Boolean(patientDraft.has_icu_stay)}
                onChange={(e) => updatePatientDraft({ has_icu_stay: e.target.checked })}
                className="rounded border-slate-300"
              />
              ICU Stay Observed Pre-Index
            </label>

            <label className="inline-flex items-center gap-2 text-slate-700">
              <input
                type="checkbox"
                checked={Boolean(patientDraft.is_age_89_plus)}
                onChange={(e) => updatePatientDraft({ is_age_89_plus: e.target.checked })}
                className="rounded border-slate-300"
              />
              MIMIC-IV Age 89+ De-identified Flag
            </label>

            <div className="flex items-center gap-2">
              <label htmlFor="icu-count" className="text-xs font-medium text-slate-700">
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
                className="w-20 rounded-lg border border-slate-300 px-2.5 py-1 text-sm"
              />
            </div>
          </div>
        </section>

        {/* Vitals & Labs */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                2. Pre-Index Vital Signs &amp; Laboratory Measurements
              </h3>
              <p className="text-xs text-slate-500">
                Leave fields blank to test explicit missing-value handling and safety screening
                unresolved warnings.
              </p>
            </div>
            <button
              type="button"
              onClick={() =>
                updatePatientDraft({
                  vitals_and_labs: Object.fromEntries(
                    CANONICAL_VITALS_LABS.map((item) => [item.key, null])
                  ),
                })
              }
              className="rounded-md border border-slate-200 px-2.5 py-1 text-xs text-slate-600 hover:bg-slate-50"
            >
              Clear All Labs/Vitals
            </button>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
            {CANONICAL_VITALS_LABS.map((metric) => (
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
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                />
              </div>
            ))}
          </div>
        </section>

        {/* Pre-index Diagnoses */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900">
            3. Pre-Index Diagnoses &amp; Active Safety Context
          </h3>
          <p className="text-xs text-slate-500">
            Billing codes are flagged as leakage risks; active ingredients and allergies drive
            deterministic DDI &amp; contraindication screening.
          </p>

          <div className="mt-4 grid gap-6 lg:grid-cols-2">
            {/* Diagnoses */}
            <div className="space-y-3">
              <div className="flex gap-2">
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

            {/* Active Ingredients, Dose, Route, Allergies */}
            <div className="space-y-3">
              <div>
                <p className="text-xs font-medium text-slate-700">
                  Active Concurrent Ingredients (Checked Against DDI Rules)
                </p>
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

              <div className="grid grid-cols-2 gap-3">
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

              <div>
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
          </div>

          {/* Historical Medications */}
          <div className="mt-5 border-t border-slate-100 pt-4">
            <div className="flex items-center justify-between">
              <p className="text-xs font-semibold text-slate-700">
                Historical Medication Exposure (Graph Context)
              </p>
              <button
                type="button"
                onClick={handleAddHistoricalMed}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Plus className="h-3.5 w-3.5" /> Add Historical Med
              </button>
            </div>

            <div className="mt-2 space-y-2">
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
                    onChange={(e) =>
                      handleHistoricalMedUpdate(idx, { starttime: e.target.value })
                    }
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
          </div>
        </section>

        {/* Clinical Notes */}
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900">
            4. Pre-Index Clinical Note (Bio_ClinicalBERT Input)
          </h3>
          <p className="text-xs text-slate-500">
            Notes are held strictly in memory for inference only and are never echoed back in API
            responses or saved in browser storage.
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

        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm">
          <button
            type="submit"
            disabled={validating}
            className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-5 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
          >
            <ClipboardCheck className="h-4 w-4" aria-hidden="true" />
            {validating ? 'Validating Clinical Inputs...' : 'Validate Clinical Inputs'}
          </button>

          <div className="flex flex-wrap gap-2">
            <Link
              to="/risk"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            >
              Proceed to Risk Prediction <ArrowRight className="h-3.5 w-3.5" />
            </Link>
            <Link
              to="/decision-support"
              className="inline-flex items-center gap-1.5 rounded-xl bg-teal-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-teal-700"
            >
              Run Unified CDSS <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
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
                Backend Clinical Validation Summary
              </h3>
            </div>
            <div className="flex gap-2">
              <StatusBadge status={validationResult.valid ? 'eligible' : 'flagged'}>
                {validationResult.valid ? 'Schema Valid' : 'Invalid'}
              </StatusBadge>
              <StatusBadge
                status={validationResult.leakage_checks_passed ? 'eligible' : 'flagged'}
              >
                {validationResult.leakage_checks_passed
                  ? 'Temporal Leakage Checks Passed'
                  : 'Leakage Check Failed'}
              </StatusBadge>
            </div>
          </div>

          <MissingInfoAlert warnings={validationResult.missing_clinical_fields || []} />

          <div className="rounded-lg bg-slate-50 p-3 text-xs text-slate-700">
            <p className="font-semibold text-slate-900">Normalized Feature Summary</p>
            <pre className="mt-1 overflow-x-auto font-mono text-[11px]">
              {JSON.stringify(validationResult.normalized_feature_summary, null, 2)}
            </pre>
          </div>
        </section>
      )}
    </div>
  );
}

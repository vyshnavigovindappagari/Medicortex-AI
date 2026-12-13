import { useEffect, useState } from 'react';
import { RefreshCw, Search, UserPlus, Users } from 'lucide-react';
import { formatApiError } from '../api/client';
import { patientsCrudService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';

export function PatientsPage() {
  const { hasRole } = useAuth();
  const canCreatePatient = hasRole('clinician', 'admin');

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [patients, setPatients] = useState([]);
  const [total, setTotal] = useState(0);
  const [lookupId, setLookupId] = useState('');
  const [selectedPatient, setSelectedPatient] = useState(null);

  const [gender, setGender] = useState('F');
  const [dob, setDob] = useState('1968-05-14T00:00:00Z');
  const [splitGroup, setSplitGroup] = useState('train');
  const [creating, setCreating] = useState(false);
  const [createSuccess, setCreateSuccess] = useState('');

  const loadPatients = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await patientsCrudService.listPatients({ limit: 25, offset: 0 });
      setPatients(res.items || []);
      setTotal(res.total ?? 0);
    } catch (err) {
      setError(formatApiError(err, 'Failed to load synthetic EHR patient directory.'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadPatients();
  }, []);

  const handleLookup = async (e) => {
    e.preventDefault();
    if (!lookupId.trim()) return;
    setError('');
    try {
      const record = await patientsCrudService.getPatient(Number(lookupId));
      setSelectedPatient(record);
    } catch (err) {
      setSelectedPatient(null);
      setError(formatApiError(err, `Patient #${lookupId} lookup failed.`));
    }
  };

  const handleCreate = async (e) => {
    e.preventDefault();
    setError('');
    setCreateSuccess('');
    setCreating(true);
    try {
      const created = await patientsCrudService.createPatient({
        gender,
        dob,
        split_group: splitGroup || null,
      });
      setCreateSuccess(`Created synthetic EHR patient record #${created.subject_id}.`);
      await loadPatients();
    } catch (err) {
      setError(formatApiError(err, 'Unable to create patient record.'));
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            EHR Patients Directory
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            PostgreSQL `ehr.patients` records (read-only research view for Researchers; gated
            creation for Clinicians &amp; Admins).
          </p>
        </div>
        <button
          type="button"
          onClick={loadPatients}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh ({total})
        </button>
      </div>

      <ErrorAlert message={error} />
      {createSuccess && (
        <div className="rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-sm font-medium text-teal-900 shadow-xs">
          {createSuccess}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm lg:col-span-2">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <h3 className="flex items-center gap-2.5 text-base font-semibold text-slate-900">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                <Users className="h-4 w-4" aria-hidden="true" />
              </span>
              Registered EHR Patients ({total})
            </h3>
            <form onSubmit={handleLookup} className="flex items-center gap-2">
              <input
                type="number"
                min="1"
                value={lookupId}
                onChange={(e) => setLookupId(e.target.value)}
                placeholder="Lookup subject_id..."
                className="w-44 rounded-xl border border-slate-300 px-3 py-1.5 text-xs focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1 rounded-xl bg-[#172554] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-950"
              >
                <Search className="h-3.5 w-3.5" aria-hidden="true" />
                Find
              </button>
            </form>
          </div>

          {selectedPatient && (
            <div className="mb-4 rounded-xl border border-indigo-200 bg-indigo-50/70 p-3.5 text-xs text-indigo-950">
              <strong>Selected Patient #{selectedPatient.subject_id}:</strong> Gender{' '}
              {selectedPatient.gender}, DOB {selectedPatient.dob}, Split{' '}
              {selectedPatient.split_group || 'unassigned'}
            </div>
          )}

          {loading ? (
            <p className="py-6 text-sm text-slate-500">Loading patient directory...</p>
          ) : patients.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-6 text-center text-sm text-slate-600">
              No persistent EHR rows currently stored in PostgreSQL `ehr.patients`. Production DB
              remains clean with zero seeded patient rows.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-[#f6f8fc] font-semibold uppercase text-slate-500">
                  <tr>
                    <th className="px-3 py-2.5">Subject ID</th>
                    <th className="px-3 py-2.5">Gender</th>
                    <th className="px-3 py-2.5">DOB</th>
                    <th className="px-3 py-2.5">Split Group</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {patients.map((p) => (
                    <tr key={p.subject_id} className="transition hover:bg-slate-50/80">
                      <td className="tabular-nums px-3 py-2.5 font-mono font-semibold text-slate-900">
                        #{p.subject_id}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">{p.gender}</td>
                      <td className="tabular-nums px-3 py-2.5 font-mono text-slate-600">{p.dob}</td>
                      <td className="px-3 py-2.5">
                        <StatusBadge status="primary">{p.split_group || 'unassigned'}</StatusBadge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <h3 className="flex items-center gap-2.5 border-b border-slate-100 pb-4 text-base font-semibold text-slate-900">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
              <UserPlus className="h-4 w-4" aria-hidden="true" />
            </span>
            Create Synthetic Patient
          </h3>
          {!canCreatePatient ? (
            <div className="mt-4 rounded-xl border border-slate-100 bg-[#f6f8fc] p-4 text-xs leading-relaxed text-slate-600">
              Your current role has read-only directory access. Clinician or Admin privileges are
              required to register synthetic EHR patient records.
            </div>
          ) : (
            <form onSubmit={handleCreate} className="mt-4 space-y-4">
              <div>
                <label htmlFor="pt-gender" className="block text-xs font-medium text-slate-700">
                  Gender
                </label>
                <select
                  id="pt-gender"
                  value={gender}
                  onChange={(e) => setGender(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                >
                  <option value="F">F</option>
                  <option value="M">M</option>
                  <option value="OTHER">OTHER</option>
                </select>
              </div>
              <div>
                <label htmlFor="pt-dob" className="block text-xs font-medium text-slate-700">
                  De-Identified Synthetic DOB (ISO)
                </label>
                <input
                  id="pt-dob"
                  type="text"
                  value={dob}
                  onChange={(e) => setDob(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-xs focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                  required
                />
              </div>
              <div>
                <label htmlFor="pt-split" className="block text-xs font-medium text-slate-700">
                  Split Group
                </label>
                <select
                  id="pt-split"
                  value={splitGroup}
                  onChange={(e) => setSplitGroup(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                >
                  <option value="train">train</option>
                  <option value="val">val</option>
                  <option value="test">test</option>
                </select>
              </div>
              <button
                type="submit"
                disabled={creating}
                className="w-full rounded-xl bg-[#4f46e5] px-4 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
              >
                {creating ? 'Saving...' : 'Create Synthetic Patient'}
              </button>
            </form>
          )}
        </section>
      </div>
    </div>
  );
}

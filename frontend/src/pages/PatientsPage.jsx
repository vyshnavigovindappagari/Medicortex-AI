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
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">EHR Patients Directory</h2>
          <p className="text-sm text-slate-600">
            PostgreSQL `ehr.patients` records (read-only research view for Researchers; gated
            creation for Clinicians &amp; Admins).
          </p>
        </div>
        <button
          type="button"
          onClick={loadPatients}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh ({total})
        </button>
      </div>

      <ErrorAlert message={error} />
      {createSuccess && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900">
          {createSuccess}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <Users className="h-4 w-4 text-blue-700" aria-hidden="true" />
              Registered EHR Patients ({total})
            </h3>
            <form onSubmit={handleLookup} className="flex items-center gap-2">
              <input
                type="number"
                min="1"
                value={lookupId}
                onChange={(e) => setLookupId(e.target.value)}
                placeholder="Lookup subject_id..."
                className="w-44 rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-900"
              >
                <Search className="h-3.5 w-3.5" aria-hidden="true" />
                Find
              </button>
            </form>
          </div>

          {selectedPatient && (
            <div className="mb-4 rounded-lg border border-blue-200 bg-blue-50 p-3 text-xs text-blue-950">
              <strong>Selected Patient #{selectedPatient.subject_id}:</strong> Gender{' '}
              {selectedPatient.gender}, DOB {selectedPatient.dob}, Split{' '}
              {selectedPatient.split_group || 'unassigned'}
            </div>
          )}

          {loading ? (
            <p className="text-sm text-slate-500">Loading patient directory...</p>
          ) : patients.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm text-slate-600">
              No persistent EHR rows currently stored in PostgreSQL `ehr.patients`. Production DB
              remains clean with zero seeded patient rows.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 font-semibold text-slate-600">
                  <tr>
                    <th className="px-3 py-2">Subject ID</th>
                    <th className="px-3 py-2">Gender</th>
                    <th className="px-3 py-2">DOB</th>
                    <th className="px-3 py-2">Split Group</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {patients.map((p) => (
                    <tr key={p.subject_id} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                        #{p.subject_id}
                      </td>
                      <td className="px-3 py-2">{p.gender}</td>
                      <td className="px-3 py-2 font-mono">{p.dob}</td>
                      <td className="px-3 py-2">
                        <StatusBadge status="neutral">{p.split_group || 'unassigned'}</StatusBadge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <UserPlus className="h-4 w-4 text-teal-700" aria-hidden="true" />
            Create Synthetic Patient
          </h3>
          {!canCreatePatient ? (
            <p className="mt-3 text-xs text-slate-600">
              Your current role has read-only directory access. Clinician or Admin privileges are
              required to register synthetic EHR patient records.
            </p>
          ) : (
            <form onSubmit={handleCreate} className="mt-4 space-y-3">
              <div>
                <label htmlFor="pt-gender" className="block text-xs font-medium text-slate-700">
                  Gender
                </label>
                <select
                  id="pt-gender"
                  value={gender}
                  onChange={(e) => setGender(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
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
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs"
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
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="train">train</option>
                  <option value="val">val</option>
                  <option value="test">test</option>
                </select>
              </div>
              <button
                type="submit"
                disabled={creating}
                className="w-full rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-60"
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

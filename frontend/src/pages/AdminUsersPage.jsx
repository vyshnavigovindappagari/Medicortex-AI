import { useEffect, useState } from 'react';
import { RefreshCw, Shield, UserPlus } from 'lucide-react';
import { formatApiError } from '../api/client';
import { usersService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';

export function AdminUsersPage() {
  const [users, setUsers] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [form, setForm] = useState({
    username: '',
    email: '',
    full_name: '',
    password: '',
    role: 'clinician',
  });
  const [creating, setCreating] = useState(false);

  const fetchUsers = async () => {
    setLoading(true);
    setError('');
    try {
      const data = await usersService.listUsers({ limit: 50, offset: 0 });
      setUsers(data.items || []);
      setTotal(data.total || 0);
    } catch (err) {
      setError(formatApiError(err, 'Unable to load users list (Admin role required).'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchUsers();
  }, []);

  const handleCreateUser = async (event) => {
    event.preventDefault();
    setError('');
    setCreating(true);
    try {
      await usersService.createUser({
        ...form,
        username: form.username.trim(),
        email: form.email.trim(),
        full_name: form.full_name.trim(),
        is_active: true,
      });
      setForm({ username: '', email: '', full_name: '', password: '', role: 'clinician' });
      await fetchUsers();
    } catch (err) {
      setError(formatApiError(err, 'Failed to create privileged account.'));
    } finally {
      setCreating(false);
    }
  };

  const handleToggleActive = async (user) => {
    setError('');
    try {
      await usersService.updateUser(user.user_id, { is_active: !user.is_active });
      await fetchUsers();
    } catch (err) {
      setError(formatApiError(err, 'Failed to update account status.'));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div className="flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-[#4f46e5]">
            <Shield className="h-5 w-5" aria-hidden="true" />
          </span>
          <div>
            <h2 className="text-xl font-bold tracking-tight text-slate-900">
              Users &amp; RBAC Administration
            </h2>
            <p className="mt-0.5 text-sm text-slate-600">
              Admin-only account management backed by FastAPI RBAC ({total} users).
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={fetchUsers}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh
        </button>
      </div>

      <ErrorAlert message={error} />

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <h3 className="flex items-center gap-2 border-b border-slate-100 pb-3.5 text-base font-semibold text-slate-900">
          <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
            <UserPlus className="h-4 w-4" />
          </span>
          Provision User with Explicit Role
        </h3>
        <form onSubmit={handleCreateUser} className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <input
            type="text"
            required
            value={form.full_name}
            onChange={(e) => setForm((p) => ({ ...p, full_name: e.target.value }))}
            placeholder="Full Name"
            aria-label="New user full name"
            className="rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <input
            type="text"
            required
            value={form.username}
            onChange={(e) => setForm((p) => ({ ...p, username: e.target.value }))}
            placeholder="Username"
            aria-label="New user username"
            className="rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <input
            type="email"
            required
            value={form.email}
            onChange={(e) => setForm((p) => ({ ...p, email: e.target.value }))}
            placeholder="Email"
            aria-label="New user email"
            className="rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <input
            type="password"
            required
            minLength={8}
            value={form.password}
            onChange={(e) => setForm((p) => ({ ...p, password: e.target.value }))}
            placeholder="Password (8+ chars)"
            aria-label="New user password"
            className="rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <div className="flex gap-2">
            <select
              value={form.role}
              onChange={(e) => setForm((p) => ({ ...p, role: e.target.value }))}
              aria-label="New user role"
              className="flex-1 rounded-xl border border-slate-300 px-2.5 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
            >
              <option value="clinician">Clinician</option>
              <option value="researcher">Researcher</option>
              <option value="admin">Admin</option>
            </select>
            <button
              type="submit"
              disabled={creating}
              className="rounded-xl bg-[#4f46e5] px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-60"
            >
              Create
            </button>
          </div>
        </form>
      </section>

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        {loading ? (
          <p className="py-4 text-sm text-slate-500">Loading users...</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-[#f6f8fc] text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5 font-semibold">Username</th>
                  <th className="px-3 py-2.5 font-semibold">Full Name</th>
                  <th className="px-3 py-2.5 font-semibold">Role</th>
                  <th className="px-3 py-2.5 font-semibold">Status</th>
                  <th className="px-3 py-2.5 font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {users.map((u) => (
                  <tr key={u.user_id} className="transition hover:bg-slate-50/70">
                    <td className="px-3 py-3 font-mono text-xs font-semibold text-slate-900">
                      {u.username}
                    </td>
                    <td className="px-3 py-3 text-slate-700">{u.full_name}</td>
                    <td className="px-3 py-3 uppercase">
                      <StatusBadge status={u.role === 'admin' ? 'primary' : 'neutral'}>
                        {u.role}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-3">
                      <StatusBadge status={u.is_active ? 'eligible' : 'flagged'}>
                        {u.is_active ? 'Active' : 'Inactive'}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-3">
                      <button
                        type="button"
                        onClick={() => handleToggleActive(u)}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                      >
                        {u.is_active ? 'Deactivate' : 'Activate'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

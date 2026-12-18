import { useCallback, useEffect, useState } from 'react';
import { RefreshCw, Shield, ShieldCheck, UserPlus } from 'lucide-react';
import { formatApiError } from '../api/client';
import { usersService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';

export function AdminUsersPage() {
  const { user: currentAdmin } = useAuth();
  const [users, setUsers] = useState([]);
  const [total, setTotal] = useState(0);
  const [roleFilter, setRoleFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [form, setForm] = useState({
    username: '',
    email: '',
    full_name: '',
    password: '',
    role: 'clinician',
  });
  const [creating, setCreating] = useState(false);

  const fetchUsers = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await usersService.listUsers({
        limit: 50,
        offset: 0,
        role: roleFilter || null,
        is_active: statusFilter === '' ? null : statusFilter === 'true',
      });
      setUsers(data.items || []);
      setTotal(data.total || 0);
    } catch (err) {
      setError(formatApiError(err, 'Unable to load users list (Administrator access required).'));
    } finally {
      setLoading(false);
    }
  }, [roleFilter, statusFilter]);

  useEffect(() => {
    fetchUsers();
  }, [fetchUsers]);

  const handleCreateUser = async (event) => {
    event.preventDefault();
    setError('');
    setNotice('');
    setCreating(true);
    try {
      const created = await usersService.createUser({
        ...form,
        username: form.username.trim(),
        email: form.email.trim(),
        full_name: form.full_name.trim(),
        is_active: true,
      });
      setNotice(`Account ${created.username} created with role ${created.role}.`);
      setForm({ username: '', email: '', full_name: '', password: '', role: 'clinician' });
      await fetchUsers();
    } catch (err) {
      setError(formatApiError(err, 'Failed to create user account.'));
    } finally {
      setCreating(false);
    }
  };

  const handleUpdateRole = async (targetUser, nextRole) => {
    if (!nextRole || nextRole === targetUser.role) return;
    setError('');
    setNotice('');
    try {
      const updated = await usersService.updateUser(targetUser.user_id, { role: nextRole });
      setNotice(`Updated ${updated.username} role to ${updated.role}.`);
      await fetchUsers();
    } catch (err) {
      setError(formatApiError(err, 'Failed to update user role.'));
    }
  };

  const handleToggleActive = async (targetUser) => {
    setError('');
    setNotice('');
    try {
      const updated = await usersService.updateUser(targetUser.user_id, {
        is_active: !targetUser.is_active,
      });
      setNotice(
        `Account ${updated.username} is now ${updated.is_active ? 'active' : 'inactive'}.`
      );
      await fetchUsers();
    } catch (err) {
      setError(formatApiError(err, 'Failed to update account status.'));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div className="flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-[#4f46e5]">
            <Shield className="h-5 w-5" aria-hidden="true" />
          </span>
          <div>
            <h2 className="text-xl font-bold tracking-tight text-slate-900">
              User &amp; Role Administration
            </h2>
            <p className="mt-0.5 text-sm text-slate-600">
              Create Clinician, Researcher, or Administrator accounts and manage active access (
              {total} accounts).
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

      {notice && (
        <div
          className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-sm font-medium text-teal-900"
          role="status"
        >
          <ShieldCheck className="h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
          <span>{notice}</span>
        </div>
      )}

      <section className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc]/70 p-6">
        <div className="border-b border-slate-200/80 pb-3.5">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
              <UserPlus className="h-4 w-4" />
            </span>
            Provision Account (Clinician / Researcher / Admin)
          </h3>
          <p className="mt-1 text-xs text-slate-600">
            Public self-registration only permits Researcher accounts. Administrators create
            Clinician and privileged accounts here.
          </p>
        </div>

        <form onSubmit={handleCreateUser} className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <input
            type="text"
            required
            value={form.full_name}
            onChange={(e) => setForm((p) => ({ ...p, full_name: e.target.value }))}
            placeholder="Full Name"
            aria-label="New user full name"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <input
            type="text"
            required
            value={form.username}
            onChange={(e) => setForm((p) => ({ ...p, username: e.target.value }))}
            placeholder="Username"
            aria-label="New user username"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <input
            type="email"
            required
            value={form.email}
            onChange={(e) => setForm((p) => ({ ...p, email: e.target.value }))}
            placeholder="Email"
            aria-label="New user email"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <input
            type="password"
            required
            minLength={8}
            value={form.password}
            onChange={(e) => setForm((p) => ({ ...p, password: e.target.value }))}
            placeholder="Password (8+ chars)"
            aria-label="New user password"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
          />
          <div className="flex gap-2">
            <select
              value={form.role}
              onChange={(e) => setForm((p) => ({ ...p, role: e.target.value }))}
              aria-label="New user role"
              className="flex-1 rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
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
              {creating ? 'Creating...' : 'Create'}
            </button>
          </div>
        </form>
      </section>

      <section className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-base font-semibold text-slate-900">Workspace Accounts</h3>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={roleFilter}
              onChange={(e) => setRoleFilter(e.target.value)}
              aria-label="Filter by role"
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5"
            >
              <option value="">All Roles</option>
              <option value="admin">Admin</option>
              <option value="clinician">Clinician</option>
              <option value="researcher">Researcher</option>
            </select>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by status"
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5"
            >
              <option value="">All Statuses</option>
              <option value="true">Active Only</option>
              <option value="false">Inactive Only</option>
            </select>
          </div>
        </div>

        {loading ? (
          <p className="py-4 text-sm text-slate-500">Loading users...</p>
        ) : users.length === 0 ? (
          <p className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500">
            No user accounts match the selected filter.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-[#f6f8fc] text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5 font-semibold">Username</th>
                  <th className="px-3 py-2.5 font-semibold">Full Name</th>
                  <th className="px-3 py-2.5 font-semibold">Email</th>
                  <th className="px-3 py-2.5 font-semibold">Role</th>
                  <th className="px-3 py-2.5 font-semibold">Status</th>
                  <th className="px-3 py-2.5 font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {users.map((u) => {
                  const isSelf = currentAdmin?.user_id === u.user_id;
                  return (
                    <tr key={u.user_id} className="transition hover:bg-slate-50/70">
                      <td className="px-3 py-3 font-mono text-xs font-semibold text-slate-900">
                        {u.username}
                      </td>
                      <td className="px-3 py-3 text-slate-700">{u.full_name}</td>
                      <td className="px-3 py-3 font-mono text-xs text-slate-500">
                        {u.email || '—'}
                      </td>
                      <td className="px-3 py-3">
                        <div className="flex items-center gap-2">
                          <StatusBadge
                            status={
                              u.role === 'admin'
                                ? 'primary'
                                : u.role === 'clinician'
                                  ? 'eligible'
                                  : 'neutral'
                            }
                          >
                            {u.role}
                          </StatusBadge>
                          <select
                            value={u.role}
                            disabled={isSelf}
                            onChange={(e) => handleUpdateRole(u, e.target.value)}
                            aria-label={`Change role for ${u.username}`}
                            className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs disabled:opacity-50"
                          >
                            <option value="clinician">Clinician</option>
                            <option value="researcher">Researcher</option>
                            <option value="admin">Admin</option>
                          </select>
                        </div>
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={u.is_active ? 'eligible' : 'flagged'}>
                          {u.is_active ? 'Active' : 'Inactive'}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-3">
                        <button
                          type="button"
                          disabled={isSelf}
                          onClick={() => handleToggleActive(u)}
                          className="rounded-lg border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          {isSelf ? 'Current Admin' : u.is_active ? 'Deactivate' : 'Activate'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

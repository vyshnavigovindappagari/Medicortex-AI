import { ShieldCheck, UserCheck } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';

export function ProfileSettingsPage() {
  const { user, isAuthenticated, logout } = useAuth();

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-slate-900">User Profile &amp; Security Context</h2>
        <p className="text-sm text-slate-600">
          Verified JWT identity claims, RBAC permissions, and clinical decision-support session
          settings.
        </p>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <UserCheck className="h-4 w-4 text-blue-700" aria-hidden="true" />
            Authenticated Account
          </h3>
          <StatusBadge status={isAuthenticated && user?.is_active ? 'ok' : 'warn'}>
            {user?.is_active ? 'Active Session' : 'Inactive'}
          </StatusBadge>
        </div>

        <dl className="grid gap-4 sm:grid-cols-2 text-xs">
          <div>
            <dt className="text-slate-500">Full Name</dt>
            <dd className="mt-1 text-sm font-semibold text-slate-900">{user?.full_name || 'N/A'}</dd>
          </div>
          <div>
            <dt className="text-slate-500">Username</dt>
            <dd className="mt-1 font-mono text-sm font-semibold text-slate-900">
              {user?.username || 'N/A'}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Role (Backend-Enforced RBAC)</dt>
            <dd className="mt-1 uppercase font-semibold text-blue-800">{user?.role || 'N/A'}</dd>
          </div>
          <div>
            <dt className="text-slate-500">Email</dt>
            <dd className="mt-1 font-mono text-sm text-slate-700">{user?.email || 'N/A'}</dd>
          </div>
        </dl>

        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700 flex items-start gap-2">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
          <div>
            <p className="font-semibold text-slate-900">Privacy &amp; Synthetic Governance</p>
            <p className="mt-0.5">
              Clinical inputs entered during assessment live strictly in memory/session storage and
              are never persisted as raw notes or real patient identifiers in server logs.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={logout}
          className="rounded-lg border border-red-300 bg-red-50 px-4 py-2 text-xs font-semibold text-red-800 hover:bg-red-100"
        >
          Sign Out &amp; Clear Token
        </button>
      </section>
    </div>
  );
}

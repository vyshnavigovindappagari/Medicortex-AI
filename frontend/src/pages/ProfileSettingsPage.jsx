import { ShieldCheck, UserCheck } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';

export function ProfileSettingsPage() {
  const { user, isAuthenticated, logout } = useAuth();

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <h2 className="text-xl font-bold tracking-tight text-slate-900">
          User Profile &amp; Security Context
        </h2>
        <p className="mt-0.5 text-sm text-slate-600">
          Verified JWT identity claims, RBAC permissions, and clinical decision-support session
          settings.
        </p>
      </div>

      <section className="space-y-5 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
          <h3 className="flex items-center gap-2.5 text-base font-semibold text-slate-900">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
              <UserCheck className="h-4 w-4" aria-hidden="true" />
            </span>
            Authenticated Account
          </h3>
          <StatusBadge status={isAuthenticated && user?.is_active ? 'ok' : 'warn'}>
            {user?.is_active ? 'Active Session' : 'Inactive'}
          </StatusBadge>
        </div>

        <dl className="grid gap-4 text-xs sm:grid-cols-2">
          <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
            <dt className="font-medium text-slate-500">Full Name</dt>
            <dd className="mt-1 text-sm font-semibold text-slate-900">
              {user?.full_name || 'N/A'}
            </dd>
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
            <dt className="font-medium text-slate-500">Username</dt>
            <dd className="mt-1 font-mono text-sm font-semibold text-slate-900">
              {user?.username || 'N/A'}
            </dd>
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
            <dt className="font-medium text-slate-500">Role (Backend-Enforced RBAC)</dt>
            <dd className="mt-1 text-sm font-bold uppercase text-[#4f46e5]">
              {user?.role || 'N/A'}
            </dd>
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
            <dt className="font-medium text-slate-500">Email</dt>
            <dd className="mt-1 font-mono text-sm text-slate-700">{user?.email || 'N/A'}</dd>
          </div>
        </dl>

        <div className="flex items-start gap-2.5 rounded-xl border border-teal-200/70 bg-teal-50/60 p-4 text-xs text-slate-700">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
          <div>
            <p className="font-semibold text-teal-950">Privacy &amp; Synthetic Governance</p>
            <p className="mt-0.5 leading-relaxed">
              Clinical inputs entered during assessment live strictly in memory/session storage and
              are never persisted as raw notes or real patient identifiers in server logs.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={logout}
          className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-2 text-xs font-semibold text-rose-800 transition hover:bg-rose-100"
        >
          Sign Out &amp; Clear Token
        </button>
      </section>
    </div>
  );
}

import { useEffect, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { KeyRound, Lock, LogOut, ShieldCheck, UserCheck } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';
import { useClinicalSession } from '../context/ClinicalSessionContext';

const ROLE_PERMISSION_DESCRIPTIONS = {
  admin: 'Full administrative control, EHR read/write, clinical review creation/update, and user provisioning.',
  clinician: 'Clinical intake, risk/medication CDSS execution, EHR patient creation, and clinician review authoring.',
  researcher: 'Read-only access to EHR summaries, risk/medication evaluation, explainable AI, and saved reviews.',
};

export function ProfileSettingsPage({ defaultTab = 'profile' }) {
  const { user, isAuthenticated, logout } = useAuth();
  const { clearClinicalSession } = useClinicalSession();
  const location = useLocation();
  const navigate = useNavigate();

  const resolvedDefault =
    location.pathname === '/security' || defaultTab === 'security' ? 'security' : 'profile';
  const [activeTab, setActiveTab] = useState(resolvedDefault);

  useEffect(() => {
    setActiveTab(
      location.pathname === '/security' || defaultTab === 'security' ? 'security' : 'profile'
    );
  }, [location.pathname, defaultTab]);

  const handleLogout = () => {
    clearClinicalSession();
    logout();
    navigate('/login');
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            {activeTab === 'security' ? 'Security & Session Controls' : 'My Profile'}
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Review your signed-in account identity, role authorization scope, and clinical session
            security controls.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setActiveTab('profile')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === 'profile'
                ? 'bg-[#4f46e5] text-white shadow-sm'
                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
            }`}
          >
            <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
            My Profile
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('security')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === 'security'
                ? 'bg-[#4f46e5] text-white shadow-sm'
                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
            }`}
          >
            <Lock className="h-3.5 w-3.5" aria-hidden="true" />
            Security
          </button>
        </div>
      </div>

      {activeTab === 'profile' && (
        <section className="space-y-5 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <h3 className="flex items-center gap-2.5 text-base font-semibold text-slate-900">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                <UserCheck className="h-4 w-4" aria-hidden="true" />
              </span>
              Account Details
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
              <dt className="font-medium text-slate-500">Workspace Role</dt>
              <dd className="mt-1 text-sm font-bold uppercase text-[#4f46e5]">
                {user?.role || 'N/A'}
              </dd>
            </div>
            <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
              <dt className="font-medium text-slate-500">Email</dt>
              <dd className="mt-1 font-mono text-sm text-slate-700">{user?.email || 'N/A'}</dd>
            </div>
          </dl>
        </section>
      )}

      {activeTab === 'security' && (
        <section className="space-y-5 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <h3 className="flex items-center gap-2.5 text-base font-semibold text-slate-900">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                <KeyRound className="h-4 w-4" aria-hidden="true" />
              </span>
              Authentication &amp; Access Controls
            </h3>
            <StatusBadge status={isAuthenticated ? 'ok' : 'warn'}>
              {isAuthenticated ? 'Verified Session Token' : 'Unauthenticated'}
            </StatusBadge>
          </div>

          <div className="grid gap-4 text-xs sm:grid-cols-2">
            <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-4">
              <p className="font-semibold text-slate-900">Role-Based Access Scope</p>
              <p className="mt-1 font-semibold uppercase text-[#4f46e5]">
                {user?.role || 'researcher'}
              </p>
              <p className="mt-1 leading-relaxed text-slate-600">
                {ROLE_PERMISSION_DESCRIPTIONS[user?.role] ||
                  ROLE_PERMISSION_DESCRIPTIONS.researcher}
              </p>
            </div>
            <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-4">
              <p className="font-semibold text-slate-900">Session Storage Policy</p>
              <p className="mt-1 leading-relaxed text-slate-600">
                Access credentials remain scoped to your active browser session and are validated
                against the backend authentication service before accessing protected endpoints.
              </p>
            </div>
          </div>

          <div className="flex items-start gap-2.5 rounded-xl border border-teal-200/70 bg-teal-50/60 p-4 text-xs text-slate-700">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
            <div>
              <p className="font-semibold text-teal-950">Privacy &amp; Session Governance</p>
              <p className="mt-0.5 leading-relaxed">
                Clinical inputs entered during assessment live strictly in session memory and are
                never stored as raw clinical notes or real patient identifiers in audit logs.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={handleLogout}
            className="inline-flex items-center gap-2 rounded-xl border border-rose-300 bg-rose-50 px-4 py-2 text-xs font-semibold text-rose-800 transition hover:bg-rose-100"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            Sign Out
          </button>
        </section>
      )}
    </div>
  );
}

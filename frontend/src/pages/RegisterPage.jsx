import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, Lock, ShieldCheck, UserCheck } from 'lucide-react';
import { formatApiError } from '../api/client';
import { DisclaimerBanner, ErrorAlert } from '../components/DisclaimerBanner';
import { useAuth } from '../context/AuthContext';

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [form, setForm] = useState({
    username: '',
    email: '',
    full_name: '',
    password: '',
  });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [createdUser, setCreatedUser] = useState(null);

  const handleChange = (field) => (event) => {
    setForm((prev) => ({ ...prev, [field]: event.target.value }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      const created = await register({
        username: form.username.trim(),
        email: form.email.trim(),
        full_name: form.full_name.trim(),
        password: form.password,
      });
      setCreatedUser(created);
      setTimeout(() => {
        navigate('/login');
      }, 1200);
    } catch (err) {
      setError(formatApiError(err, 'Registration failed. Check username, email, and password.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#f6f8fc] lg:flex-row">
      {/* Left Enterprise Navy Brand Panel */}
      <aside className="relative flex flex-col justify-between overflow-hidden bg-[#172554] px-8 py-10 text-white lg:w-[42%] lg:px-12 lg:py-12">
        <div
          className="pointer-events-none absolute -top-24 -right-24 h-72 w-72 rounded-full bg-teal-500/20 blur-3xl"
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -bottom-24 -left-24 h-72 w-72 rounded-full bg-indigo-500/20 blur-3xl"
          aria-hidden="true"
        />

        <div className="relative z-10">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-600 text-white shadow-lg ring-1 ring-white/15">
              <Activity className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white">MediCortex AI</h1>
              <p className="text-xs font-medium text-teal-300">
                Researcher Workspace Provisioning
              </p>
            </div>
          </div>

          <div className="mt-10 hidden space-y-4 lg:block">
            <h2 className="text-2xl font-bold tracking-tight text-white">
              Create Researcher Account
            </h2>
            <p className="text-sm leading-relaxed text-indigo-100/80">
              Public registration grants the Researcher role by backend policy. Privileged Clinician
              or Admin roles must be provisioned by an authorized administrator.
            </p>
          </div>
        </div>

        <div className="relative z-10 mt-8 hidden space-y-3 lg:block">
          <div className="rounded-xl border border-white/10 bg-white/5 p-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-teal-300">
              <Lock className="h-4 w-4" aria-hidden="true" />
              RBAC-Enforced Access
            </div>
            <p className="mt-1 text-xs leading-relaxed text-indigo-100/75">
              Researchers can explore synthetic predictions, XAI attributions, RAG evidence, and
              model provenance without modifying clinical EHR records or user roles.
            </p>
          </div>
          <div className="rounded-xl border border-white/10 bg-white/5 p-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-indigo-200">
              <UserCheck className="h-4 w-4" aria-hidden="true" />
              Zero PHI Persistence
            </div>
            <p className="mt-1 text-xs leading-relaxed text-indigo-100/75">
              All clinical notes and predictions operate solely on synthetic development data until
              authorized MIMIC-IV approval.
            </p>
          </div>
        </div>

        <p className="relative z-10 mt-6 hidden text-xs text-indigo-200/70 lg:block">
          Passlib bcrypt hashing &bull; JWT Bearer Authentication
        </p>
      </aside>

      {/* Right Registration Card */}
      <main className="flex flex-1 flex-col justify-center px-4 py-10 sm:px-8 lg:px-14">
        <div className="mx-auto w-full max-w-md space-y-6">
          <div className="rounded-2xl border border-slate-200/80 bg-white p-7 shadow-xl shadow-slate-900/5 sm:p-8">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-xl font-bold tracking-tight text-slate-900">
                  Public Registration
                </h2>
                <p className="mt-1 text-xs text-slate-500">
                  Public registration grants the Researcher role by backend policy.
                </p>
              </div>
              <span className="rounded-lg bg-teal-50 px-2.5 py-1 text-[11px] font-semibold text-teal-700">
                Researcher
              </span>
            </div>

            <form onSubmit={handleSubmit} className="mt-5 space-y-4">
              <ErrorAlert message={error} />

              {createdUser && (
                <div className="flex items-start gap-2.5 rounded-xl border border-teal-200 bg-teal-50 p-3.5 text-sm text-teal-900">
                  <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
                  <span>
                    Account <strong>{createdUser.username}</strong> created with role{' '}
                    <strong className="uppercase">{createdUser.role}</strong>. Redirecting to
                    login...
                  </span>
                </div>
              )}

              <div>
                <label htmlFor="reg-fullname" className="block text-sm font-medium text-slate-700">
                  Full Name
                </label>
                <input
                  id="reg-fullname"
                  type="text"
                  required
                  value={form.full_name}
                  onChange={handleChange('full_name')}
                  placeholder="Dr. Ada Researcher"
                  className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 transition focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                />
              </div>

              <div>
                <label htmlFor="reg-username" className="block text-sm font-medium text-slate-700">
                  Username
                </label>
                <input
                  id="reg-username"
                  type="text"
                  required
                  minLength={3}
                  value={form.username}
                  onChange={handleChange('username')}
                  placeholder="ada_researcher"
                  className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 transition focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                />
              </div>

              <div>
                <label htmlFor="reg-email" className="block text-sm font-medium text-slate-700">
                  Email
                </label>
                <input
                  id="reg-email"
                  type="email"
                  required
                  value={form.email}
                  onChange={handleChange('email')}
                  placeholder="researcher@hospital.example"
                  className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 transition focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                />
              </div>

              <div>
                <label htmlFor="reg-password" className="block text-sm font-medium text-slate-700">
                  Password (min 8 characters)
                </label>
                <input
                  id="reg-password"
                  type="password"
                  required
                  minLength={8}
                  value={form.password}
                  onChange={handleChange('password')}
                  placeholder="At least 8 characters"
                  className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 transition focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                />
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full rounded-xl bg-[#4f46e5] px-4 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
              >
                {submitting ? 'Creating Account...' : 'Register Researcher Account'}
              </button>
            </form>

            <div className="mt-6 border-t border-slate-100 pt-5 text-center text-xs text-slate-600">
              Already have credentials?{' '}
              <Link
                to="/login"
                className="font-semibold text-[#4f46e5] transition hover:text-indigo-700 hover:underline"
              >
                Back to Sign In
              </Link>
            </div>
          </div>

          <DisclaimerBanner compact />
        </div>
      </main>
    </div>
  );
}

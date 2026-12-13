import { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { Activity, Lock, Network, ShieldCheck, Sparkles, User } from 'lucide-react';
import { formatApiError } from '../api/client';
import { DisclaimerBanner, ErrorAlert } from '../components/DisclaimerBanner';
import { useAuth } from '../context/AuthContext';

const CAPABILITY_PILLARS = [
  {
    icon: Sparkles,
    title: 'Multimodal Calibrated Risk Engine',
    detail: 'Branch A fuses LightGBM structured features with Bio_ClinicalBERT note embeddings.',
  },
  {
    icon: Network,
    title: 'Inductive Ranking & Deterministic Safety',
    detail: 'Branch B GraphSAGE + BPR paired with rule-based DDI and contraindication screening.',
  },
  {
    icon: ShieldCheck,
    title: 'Patient-Centric XAI & Governance',
    detail: 'SHAP, Integrated Gradients, and GNNExplainer with leakage-guarded clinical inputs.',
  },
];

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const redirectTarget = location.state?.from || '/';

  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      await login({ username: username.trim(), password });
      navigate(redirectTarget, { replace: true });
    } catch (err) {
      setError(formatApiError(err, 'Invalid username or password.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#f6f8fc] lg:flex-row">
      {/* Left Enterprise Navy Brand Panel */}
      <aside className="relative flex flex-col justify-between overflow-hidden bg-[#172554] px-8 py-10 text-white lg:w-[44%] lg:px-12 lg:py-12">
        <div
          className="pointer-events-none absolute -top-24 -right-24 h-72 w-72 rounded-full bg-indigo-500/20 blur-3xl"
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -bottom-24 -left-24 h-72 w-72 rounded-full bg-teal-500/15 blur-3xl"
          aria-hidden="true"
        />

        <div className="relative z-10">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#4f46e5] text-white shadow-lg shadow-indigo-950/50 ring-1 ring-white/15">
              <Activity className="h-5 w-5 text-teal-300" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white">MediCortex AI</h1>
              <p className="text-xs font-medium text-teal-300">
                Clinical Intelligence &amp; Medication Safety
              </p>
            </div>
          </div>

          <div className="mt-10 hidden space-y-4 lg:block">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-400/30 bg-teal-500/15 px-3 py-1 text-xs font-semibold text-teal-200">
              <span className="h-1.5 w-1.5 rounded-full bg-teal-400" />
              Synthetic Research Prototype
            </span>
            <h2 className="text-2xl font-bold leading-snug tracking-tight text-white">
              Patient-Centric Clinical Risk Assessment &amp; Medication Decision Support
            </h2>
            <p className="text-sm leading-relaxed text-indigo-100/80">
              Unified FastAPI + PyTorch clinical workspace built with strict temporal leakage
              controls, deterministic safety separation, and reproducible provenance tracking.
            </p>
          </div>
        </div>

        <div className="relative z-10 mt-8 hidden space-y-4 lg:block">
          {CAPABILITY_PILLARS.map((item) => {
            const Icon = item.icon;
            return (
              <div
                key={item.title}
                className="flex items-start gap-3.5 rounded-xl border border-white/10 bg-white/5 p-3.5 backdrop-blur-sm"
              >
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-500/25 text-teal-300">
                  <Icon className="h-4 w-4" aria-hidden="true" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-white">{item.title}</p>
                  <p className="mt-0.5 text-xs leading-relaxed text-indigo-100/75">{item.detail}</p>
                </div>
              </div>
            );
          })}
        </div>

        <p className="relative z-10 mt-6 hidden text-xs text-indigo-200/70 lg:block">
          Research Decision Support Only &bull; All clinical actions require licensed clinician
          verification.
        </p>
      </aside>

      {/* Right Sign-In Form */}
      <main className="flex flex-1 flex-col justify-center px-4 py-10 sm:px-8 lg:px-14">
        <div className="mx-auto w-full max-w-md space-y-6">
          <div className="rounded-2xl border border-slate-200/80 bg-white p-7 shadow-xl shadow-slate-900/5 sm:p-8">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-xl font-bold tracking-tight text-slate-900">
                  Sign in to Workspace
                </h2>
                <p className="mt-1 text-xs text-slate-500">
                  Authenticated via FastAPI JWT Bearer tokens with backend RBAC enforcement.
                </p>
              </div>
              <span className="rounded-lg bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-[#4f46e5]">
                JWT Auth
              </span>
            </div>

            <form onSubmit={handleSubmit} className="mt-6 space-y-4">
              <ErrorAlert message={error} />

              <div>
                <label
                  htmlFor="login-username"
                  className="block text-sm font-medium text-slate-700"
                >
                  Username or Email
                </label>
                <div className="relative mt-1.5">
                  <User
                    className="pointer-events-none absolute top-2.5 left-3.5 h-4 w-4 text-slate-400"
                    aria-hidden="true"
                  />
                  <input
                    id="login-username"
                    type="text"
                    required
                    autoComplete="username"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    placeholder="Enter username"
                    className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pr-3.5 pl-10 text-sm text-slate-900 transition focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                  />
                </div>
              </div>

              <div>
                <label
                  htmlFor="login-password"
                  className="block text-sm font-medium text-slate-700"
                >
                  Password
                </label>
                <div className="relative mt-1.5">
                  <Lock
                    className="pointer-events-none absolute top-2.5 left-3.5 h-4 w-4 text-slate-400"
                    aria-hidden="true"
                  />
                  <input
                    id="login-password"
                    type="password"
                    required
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Enter password"
                    className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pr-3.5 pl-10 text-sm text-slate-900 transition focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                  />
                </div>
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full rounded-xl bg-[#4f46e5] px-4 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 focus:ring-2 focus:ring-[#4f46e5]/40 focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
              >
                {submitting ? 'Signing in...' : 'Sign In'}
              </button>
            </form>

            <div className="mt-6 border-t border-slate-100 pt-5 text-center text-xs text-slate-600">
              Need a Researcher account?{' '}
              <Link
                to="/register"
                className="font-semibold text-[#4f46e5] transition hover:text-indigo-700 hover:underline"
              >
                Register public account
              </Link>
            </div>
          </div>

          <DisclaimerBanner compact />
        </div>
      </main>
    </div>
  );
}

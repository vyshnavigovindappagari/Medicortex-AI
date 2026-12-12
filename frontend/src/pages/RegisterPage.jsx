import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, ShieldCheck } from 'lucide-react';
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
    <div className="flex min-h-screen flex-col justify-center bg-slate-900 px-4 py-10">
      <div className="mx-auto w-full max-w-md space-y-6">
        <div className="text-center text-white">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-teal-600 shadow-lg">
            <Activity className="h-6 w-6" aria-hidden="true" />
          </div>
          <h1 className="mt-4 text-2xl font-bold tracking-tight">Create Researcher Account</h1>
          <p className="mt-1 text-sm text-slate-300">
            Public registration grants the Researcher role by backend policy.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xl sm:p-8">
          <form onSubmit={handleSubmit} className="space-y-4">
            <ErrorAlert message={error} />

            {createdUser && (
              <div className="flex items-start gap-2 rounded-xl border border-teal-200 bg-teal-50 p-3 text-sm text-teal-900">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
                <span>
                  Account <strong>{createdUser.username}</strong> created with role{' '}
                  <strong className="uppercase">{createdUser.role}</strong>. Redirecting to login...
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
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/20 focus:outline-none"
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
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/20 focus:outline-none"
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
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/20 focus:outline-none"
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
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/20 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-blue-800 disabled:opacity-60"
            >
              {submitting ? 'Creating Account...' : 'Register Researcher Account'}
            </button>
          </form>

          <p className="mt-5 text-center text-xs text-slate-600">
            Already have credentials?{' '}
            <Link to="/login" className="font-semibold text-blue-700 hover:underline">
              Back to Sign In
            </Link>
          </p>
        </div>

        <DisclaimerBanner compact />
      </div>
    </div>
  );
}

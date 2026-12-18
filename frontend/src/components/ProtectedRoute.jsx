import { Link, Navigate, useLocation } from 'react-router-dom';
import { ShieldAlert } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export function ProtectedRoute({ children, allowedRoles = null }) {
  const { isAuthenticated, initializing, user } = useAuth();
  const location = useLocation();

  if (initializing) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#f6f8fc] text-slate-700">
        <div className="rounded-2xl border border-slate-200/80 bg-white px-6 py-4 text-sm font-medium shadow-sm">
          Verifying clinical session...
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  if (allowedRoles && !allowedRoles.includes(user?.role)) {
    return (
      <div className="mx-auto max-w-2xl rounded-2xl border border-rose-200 bg-rose-50 p-6 text-rose-900 shadow-xs">
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
          <div>
            <h2 className="text-lg font-semibold">Access Restricted</h2>
            <p className="mt-1 text-sm">
              Your role (<span className="font-mono font-medium">{user?.role}</span>) does not have
              permission to access this workspace section (requires:{' '}
              <span className="font-mono font-medium">{allowedRoles.join(', ')}</span>).
            </p>
            <Link
              to="/"
              className="mt-4 inline-flex items-center rounded-xl border border-rose-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-rose-900 transition hover:bg-rose-100"
            >
              Return to Dashboard
            </Link>
          </div>
        </div>
      </div>
    );
  }

  return children;
}

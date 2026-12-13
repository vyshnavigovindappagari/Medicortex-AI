import { Navigate, useLocation } from 'react-router-dom';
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
      <div className="mx-auto max-w-2xl rounded-2xl border border-rose-200 bg-rose-50 p-6 text-rose-900 shadow-sm">
        <h2 className="text-lg font-semibold">Access Restricted</h2>
        <p className="mt-1 text-sm">
          Your role (<span className="font-mono font-medium">{user?.role}</span>) does not have
          permission to view this administrative workspace.
        </p>
      </div>
    );
  }

  return children;
}

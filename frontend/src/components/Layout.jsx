import { useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import {
  Activity,
  BookOpen,
  Brain,
  ClipboardCheck,
  Cpu,
  Database,
  HeartPulse,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Pill,
  ShieldCheck,
  UserCheck,
  Users,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { DisclaimerBanner } from './DisclaimerBanner';

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, roles: null },
  { to: '/patients', label: 'EHR Patients', icon: Database, roles: null },
  { to: '/assessment', label: 'Patient Assessment', icon: ClipboardCheck, roles: null },
  { to: '/risk', label: 'Risk Prediction', icon: HeartPulse, roles: null },
  { to: '/medications', label: 'Medications & Safety', icon: Pill, roles: null },
  { to: '/xai', label: 'Explainable AI', icon: Brain, roles: null },
  { to: '/decision-support', label: 'Unified CDSS', icon: ShieldCheck, roles: null },
  { to: '/rag', label: 'Knowledge RAG', icon: BookOpen, roles: null },
  { to: '/history', label: 'Prediction History', icon: History, roles: null },
  { to: '/models', label: 'Model Provenance', icon: Cpu, roles: null },
  { to: '/profile', label: 'Profile & Security', icon: UserCheck, roles: null },
  { to: '/admin/users', label: 'Users & RBAC', icon: Users, roles: ['admin'] },
];

export function Layout() {
  const { user, logout, hasRole } = useAuth();
  const { clearClinicalSession } = useClinicalSession();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const visibleNav = NAV_ITEMS.filter((item) => !item.roles || hasRole(...item.roles));

  const handleLogout = () => {
    clearClinicalSession();
    logout();
    navigate('/login');
  };

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-slate-900/50 lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside
        aria-label="Primary navigation"
        className={`fixed inset-y-0 left-0 z-30 flex w-68 flex-col bg-slate-900 text-slate-100 transition-transform duration-150 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 text-white shadow-sm">
              <Activity className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <span className="block text-base font-bold tracking-tight text-white">
                MediCortex AI
              </span>
              <span className="block text-[11px] font-medium text-teal-300">
                Clinical Decision Support
              </span>
            </div>
          </div>
          <button
            type="button"
            className="rounded-md p-1 text-slate-300 hover:bg-slate-800 lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {visibleNav.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3.5 py-2.5 text-sm font-medium transition-colors ${
                    isActive
                      ? 'border-l-4 border-teal-400 bg-blue-700/80 text-white'
                      : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="border-t border-slate-800 p-4">
          <div className="rounded-lg bg-slate-800/80 p-3">
            <p className="truncate text-sm font-semibold text-white">
              {user?.full_name || user?.username || 'Authenticated User'}
            </p>
            <div className="mt-1 flex items-center justify-between gap-2">
              <span className="inline-flex rounded-full bg-teal-900/80 px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-teal-200">
                {user?.role || 'researcher'}
              </span>
              <button
                type="button"
                onClick={handleLogout}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-slate-300 hover:bg-slate-700 hover:text-white"
              >
                <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                Logout
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-10 flex items-center justify-between border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-slate-700 hover:bg-slate-100 lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-sm font-semibold text-slate-900 sm:text-base">
                Multimodal Risk Assessment &amp; Medication Safety Workbench
              </h1>
              <p className="text-xs text-slate-500">
                Branch A (LightGBM + Bio_ClinicalBERT + MLP) &bull; Branch B (GraphSAGE + BPR +
                Deterministic Safety)
              </p>
            </div>
          </div>
          <div className="hidden items-center gap-2 sm:flex">
            <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-800">
              Research Prototype
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 space-y-6 px-4 py-6 sm:px-6">
          <DisclaimerBanner compact />
          <Outlet />
        </main>
      </div>
    </div>
  );
}

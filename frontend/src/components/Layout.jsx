import { useState } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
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

const NAV_GROUPS = [
  {
    section: 'Workspace',
    items: [
      { to: '/', label: 'Dashboard', icon: LayoutDashboard, roles: null },
      { to: '/patients', label: 'EHR Patients', icon: Database, roles: null },
      { to: '/assessment', label: 'Patient Assessment', icon: ClipboardCheck, roles: null },
    ],
  },
  {
    section: 'Clinical AI & Safety',
    items: [
      { to: '/risk', label: 'Risk Prediction', icon: HeartPulse, roles: null },
      { to: '/medications', label: 'Medications & Safety', icon: Pill, roles: null },
      { to: '/xai', label: 'Explainable AI', icon: Brain, roles: null },
      { to: '/decision-support', label: 'Unified CDSS', icon: ShieldCheck, roles: null },
      { to: '/rag', label: 'Knowledge RAG', icon: BookOpen, roles: null },
    ],
  },
  {
    section: 'Governance & Account',
    items: [
      { to: '/history', label: 'Prediction History', icon: History, roles: null },
      { to: '/models', label: 'Model Provenance', icon: Cpu, roles: null },
      { to: '/profile', label: 'Profile & Security', icon: UserCheck, roles: null },
      { to: '/admin/users', label: 'Users & RBAC', icon: Users, roles: ['admin'] },
    ],
  },
];

const ROUTE_TITLES = {
  '/': 'Workspace · Clinical Overview',
  '/patients': 'Workspace · EHR Registry',
  '/assessment': 'Workspace · Clinical Intake',
  '/risk': 'Branch A · Multimodal Risk Workbench',
  '/medications': 'Branch B · Medication Safety Console',
  '/xai': 'Explainability · Attribution Workbench',
  '/decision-support': 'Unified CDSS · Combined Assessment',
  '/rag': 'Governance · Offline RAG Console',
  '/history': 'Audit · Anonymized Inference Ledger',
  '/models': 'Governance · Artifact Provenance',
  '/profile': 'Account · Security & Session',
  '/admin/users': 'Administration · Access Control',
};

export function Layout() {
  const { user, logout, hasRole } = useAuth();
  const { clearClinicalSession } = useClinicalSession();
  const navigate = useNavigate();
  const location = useLocation();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const handleLogout = () => {
    clearClinicalSession();
    logout();
    navigate('/login');
  };

  const pageTitle =
    ROUTE_TITLES[location.pathname] || 'Multimodal Risk Assessment & Medication Safety Workbench';

  return (
    <div className="flex min-h-screen bg-[#f6f8fc] text-slate-900">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-slate-950/60 backdrop-blur-xs lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Dark Navy Enterprise Sidebar (#172554) */}
      <aside
        aria-label="Primary navigation"
        className={`fixed inset-y-0 left-0 z-30 flex w-72 flex-col border-r border-indigo-950 bg-[#172554] text-slate-100 shadow-xl transition-transform duration-150 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-white/10 px-5 py-4.5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-teal-500 text-white shadow-md shadow-indigo-950/50">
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
            className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-5 overflow-y-auto px-3.5 py-5">
          {NAV_GROUPS.map((group) => {
            const visibleItems = group.items.filter(
              (item) => !item.roles || hasRole(...item.roles)
            );
            if (visibleItems.length === 0) return null;
            return (
              <div key={group.section}>
                <p className="px-3 pb-1.5 text-[10px] font-semibold uppercase tracking-wider text-indigo-300/80">
                  {group.section}
                </p>
                <div className="space-y-1">
                  {visibleItems.map((item) => {
                    const Icon = item.icon;
                    return (
                      <NavLink
                        key={item.to}
                        to={item.to}
                        end={item.to === '/'}
                        onClick={() => setSidebarOpen(false)}
                        className={({ isActive }) =>
                          `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all ${
                            isActive
                              ? 'border-l-4 border-teal-400 bg-[#4f46e5] text-white shadow-sm shadow-indigo-950/40'
                              : 'text-slate-200/85 hover:bg-white/10 hover:text-white'
                          }`
                        }
                      >
                        <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                        <span>{item.label}</span>
                      </NavLink>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </nav>

        <div className="border-t border-white/10 p-4">
          <div className="rounded-xl border border-white/10 bg-white/5 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <p className="truncate text-sm font-semibold text-white">
                {user?.full_name || user?.username || 'Authenticated User'}
              </p>
              <span className="h-2 w-2 shrink-0 rounded-full bg-teal-400" title="Active Session" />
            </div>
            <div className="mt-2 flex items-center justify-between gap-2">
              <span className="inline-flex rounded-full border border-teal-400/30 bg-teal-500/20 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-teal-200">
                {user?.role || 'researcher'}
              </span>
              <button
                type="button"
                onClick={handleLogout}
                className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 hover:text-white"
              >
                <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                Logout
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-10 flex items-center justify-between border-b border-slate-200/80 bg-white/95 px-4 py-3.5 backdrop-blur sm:px-7">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-xl border border-slate-200 bg-white p-2 text-slate-700 shadow-xs hover:bg-slate-50 lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-sm font-bold text-slate-900 sm:text-base">{pageTitle}</h1>
              <p className="text-xs text-slate-500">
                Branch A (LightGBM + Bio_ClinicalBERT + MLP) &bull; Branch B (GraphSAGE + BPR +
                Deterministic Safety)
              </p>
            </div>
          </div>
          <div className="hidden items-center gap-2 sm:flex">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800">
              <span className="h-1.5 w-1.5 rounded-full bg-teal-600" />
              Healthcare CDSS
            </span>
            <span className="rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700">
              Research Prototype
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 space-y-6 px-4 py-6 sm:px-7">
          <DisclaimerBanner compact />
          <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-5 shadow-sm sm:p-6">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}

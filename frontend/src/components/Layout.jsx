import { useEffect, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import {
  Activity,
  BookOpen,
  ChevronDown,
  ClipboardCheck,
  Cpu,
  FlaskConical,
  HeartPulse,
  History,
  Info,
  LayoutDashboard,
  Lightbulb,
  Lock,
  LogOut,
  Menu,
  Pill,
  ShieldCheck,
  Stethoscope,
  User,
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
      { to: '/patients', label: 'Patients', icon: Users, roles: null },
      { to: '/assessment', label: 'Clinical Assessment', icon: ClipboardCheck, roles: null },
    ],
  },
  {
    section: 'Clinical Intelligence',
    items: [
      { to: '/risk', label: 'Risk Prediction', icon: HeartPulse, roles: null },
      { to: '/medications', label: 'Medication Decision Support', icon: Pill, roles: null },
      { to: '/xai', label: 'Explainable AI', icon: Lightbulb, roles: null },
      { to: '/decision-support', label: 'Decision Support', icon: Stethoscope, roles: null },
      { to: '/rag', label: 'Knowledge Assistant', icon: BookOpen, roles: null },
    ],
  },
  {
    section: 'Settings & Activity',
    items: [
      { to: '/history', label: 'Assessment History', icon: History, roles: null },
      { to: '/models', label: 'Model Information', icon: Cpu, roles: null },
      {
        to: '/medication-intelligence',
        label: 'Regulatory Catalog (Research)',
        icon: FlaskConical,
        roles: ['admin', 'researcher'],
      },
      { to: '/admin/users', label: 'User Management', icon: ShieldCheck, roles: ['admin'] },
      { to: '/about', label: 'About Us', icon: Info, roles: null },
    ],
  },
];

const ROUTE_TITLES = {
  '/': 'Workspace Overview',
  '/patients': 'Patient Registry',
  '/assessment': 'Patient Intake & Assessment',
  '/risk': 'Risk Prediction',
  '/medications': 'Medication Decision Support',
  '/medication-intelligence': 'Global Regulatory Catalog (Research)',
  '/xai': 'Explainable AI',
  '/decision-support': 'Integrated Decision Support',
  '/rag': 'Knowledge Assistant',
  '/history': 'Assessment History',
  '/models': 'Model Information',
  '/about': 'About Us',
  '/profile': 'My Profile',
  '/security': 'Security & Session Controls',
  '/admin/users': 'User Management',
};

const ROLE_METADATA = {
  admin: {
    label: 'Admin',
    hint: 'Full System & User Access',
    badgeClass: 'border-indigo-400/40 bg-indigo-500/25 text-indigo-100',
    headerClass: 'border-indigo-200 bg-indigo-50 text-[#4f46e5]',
  },
  clinician: {
    label: 'Clinician',
    hint: 'Patient Care & EHR Write',
    badgeClass: 'border-teal-400/40 bg-teal-500/25 text-teal-200',
    headerClass: 'border-teal-200 bg-teal-50 text-teal-800',
  },
  researcher: {
    label: 'Researcher',
    hint: 'Read-Only EHR & Analysis',
    badgeClass: 'border-sky-400/40 bg-sky-500/20 text-sky-100',
    headerClass: 'border-slate-200 bg-slate-100 text-slate-700',
  },
};

export function Layout() {
  const { user, logout, hasRole } = useAuth();
  const { clearClinicalSession } = useClinicalSession();
  const navigate = useNavigate();
  const location = useLocation();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const profileMenuRef = useRef(null);

  useEffect(() => {
    const handleClickOutside = (event) => {
      if (profileMenuRef.current && !profileMenuRef.current.contains(event.target)) {
        setProfileMenuOpen(false);
      }
    };
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        setProfileMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  const handleLogout = () => {
    setProfileMenuOpen(false);
    clearClinicalSession();
    logout();
    navigate('/login');
  };

  const handleNavigateProfile = (path) => {
    setProfileMenuOpen(false);
    navigate(path);
  };

  const pageTitle = ROUTE_TITLES[location.pathname] || 'Clinical Decision Support';
  const roleInfo = ROLE_METADATA[user?.role] || ROLE_METADATA.researcher;
  const displayName = user?.full_name || user?.username || 'Signed-in User';
  const initials = displayName
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() || '')
    .join('') || 'MC';

  return (
    <div
      data-testid="app-shell-layout"
      className="flex h-screen overflow-hidden bg-[#f6f8fc] text-slate-900"
    >
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-slate-950/60 backdrop-blur-xs lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Fixed Dark Navy Enterprise Sidebar */}
      <aside
        aria-label="Primary navigation"
        className={`fixed inset-y-0 left-0 z-30 flex h-full w-72 shrink-0 flex-col border-r border-indigo-950 bg-[#172554] text-slate-100 shadow-xl transition-transform duration-150 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex shrink-0 items-center justify-between border-b border-white/10 px-5 py-4.5">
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

        <div className="shrink-0 border-t border-white/10 p-4">
          <div className="rounded-xl border border-white/10 bg-white/5 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <p className="truncate text-sm font-semibold text-white">{displayName}</p>
              <span className="h-2 w-2 shrink-0 rounded-full bg-teal-400" title="Active Session" />
            </div>
            <p className="mt-0.5 text-[11px] text-indigo-200/80">{roleInfo.hint}</p>
            <div className="mt-2.5 flex items-center justify-between gap-2">
              <span
                className={`inline-flex rounded-full border px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ${roleInfo.badgeClass}`}
              >
                {user?.role || 'researcher'}
              </span>
              <span className="text-[11px] text-indigo-200/75">Session Active</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Independently Scrollable Main Content Area */}
      <div
        data-testid="main-scroll-container"
        className="flex min-w-0 flex-1 flex-col overflow-x-hidden overflow-y-auto"
      >
        <header className="sticky top-0 z-10 flex shrink-0 items-center justify-between border-b border-slate-200/80 bg-white/95 px-4 py-3.5 backdrop-blur sm:px-7">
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
                Patient Risk Assessment &amp; Medication Safety Workspace
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={`hidden items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold uppercase sm:inline-flex ${roleInfo.headerClass}`}
            >
              {roleInfo.label}
            </span>
            <span className="hidden items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800 md:inline-flex">
              <span className="h-1.5 w-1.5 rounded-full bg-teal-600" />
              Research Prototype
            </span>

            {/* Top-Right Profile Dropdown */}
            <div className="relative" ref={profileMenuRef}>
              <button
                type="button"
                onClick={() => setProfileMenuOpen((prev) => !prev)}
                aria-label="Open profile menu"
                aria-haspopup="menu"
                aria-expanded={profileMenuOpen}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-left text-xs font-semibold text-slate-700 shadow-xs transition hover:border-indigo-300 hover:bg-slate-50 focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
              >
                <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#172554] text-[11px] font-bold text-white">
                  {initials}
                </span>
                <span className="hidden max-w-[130px] truncate text-slate-800 sm:inline">
                  {displayName}
                </span>
                <ChevronDown
                  className={`h-3.5 w-3.5 text-slate-500 transition-transform ${
                    profileMenuOpen ? 'rotate-180' : ''
                  }`}
                  aria-hidden="true"
                />
              </button>

              {profileMenuOpen && (
                <div
                  role="menu"
                  aria-label="Profile options"
                  className="absolute right-0 mt-2 w-60 origin-top-right rounded-2xl border border-slate-200/90 bg-white p-1.5 shadow-lg ring-1 ring-slate-950/5"
                >
                  <div className="border-b border-slate-100 px-3 py-2.5">
                    <p className="truncate text-xs font-bold text-slate-900">{displayName}</p>
                    <p className="truncate font-mono text-[11px] text-slate-500">
                      @{user?.username || 'user'}
                    </p>
                    <p className="mt-1 text-[10px] font-semibold uppercase tracking-wide text-[#4f46e5]">
                      {roleInfo.label} &bull; {roleInfo.hint}
                    </p>
                  </div>

                  <div className="py-1">
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => handleNavigateProfile('/profile')}
                      className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:bg-indigo-50/70 hover:text-[#4f46e5]"
                    >
                      <User className="h-4 w-4 shrink-0" aria-hidden="true" />
                      My Profile
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => handleNavigateProfile('/security')}
                      className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:bg-indigo-50/70 hover:text-[#4f46e5]"
                    >
                      <Lock className="h-4 w-4 shrink-0" aria-hidden="true" />
                      Security
                    </button>
                  </div>

                  <div className="border-t border-slate-100 pt-1">
                    <button
                      type="button"
                      role="menuitem"
                      onClick={handleLogout}
                      className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-xs font-semibold text-rose-700 transition hover:bg-rose-50"
                    >
                      <LogOut className="h-4 w-4 shrink-0" aria-hidden="true" />
                      Logout
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 space-y-5 px-4 py-6 sm:px-7">
          <DisclaimerBanner compact />
          <div className="rounded-2xl border border-slate-200/80 bg-white/95 p-5 shadow-sm sm:p-6">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}

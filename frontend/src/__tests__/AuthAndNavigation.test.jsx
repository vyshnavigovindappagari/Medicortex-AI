import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';
import { apiClient, setStoredSession } from '../api/client';
import { AuthProvider } from '../context/AuthContext';
import { ClinicalSessionProvider } from '../context/ClinicalSessionContext';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual('../api/client');
  return {
    ...actual,
    apiClient: {
      get: vi.fn(),
      post: vi.fn(),
      patch: vi.fn(),
      interceptors: {
        request: { use: vi.fn() },
        response: { use: vi.fn() },
      },
    },
  };
});

function renderAt(initialEntries = ['/']) {
  return render(
    <AuthProvider>
      <ClinicalSessionProvider>
        <MemoryRouter initialEntries={initialEntries}>
          <AppRoutes />
        </MemoryRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

function mockDashboardGets() {
  apiClient.get.mockImplementation((url) => {
    if (url === '/api/v1/auth/me') {
      return Promise.resolve({
        data: {
          user_id: 2,
          username: 'clin_user',
          full_name: 'Dr. Clinician',
          role: 'clinician',
          is_active: true,
        },
      });
    }
    if (url === '/api/v1/health') {
      return Promise.resolve({
        data: {
          status: 'ok',
          database: { connected: true, schemas: { ehr: true, safety: true } },
        },
      });
    }
    if (url === '/api/v1/decision-support/models/status') {
      return Promise.resolve({
        data: {
          is_synthetic: true,
          branch_a: {
            mortality: { checkpoints_present: true, feature_count: 93, genuine_bio_clinicalbert: true },
            readmission_30d: { checkpoints_present: true, feature_count: 93, genuine_bio_clinicalbert: true },
          },
          branch_b: { checkpoint_present: true },
        },
      });
    }
    if (url === '/api/v1/patients') {
      return Promise.resolve({ data: { items: [], total: 12, limit: 1, offset: 0 } });
    }
    if (url.startsWith('/api/v1/safety/')) {
      return Promise.resolve({ data: { items: [], total: 6 } });
    }
    if (url === '/api/v1/users') {
      return Promise.resolve({
        data: {
          items: [
            {
              user_id: 1,
              username: 'admin1',
              full_name: 'Admin User',
              role: 'admin',
              is_active: true,
            },
          ],
          total: 1,
        },
      });
    }
    return Promise.resolve({ data: {} });
  });
}

describe('Authentication, Protected Routes, RBAC & Responsive Layout', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
  });

  it('redirects unauthenticated requests on protected routes to LoginPage', async () => {
    renderAt(['/risk']);
    expect(await screen.findByText(/Sign in to Workspace/i)).toBeInTheDocument();
  });

  it('logs in via /api/v1/auth/login and lands on Dashboard with real backend telemetry', async () => {
    const user = userEvent.setup();
    apiClient.post.mockResolvedValueOnce({
      data: {
        access_token: 'jwt-token-sample',
        token_type: 'bearer',
        expires_in: 3600,
        user: {
          user_id: 5,
          username: 'researcher1',
          full_name: 'Ada Researcher',
          role: 'researcher',
          is_active: true,
        },
      },
    });
    mockDashboardGets();

    renderAt(['/login']);
    await user.type(screen.getByLabelText(/Username or Email/i), 'researcher1');
    await user.type(screen.getByLabelText(/Password/i), 'StrongPass123');
    await user.click(screen.getByRole('button', { name: /Sign In/i }));

    expect(
      await screen.findByText(/Clinical Decision Support Overview/i)
    ).toBeInTheDocument();
    expect(await screen.findByText(/12 stored DB patient records/i)).toBeInTheDocument();
    // Non-admin user must NOT see Admin Users & RBAC link
    expect(screen.queryByText(/Users & RBAC/i)).not.toBeInTheDocument();
  });

  it('displays API authentication error on invalid login', async () => {
    const user = userEvent.setup();
    apiClient.post.mockRejectedValueOnce({
      response: { data: { detail: 'Incorrect username or password.' } },
    });

    renderAt(['/login']);
    await user.type(screen.getByLabelText(/Username or Email/i), 'baduser');
    await user.type(screen.getByLabelText(/Password/i), 'wrongpass');
    await user.click(screen.getByRole('button', { name: /Sign In/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent(/Incorrect username or password/i);
  });

  it('supports public registration displaying Researcher role notice', async () => {
    const user = userEvent.setup();
    apiClient.post.mockResolvedValueOnce({
      data: {
        user_id: 9,
        username: 'new_researcher',
        email: 'new@hospital.example',
        full_name: 'New Researcher',
        role: 'researcher',
        is_active: true,
      },
    });

    renderAt(['/register']);
    await user.type(screen.getByLabelText(/Full Name/i), 'New Researcher');
    await user.type(screen.getByLabelText(/^Username$/i), 'new_researcher');
    await user.type(screen.getByLabelText(/^Email$/i), 'new@hospital.example');
    await user.type(screen.getByLabelText(/Password/i), 'ValidPass123!');
    await user.click(screen.getByRole('button', { name: /Register Researcher Account/i }));

    expect(await screen.findByText(/created with role/i)).toHaveTextContent(/researcher/i);
  });

  it('blocks non-admin access to /admin/users while allowing admin role and responsive sidebar toggle', async () => {
    const user = userEvent.setup();
    setStoredSession('tok', {
      user_id: 2,
      username: 'clin_user',
      full_name: 'Dr. Clinician',
      role: 'clinician',
      is_active: true,
    });
    mockDashboardGets();

    const { unmount } = renderAt(['/admin/users']);
    expect(await screen.findByText(/Access Restricted/i)).toBeInTheDocument();
    unmount();

    // Now test Admin access + mobile responsive drawer button + Logout
    setStoredSession('admin-tok', {
      user_id: 1,
      username: 'admin1',
      full_name: 'Admin User',
      role: 'admin',
      is_active: true,
    });
    apiClient.get.mockImplementation((url) => {
      if (url === '/api/v1/auth/me') {
        return Promise.resolve({
          data: {
            user_id: 1,
            username: 'admin1',
            full_name: 'Admin User',
            role: 'admin',
            is_active: true,
          },
        });
      }
      if (url === '/api/v1/users') {
        return Promise.resolve({
          data: {
            items: [
              { user_id: 1, username: 'admin1', full_name: 'Admin User', role: 'admin', is_active: true },
            ],
            total: 1,
          },
        });
      }
      return Promise.resolve({ data: {} });
    });

    renderAt(['/admin/users']);
    expect(await screen.findByText(/Users & RBAC Administration/i)).toBeInTheDocument();
    expect(screen.getByText(/Users & RBAC$/i)).toBeInTheDocument();

    const openBtn = screen.getByRole('button', { name: /Open navigation menu/i });
    await user.click(openBtn);
    expect(screen.getByRole('button', { name: /Close navigation menu/i })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Logout/i }));
    expect(await screen.findByText(/Sign in to Workspace/i)).toBeInTheDocument();
  });
});

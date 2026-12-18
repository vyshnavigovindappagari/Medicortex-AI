import { fireEvent, render, screen, within } from '@testing-library/react';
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

function renderAuthenticatedAt(path = '/', role = 'clinician') {
  const userObj = {
    user_id: role === 'admin' ? 1 : role === 'clinician' ? 2 : 3,
    username: `${role}_user`,
    full_name: `Dr. ${role}`,
    role,
    is_active: true,
  };
  setStoredSession('valid-jwt', userObj);

  apiClient.get.mockImplementation((url) => {
    if (url === '/api/v1/auth/me') {
      return Promise.resolve({ data: userObj });
    }
    return Promise.resolve({ data: { items: [], total: 0 } });
  });

  return render(
    <AuthProvider>
      <ClinicalSessionProvider>
        <MemoryRouter initialEntries={[path]}>
          <AppRoutes />
        </MemoryRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

describe('About Us Page, Photographs, Navigation & Fallback Verification', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
  });

  it('navigates to /about, renders finalized Design 1 with verified photographs & graceful image error fallbacks', async () => {
    const user = userEvent.setup();
    const consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    renderAuthenticatedAt('/patients', 'clinician');

    const aboutLink = await screen.findByRole('link', { name: /^About Us$/i });
    expect(screen.queryByRole('link', { name: /About Design Previews/i })).not.toBeInTheDocument();
    await user.click(aboutLink);

    expect(
      await screen.findByRole('heading', {
        name: /MediCortex AI: An Intelligent Clinical Decision Support and Personalized Healthcare Recommendation Platform/i,
      })
    ).toBeInTheDocument();

    // Ensure previous title is never displayed
    expect(
      screen.queryByText(/A Multimodal and Explainable Framework for Patient-Centric/i)
    ).not.toBeInTheDocument();

    // Research disclaimer and clinician-review phrase
    expect(
      screen.getAllByText(/Medication Candidates \(For Clinician Review\)/i).length
    ).toBeGreaterThanOrEqual(1);

    // Technologies & AI models
    for (const tech of [
      'React',
      'Vite',
      'Tailwind CSS',
      'Python',
      'FastAPI',
      'SQLAlchemy',
      'PostgreSQL',
      'LightGBM',
      'Bio_ClinicalBERT',
      'Multi-Layer Perceptron (MLP)',
      'GraphSAGE',
      'Bayesian Personalized Ranking (BPR)',
      'SHAP',
      'Integrated Gradients',
      'GNNExplainer',
    ]) {
      expect(screen.getAllByText(tech).length).toBeGreaterThanOrEqual(1);
    }

    // Verified photographs present with accessible alt text
    const heroImg = screen.getByAltText(/geometric neural-network and clinical decision support/i);
    const overviewImg = screen.getByAltText(/clinical informatics workspace graphic/i);
    const supervisorImg = screen.getByAltText(/Portrait photograph of Project Supervisor C\.V\. Lakshmi Narayana/i);
    const logoImg = screen.getByAltText(
      /Official logo of Annamacharya Institute of Technology and Sciences, Rajampet/i
    );
    expect(heroImg).toBeInTheDocument();
    expect(overviewImg).toBeInTheDocument();
    expect(supervisorImg).toBeInTheDocument();
    expect(logoImg).toBeInTheDocument();

    // Fixed viewport layout shell & independent content scroll container
    expect(screen.getByTestId('app-shell-layout')).toHaveClass('h-screen', 'overflow-hidden');
    expect(screen.getByTestId('main-scroll-container')).toHaveClass(
      'overflow-y-auto',
      'overflow-x-hidden'
    );

    const supervisorCard = screen.getByTestId('supervisor-card');
    expect(supervisorCard).toHaveClass('bg-white', 'border-slate-200', 'rounded-2xl');
    expect(within(supervisorCard).getByText(/Faculty Mentor/i)).toHaveClass('text-teal-700');

    const supervisorFrame = screen.getByTestId('supervisor-photo-frame');
    expect(supervisorFrame).toHaveClass('w-[210px]', 'aspect-[1076/965]', 'rounded-xl');
    expect(supervisorFrame).not.toHaveClass('border-2');

    // Compact 4-column desktop grid & fixed compact photo height without floating CSE (AI) overlay badges
    expect(screen.getByTestId('team-members-grid')).toHaveClass(
      'sm:grid-cols-2',
      'lg:grid-cols-4'
    );
    const teamPhotoFrames = screen.getAllByTestId('team-photo-frame');
    expect(teamPhotoFrames).toHaveLength(4);
    for (const frame of teamPhotoFrames) {
      expect(frame).toHaveClass('h-[170px]');
      expect(within(frame).queryByText(/CSE \(AI\)/i)).not.toBeInTheDocument();
    }

    // All 4 team member cards & photos
    const teamMembers = [
      { name: 'Vyshnavi Govindappa Gari', roll: '23701A31B9', initials: 'VG' },
      { name: 'Sai Kalyan Paramathmuni', roll: '23701A3183', initials: 'SP' },
      { name: 'Prashanthi Chinta', roll: '23701A3168', initials: 'PC' },
      { name: 'Srinivasa Harsha Vardhan Barigela', roll: '23701A3194', initials: 'SB' },
    ];
    for (const m of teamMembers) {
      expect(screen.getAllByText(m.name).length).toBeGreaterThanOrEqual(2);
      expect(screen.getByText(`Roll No: ${m.roll}`)).toBeInTheDocument();
      expect(screen.getByAltText(new RegExp(`Portrait photograph of team member ${m.name}`, 'i'))).toBeInTheDocument();
    }
    expect(screen.getAllByText('Branch: CSE (AI)')).toHaveLength(4);

    // Graceful fallback when a portrait fails to load
    fireEvent.error(supervisorImg);
    expect(await screen.findByText('LN')).toBeInTheDocument();
    const firstMemberImg = screen.getByAltText(/Portrait photograph of team member Vyshnavi Govindappa Gari/i);
    fireEvent.error(firstMemberImg);
    expect(await screen.findByText('VG')).toBeInTheDocument();

    // Supervisor & institution details
    expect(screen.getAllByText('C.V. Lakshmi Narayana').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Associate Professor')).toBeInTheDocument();
    expect(
      screen.getAllByText(/Artificial Intelligence and Machine Learning \(AI & ML\)/i)
    ).toHaveLength(1);
    expect(
      screen.getAllByText(/Computer Science and Engineering \(Artificial Intelligence\)/i)
    ).toHaveLength(2);
    expect(
      screen.getAllByText('Annamacharya Institute of Technology and Sciences, Rajampet').length
    ).toBeGreaterThanOrEqual(2);
    expect(screen.queryByText(/Research Prototype Disclaimer/i)).not.toBeInTheDocument();

    const footer = screen.getByRole('contentinfo');
    expect(within(footer).getByText('MediCortex AI')).toBeInTheDocument();
    expect(
      within(footer).getByText('Annamacharya Institute of Technology and Sciences, Rajampet')
    ).toBeInTheDocument();
    expect(
      within(footer).getByText(
        /Department: Computer Science and Engineering \(Artificial Intelligence\)/i
      )
    ).toBeInTheDocument();
    expect(within(footer).getByText('© 2026 MediCortex AI. Academic Project. All Rights Reserved.')).toBeInTheDocument();
    expect(
      within(footer).getByText(
        /Research prototype for academic purposes\. Clinical decisions must remain under qualified healthcare professional supervision\./i
      )
    ).toBeInTheDocument();
    expect(within(footer).queryAllByRole('link')).toHaveLength(0);

    expect(consoleErrorSpy).not.toHaveBeenCalled();
    consoleErrorSpy.mockRestore();
  });

  it('redirects legacy /about-designs path cleanly to the finalized /about page', async () => {
    const consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    renderAuthenticatedAt('/about-designs', 'clinician');

    expect(await screen.findByTestId('about-design-institute')).toBeInTheDocument();
    expect(screen.queryByText(/Supervisor Design Comparison Showcase/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /About Design Previews/i })).not.toBeInTheDocument();

    expect(consoleErrorSpy).not.toHaveBeenCalled();
    consoleErrorSpy.mockRestore();
  });
});

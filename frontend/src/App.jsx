import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ProtectedRoute } from './components/ProtectedRoute';
import { AuthProvider } from './context/AuthContext';
import { ClinicalSessionProvider } from './context/ClinicalSessionContext';
import { AboutUsPage } from './pages/AboutUsPage';
import { AdminUsersPage } from './pages/AdminUsersPage';
import { DashboardPage } from './pages/DashboardPage';
import { ExplainabilityPage } from './pages/ExplainabilityPage';
import { LoginPage } from './pages/LoginPage';
import { MedicationIntelligencePage } from './pages/MedicationIntelligencePage';
import { MedicationSafetyPage } from './pages/MedicationSafetyPage';
import { ModelInfoPage } from './pages/ModelInfoPage';
import { PatientAssessmentPage } from './pages/PatientAssessmentPage';
import { PatientsPage } from './pages/PatientsPage';
import { PredictionHistoryPage } from './pages/PredictionHistoryPage';
import { ProfileSettingsPage } from './pages/ProfileSettingsPage';
import { RagAssistantPage } from './pages/RagAssistantPage';
import { RegisterPage } from './pages/RegisterPage';
import { RiskPredictionPage } from './pages/RiskPredictionPage';
import { UnifiedCdssPage } from './pages/UnifiedCdssPage';

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />

      <Route
        path="/"
        element={
          <ProtectedRoute>
            <Layout />
          </ProtectedRoute>
        }
      >
        <Route index element={<DashboardPage />} />
        <Route path="patients" element={<PatientsPage />} />
        <Route path="assessment" element={<PatientAssessmentPage />} />
        <Route path="risk" element={<RiskPredictionPage />} />
        <Route path="medications" element={<MedicationSafetyPage />} />
        <Route path="medication-intelligence" element={<MedicationIntelligencePage />} />
        <Route path="medication-review" element={<Navigate to="/medications" replace />} />
        <Route path="medication-decision-support" element={<Navigate to="/medications" replace />} />
        <Route path="xai" element={<ExplainabilityPage />} />
        <Route path="ai-insights" element={<Navigate to="/xai" replace />} />
        <Route path="explainability" element={<Navigate to="/xai" replace />} />
        <Route path="decision-support" element={<UnifiedCdssPage />} />
        <Route path="rag" element={<RagAssistantPage />} />
        <Route path="history" element={<PredictionHistoryPage />} />
        <Route path="models" element={<ModelInfoPage />} />
        <Route path="about" element={<AboutUsPage />} />
        <Route path="about-designs" element={<Navigate to="/about" replace />} />
        <Route path="profile" element={<ProfileSettingsPage defaultTab="profile" />} />
        <Route path="security" element={<ProfileSettingsPage defaultTab="security" />} />
        <Route
          path="admin/users"
          element={
            <ProtectedRoute allowedRoles={['admin']}>
              <AdminUsersPage />
            </ProtectedRoute>
          }
        />
      </Route>

      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <ClinicalSessionProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </ClinicalSessionProvider>
    </AuthProvider>
  );
}

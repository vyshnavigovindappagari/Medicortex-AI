import { apiClient } from './client';

export const healthService = {
  async checkHealth() {
    try {
      const { data } = await apiClient.get('/api/v1/health');
      return data;
    } catch (err) {
      if (err?.response?.status === 503 && err?.response?.data?.database) {
        return err.response.data;
      }
      throw err;
    }
  },
};

export const authService = {
  async login({ username, password }) {
    const { data } = await apiClient.post('/api/v1/auth/login', {
      username,
      password,
    });
    return data;
  },

  async register({ username, email, full_name, password }) {
    const { data } = await apiClient.post('/api/v1/auth/register', {
      username,
      email,
      full_name,
      password,
    });
    return data;
  },

  async getMe() {
    const { data } = await apiClient.get('/api/v1/auth/me');
    return data;
  },
};

export const ehrSummaryService = {
  async getPatientsSummary(limit = 10, offset = 0) {
    const { data } = await apiClient.get('/api/v1/patients', {
      params: { limit, offset },
    });
    return data;
  },

  async getSafetySummary() {
    const [ingredients, ddiRules, contraindications] = await Promise.all([
      apiClient.get('/api/v1/safety/ingredients', { params: { limit: 50, offset: 0 } }),
      apiClient.get('/api/v1/safety/ddi-rules', { params: { limit: 10, offset: 0 } }),
      apiClient.get('/api/v1/safety/contraindications', { params: { limit: 10, offset: 0 } }),
    ]);
    return {
      ingredients: ingredients.data,
      ddiRules: ddiRules.data,
      contraindications: contraindications.data,
    };
  },

  async getSafetyStatus() {
    const { data } = await apiClient.get('/api/v1/safety/status');
    return data;
  },
};

export const usersService = {
  async listUsers({ limit = 50, offset = 0, role = null, is_active = null } = {}) {
    const params = { limit, offset };
    if (role) params.role = role;
    if (is_active !== null && is_active !== undefined && is_active !== '') {
      params.is_active = is_active;
    }
    const { data } = await apiClient.get('/api/v1/users', { params });
    return data;
  },

  async createUser(payload) {
    const { data } = await apiClient.post('/api/v1/users', payload);
    return data;
  },

  async updateUser(userId, payload) {
    const { data } = await apiClient.patch(`/api/v1/users/${userId}`, payload);
    return data;
  },
};

export const clinicalInputService = {
  async validate(patientPayload) {
    const { data } = await apiClient.post('/api/v1/clinical-inputs/validate', patientPayload);
    return data;
  },
};

export const riskService = {
  async predict({ task = 'both', include_clinical_note = true, patient }) {
    const { data } = await apiClient.post('/api/v1/risk/predict', {
      task,
      include_clinical_note,
      patient,
    });
    return data;
  },

  async predictMortality(patient) {
    const { data } = await apiClient.post('/api/v1/risk/mortality', patient);
    return data;
  },

  async predictReadmission(patient) {
    const { data } = await apiClient.post('/api/v1/risk/readmission', patient);
    return data;
  },
};

export const medicationCdssService = {
  async recommend({ patient, top_k = 5, rule_source_mode = 'auto' }) {
    const { data } = await apiClient.post('/api/v1/cdss/medications/recommend', {
      patient,
      top_k,
      rule_source_mode,
    });
    return data;
  },

  async screenSafety({ candidate_ingredient_ids, patient, rule_source_mode = 'auto' }) {
    const { data } = await apiClient.post('/api/v1/cdss/safety/screen', {
      candidate_ingredient_ids,
      patient,
      rule_source_mode,
    });
    return data;
  },
};

export const xaiService = {
  async explainShap({ task = 'mortality', top_k_features = 10, patient }) {
    const { data } = await apiClient.post('/api/v1/xai/shap', {
      task,
      top_k_features,
      patient,
    });
    return data;
  },

  async explainIntegratedGradients({ task = 'mortality', n_steps = 8, top_k_tokens = 15, patient }) {
    const { data } = await apiClient.post('/api/v1/xai/integrated-gradients', {
      task,
      n_steps,
      top_k_tokens,
      patient,
    });
    return data;
  },

  async explainGnn({
    target_ingredient_id,
    epochs = 25,
    top_k_edges = 8,
    rule_source_mode = 'auto',
    patient,
  }) {
    const { data } = await apiClient.post('/api/v1/xai/gnn-explainer', {
      target_ingredient_id,
      epochs,
      top_k_edges,
      rule_source_mode,
      patient,
    });
    return data;
  },

  async explainUnified({
    risk_task = 'both',
    top_k_medications = 5,
    shap_top_k = 10,
    ig_n_steps = 8,
    gnn_epochs = 25,
    rule_source_mode = 'auto',
    patient,
  }) {
    const { data } = await apiClient.post('/api/v1/xai/unified', {
      risk_task,
      top_k_medications,
      shap_top_k,
      ig_n_steps,
      gnn_epochs,
      rule_source_mode,
      patient,
    });
    return data;
  },
};

export const decisionSupportService = {
  async getModelsStatus() {
    const { data } = await apiClient.get('/api/v1/decision-support/models/status');
    return data;
  },

  async assess({
    risk_task = 'both',
    top_k_medications = 5,
    shap_top_k = 10,
    ig_n_steps = 8,
    gnn_epochs = 25,
    rule_source_mode = 'auto',
    patient,
  }) {
    const { data } = await apiClient.post('/api/v1/decision-support/assess', {
      risk_task,
      top_k_medications,
      shap_top_k,
      ig_n_steps,
      gnn_epochs,
      rule_source_mode,
      patient,
    });
    return data;
  },

  async listReviews({ patient_identifier = null, assessment_identifier = null } = {}) {
    const params = {};
    if (patient_identifier) params.patient_identifier = patient_identifier;
    if (assessment_identifier) params.assessment_identifier = assessment_identifier;
    const { data } = await apiClient.get('/api/v1/decision-support/reviews', { params });
    return data;
  },

  async getReviewByAssessment(assessmentIdentifier, patientIdentifier = null) {
    const params = patientIdentifier ? { patient_identifier: patientIdentifier } : {};
    const { data } = await apiClient.get(
      `/api/v1/decision-support/reviews/by-assessment/${encodeURIComponent(assessmentIdentifier)}`,
      { params }
    );
    return data;
  },

  async createReview(payload) {
    const { data } = await apiClient.post('/api/v1/decision-support/reviews', payload);
    return data;
  },

  async updateReview(reviewId, payload) {
    const { data } = await apiClient.patch(`/api/v1/decision-support/reviews/${reviewId}`, payload);
    return data;
  },
};

export const patientsCrudService = {
  async listPatients({ limit = 20, offset = 0 } = {}) {
    const { data } = await apiClient.get('/api/v1/patients', { params: { limit, offset } });
    return data;
  },

  async getPatient(subjectId) {
    const { data } = await apiClient.get(`/api/v1/patients/${subjectId}`);
    return data;
  },

  async getClinicalContext(subjectId, hadmId = null) {
    const params = hadmId ? { hadm_id: hadmId } : undefined;
    const { data } = await apiClient.get(`/api/v1/patients/${subjectId}/clinical-context`, {
      params,
    });
    return data;
  },

  async createPatient({ gender, dob, dod = null, split_group = null }) {
    const payload = { gender, dob };
    if (dod) payload.dod = dod;
    if (split_group) payload.split_group = split_group;
    const { data } = await apiClient.post('/api/v1/patients', payload);
    return data;
  },
};

export const predictionHistoryService = {
  async listHistory(limit = 30) {
    const { data } = await apiClient.get('/api/v1/predictions/history', { params: { limit } });
    return data;
  },

  async getRecord(recordId) {
    const { data } = await apiClient.get(`/api/v1/predictions/history/${recordId}`);
    return data;
  },
};

export const modelsMetadataService = {
  async getMetadata() {
    const { data } = await apiClient.get('/api/v1/models/metadata');
    return data;
  },
};

export const ragService = {
  async listSources() {
    const { data } = await apiClient.get('/api/v1/rag/sources');
    return data;
  },

  async query({ question, top_k = 4, category = null }) {
    const payload = { question, top_k };
    if (category) payload.category = category;
    const { data } = await apiClient.post('/api/v1/rag/query', payload);
    return data;
  },
};

export const medicationIntelligenceService = {
  async listCandidates({
    patient_reference = 'session-patient-1',
    candidate_category = null,
    jurisdiction = null,
    safety_category = null,
  } = {}) {
    const params = { patient_reference };
    if (candidate_category) params.candidate_category = candidate_category;
    if (jurisdiction) params.jurisdiction = jurisdiction;
    if (safety_category) params.safety_category = safety_category;
    const { data } = await apiClient.get('/api/v1/medication-intelligence/candidates', { params });
    return data;
  },

  async evaluateForPatient({
    patient,
    patient_reference = 'session-patient-1',
    candidate_category = null,
    jurisdiction = null,
    safety_category = null,
  }) {
    const params = { patient_reference };
    if (candidate_category) params.candidate_category = candidate_category;
    if (jurisdiction) params.jurisdiction = jurisdiction;
    if (safety_category) params.safety_category = safety_category;
    const { data } = await apiClient.post(
      '/api/v1/medication-intelligence/candidates/evaluate',
      patient,
      { params }
    );
    return data;
  },

  async getCandidateDetail(candidateId, patientReference = 'session-patient-1') {
    const { data } = await apiClient.get(
      `/api/v1/medication-intelligence/candidates/${candidateId}`,
      { params: { patient_reference: patientReference } }
    );
    return data;
  },

  async getSourcesStatus() {
    const { data } = await apiClient.get('/api/v1/medication-intelligence/sources/status');
    return data;
  },

  async syncSources({ fda_limit = 8, include_fda = true, include_cdsco = true } = {}) {
    const { data } = await apiClient.post('/api/v1/medication-intelligence/sources/sync', {
      fda_limit,
      include_fda,
      include_cdsco,
    });
    return data;
  },
};

export const medicationReviewDecisionService = {
  async submitDecision(candidateId, payload) {
    const { data } = await apiClient.post(
      `/api/v1/medication-reviews/${candidateId}/decision`,
      payload
    );
    return data;
  },

  async listHistory({
    patient_reference = null,
    clinician_id = null,
    decision_status = null,
    candidate_id = null,
    date_from = null,
    date_to = null,
    limit = 50,
    offset = 0,
  } = {}) {
    const params = { limit, offset };
    if (patient_reference) params.patient_reference = patient_reference;
    if (clinician_id) params.clinician_id = clinician_id;
    if (decision_status) params.decision_status = decision_status;
    if (candidate_id) params.candidate_id = candidate_id;
    if (date_from) params.date_from = date_from;
    if (date_to) params.date_to = date_to;
    const { data } = await apiClient.get('/api/v1/medication-reviews/history', { params });
    return data;
  },
};

export const patientMedicationSupportService = {
  async createAssessment(payload) {
    const { data } = await apiClient.post('/api/v1/patient-medication-support/assessments', payload);
    return data;
  },

  async getAssessment(assessmentId, { patient_key, subject_id = null }) {
    const params = { patient_key };
    if (subject_id !== null && subject_id !== undefined) params.subject_id = subject_id;
    const { data } = await apiClient.get(
      `/api/v1/patient-medication-support/assessments/${assessmentId}`,
      { params }
    );
    return data;
  },

  async listAssessments(patientKey, { subject_id = null, limit = 15 } = {}) {
    const params = { limit };
    if (subject_id !== null && subject_id !== undefined) params.subject_id = subject_id;
    const { data } = await apiClient.get(
      `/api/v1/patient-medication-support/patients/${encodeURIComponent(patientKey)}/assessments`,
      { params }
    );
    return data;
  },

  async submitDecision(patientCandidateId, payload) {
    const { data } = await apiClient.post(
      `/api/v1/patient-medication-support/candidates/${patientCandidateId}/decision`,
      payload
    );
    return data;
  },
};

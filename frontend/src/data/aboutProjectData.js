import collegeLogoImg from '../assets/about/college_logo.png';
import harshaImg from '../assets/about/harsha.jpeg';
import heroClinicalAiImg from '../assets/about/hero_clinical_ai.jpg';
import overviewResearchImg from '../assets/about/overview_research_visual.jpg';
import prashanthiImg from '../assets/about/prashnathi.png';
import saiKalyanImg from '../assets/about/sai_kalyan.jpeg';
import supervisorImg from '../assets/about/supervisor.jpeg';
import vyshnaviImg from '../assets/about/vyshnavi.png';

export const OFFICIAL_PROJECT_TITLE =
  'MediCortex AI: An Intelligent Clinical Decision Support and Personalized Healthcare Recommendation Platform';

export const PROJECT_INTRODUCTION = {
  lead:
    'MediCortex AI is an AI-powered clinical decision support research prototype designed to assist healthcare professionals through multimodal clinical risk assessment, explainable AI, and personalized medication decision support.',
  detail:
    'The platform integrates structured electronic health record information, clinical text representations, machine learning, and knowledge graph techniques using synthetic development fixtures rather than real MIMIC-IV patient records. MediCortex AI is an academic research prototype—it is not clinically validated and never performs autonomous diagnosis or autonomous prescribing.',
};

export const CAPABILITIES = [
  {
    key: 'mortality',
    title: 'In-hospital mortality risk assessment',
    detail: 'Structured clinical measurements and clinical text signals evaluated over a 24-hour index window.',
  },
  {
    key: 'readmission',
    title: '30-day hospital readmission risk assessment',
    detail: 'Calibrated post-discharge readmission risk estimation from pre-discharge patient context.',
  },
  {
    key: 'xai',
    title: 'Explainable clinical risk predictions',
    detail: 'Feature-level, token-level, and graph-level attributions highlighting key risk and ranking factors.',
  },
  {
    key: 'ranking',
    title: 'Knowledge-graph-based medication candidate ranking',
    detail: 'Generates patient-scoped Medication Candidates (For Clinician Review) using graph signals.',
  },
  {
    key: 'safety',
    title: 'Medication safety screening and regulatory evidence review',
    detail: 'Deterministic interaction, contraindication, allergy status, and official FDA/CDSCO provenance checks.',
  },
  {
    key: 'clinician_loop',
    title: 'Clinician-in-the-loop medication review and decision support',
    detail: 'Append-only clinician approval, rejection, and information-request decision records.',
  },
];

export const RESEARCH_OBJECTIVES = [
  {
    number: '01',
    title: 'Support patient-centric clinical risk assessment',
    detail: 'Evaluate individual patient context consistently across mortality and 30-day readmission endpoints.',
  },
  {
    number: '02',
    title: 'Integrate structured and unstructured clinical information',
    detail: 'Combine vital signs, laboratory values, pre-index diagnoses, medications, and clinical notes.',
  },
  {
    number: '03',
    title: 'Provide interpretable and explainable AI outputs',
    detail: 'Present calibrated probabilities paired with transparent model-specific attributions.',
  },
  {
    number: '04',
    title: 'Generate relevant medication candidates for clinician review',
    detail: 'Deliver Medication Candidates (For Clinician Review) strictly scoped to each patient assessment.',
  },
  {
    number: '05',
    title: 'Incorporate medication safety and regulatory evidence',
    detail: 'Pair deterministic safety screening with verifiable regulatory approval evidence.',
  },
  {
    number: '06',
    title: 'Support clinician decision-making through an integrated platform',
    detail: 'Unify risk prediction, safety screening, explainability, and clinician decision audits.',
  },
];

export const TECH_CATEGORIES = [
  {
    key: 'frontend',
    category: 'Frontend',
    items: ['React', 'Vite', 'Tailwind CSS'],
  },
  {
    key: 'backend',
    category: 'Backend',
    items: ['Python', 'FastAPI', 'SQLAlchemy'],
  },
  {
    key: 'database',
    category: 'Database',
    items: ['PostgreSQL'],
  },
  {
    key: 'ml',
    category: 'AI and Machine Learning',
    items: [
      'LightGBM',
      'Bio_ClinicalBERT',
      'Multi-Layer Perceptron (MLP)',
      'GraphSAGE',
      'Bayesian Personalized Ranking (BPR)',
    ],
  },
  {
    key: 'xai',
    category: 'Explainable AI',
    items: ['SHAP', 'Integrated Gradients', 'GNNExplainer'],
  },
];

export const VISUAL_ASSETS = {
  heroClinicalAi: {
    src: heroClinicalAiImg,
    alt: 'Illustrative dark-navy and clinical-teal geometric neural-network and clinical decision support visual (conceptual graphic)',
    caption: 'Illustrative clinical AI topology visualization',
  },
  overviewResearch: {
    src: overviewResearchImg,
    alt: 'Illustrative clinical informatics workspace graphic with stethoscope and abstract diagnostic geometry (conceptual graphic)',
    caption: 'Illustrative clinical research & informatics visual (non-patient graphic)',
  },
};

export const PROJECT_SUPERVISOR = {
  name: 'C.V. Lakshmi Narayana',
  designation: 'Associate Professor',
  department: 'Artificial Intelligence and Machine Learning (AI & ML)',
  initials: 'LN',
  photoSrc: supervisorImg,
  photoAlt: 'Portrait photograph of Project Supervisor C.V. Lakshmi Narayana, Associate Professor',
};

export const TEAM_MEMBERS = [
  {
    name: 'Vyshnavi Govindappa Gari',
    rollNumber: '23701A31B9',
    branch: 'CSE (AI)',
    initials: 'VG',
    photoSrc: vyshnaviImg,
    photoAlt: 'Portrait photograph of team member Vyshnavi Govindappa Gari',
  },
  {
    name: 'Sai Kalyan Paramathmuni',
    rollNumber: '23701A3183',
    branch: 'CSE (AI)',
    initials: 'SP',
    photoSrc: saiKalyanImg,
    photoAlt: 'Portrait photograph of team member Sai Kalyan Paramathmuni',
  },
  {
    name: 'Prashanthi Chinta',
    rollNumber: '23701A3168',
    branch: 'CSE (AI)',
    initials: 'PC',
    photoSrc: prashanthiImg,
    photoAlt: 'Portrait photograph of team member Prashanthi Chinta',
  },
  {
    name: 'Srinivasa Harsha Vardhan Barigela',
    rollNumber: '23701A3194',
    branch: 'CSE (AI)',
    initials: 'SB',
    photoSrc: harshaImg,
    photoAlt: 'Portrait photograph of team member Srinivasa Harsha Vardhan Barigela',
  },
];

export const INSTITUTION = {
  name: 'Annamacharya Institute of Technology and Sciences, Rajampet',
  department: 'Computer Science and Engineering (Artificial Intelligence)',
  logoSrc: collegeLogoImg,
  logoAlt: 'Official logo of Annamacharya Institute of Technology and Sciences, Rajampet',
};

export const FOOTER_METADATA = {
  brand: 'MediCortex AI',
  subtitle: 'An Intelligent Clinical Decision Support and Personalized Healthcare Recommendation Platform',
  projectLabel: 'Academic Project',
  copyright: '© 2026 MediCortex AI. Academic Project. All Rights Reserved.',
  disclaimer:
    'Research prototype for academic purposes. Clinical decisions must remain under qualified healthcare professional supervision.',
};

import { useState } from 'react';
import {
  Activity,
  Award,
  BookOpen,
  Building2,
  Cpu,
  Database,
  GraduationCap,
  HeartPulse,
  Layers,
  Lightbulb,
  Pill,
  Server,
  ShieldAlert,
  Sparkles,
  Stethoscope,
  Users,
} from 'lucide-react';
import {
  CAPABILITIES,
  FOOTER_METADATA,
  INSTITUTION,
  OFFICIAL_PROJECT_TITLE,
  PROJECT_INTRODUCTION,
  PROJECT_SUPERVISOR,
  RESEARCH_OBJECTIVES,
  TEAM_MEMBERS,
  TECH_CATEGORIES,
  VISUAL_ASSETS,
} from '../../data/aboutProjectData';

const CAPABILITY_ICON_MAP = {
  mortality: HeartPulse,
  readmission: Activity,
  xai: Lightbulb,
  ranking: Pill,
  safety: ShieldAlert,
  clinician_loop: Stethoscope,
};

function PortraitAvatar({ src, alt, initials, className = '', fallbackClassName = '' }) {
  const [failed, setFailed] = useState(false);

  if (!src || failed) {
    return (
      <div
        className={`flex items-center justify-center font-serif font-bold ${fallbackClassName}`}
        aria-label={alt}
      >
        {initials}
      </div>
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      decoding="async"
      onError={() => setFailed(true)}
      className={className}
    />
  );
}

export function AboutDesignClinicalInstitute() {
  const [heroImgFailed, setHeroImgFailed] = useState(false);
  const [overviewImgFailed, setOverviewImgFailed] = useState(false);
  const [logoImgFailed, setLogoImgFailed] = useState(false);

  return (
    <div
      data-testid="about-design-institute"
      className="overflow-hidden rounded-2xl border border-slate-200 bg-white text-slate-900 shadow-lg"
    >
      {/* 1. Deep Navy & Teal Research Institute Hero */}
      <section className="relative overflow-hidden bg-gradient-to-br from-[#0f172a] via-[#172554] to-[#0f766e] px-6 py-12 text-white sm:px-11 sm:py-16">
        <div
          className="pointer-events-none absolute inset-0 opacity-15"
          style={{
            backgroundImage:
              'linear-gradient(to right, rgba(255,255,255,0.14) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.14) 1px, transparent 1px)',
            backgroundSize: '40px 40px',
          }}
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -top-24 right-0 h-80 w-80 rounded-full bg-teal-400/20 blur-3xl"
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -bottom-24 -left-16 h-72 w-72 rounded-full bg-indigo-400/20 blur-3xl"
          aria-hidden="true"
        />

        <div className="relative z-10 mx-auto max-w-6xl space-y-8">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/15 pb-5">
            <div className="inline-flex items-center gap-2 rounded-full border border-teal-300/35 bg-teal-400/15 px-4 py-1.5 text-xs font-semibold tracking-wide text-teal-100 backdrop-blur-xs">
              <GraduationCap className="h-4 w-4 text-teal-300" aria-hidden="true" />
              <span>Academic Research Prototype &bull; Clinical Decision Support Institute</span>
            </div>
            <span className="rounded-full border border-indigo-300/30 bg-indigo-500/20 px-3.5 py-1 text-[11px] font-semibold text-indigo-100">
              Synthetic Development Environment
            </span>
          </div>

          <div className="grid items-center gap-10 lg:grid-cols-12">
            <div className="space-y-5 lg:col-span-7">
              <h2 className="font-serif text-3xl font-bold leading-[1.18] tracking-tight text-white sm:text-4xl">
                {OFFICIAL_PROJECT_TITLE}
              </h2>
              <p className="max-w-3xl text-sm leading-relaxed text-indigo-100/90 sm:text-base">
                An academic clinical decision support research platform uniting multimodal patient
                risk modeling, deterministic medication safety verification, and interpretable AI
                explanations under mandatory clinician review.
              </p>

              <div className="grid gap-3 pt-2 text-xs sm:grid-cols-3">
                <div className="rounded-xl border border-white/15 bg-slate-950/35 px-3.5 py-2.5 backdrop-blur-xs">
                  <p className="font-semibold text-teal-300">Risk Endpoints</p>
                  <p className="mt-0.5 text-white">Mortality (24h) &amp; 30-Day Readmission</p>
                </div>
                <div className="rounded-xl border border-white/15 bg-slate-950/35 px-3.5 py-2.5 backdrop-blur-xs">
                  <p className="font-semibold text-teal-300">Therapy Review</p>
                  <p className="mt-0.5 text-white">
                    Medication Candidates (For Clinician Review)
                  </p>
                </div>
                <div className="rounded-xl border border-white/15 bg-slate-950/35 px-3.5 py-2.5 backdrop-blur-xs">
                  <p className="font-semibold text-teal-300">Governance</p>
                  <p className="mt-0.5 text-white">
                    Clinician-in-the-Loop &bull; No Autonomous Prescribing
                  </p>
                </div>
              </div>
            </div>

            {/* Hero Healthcare AI Visual Composition */}
            <div className="lg:col-span-5">
              <figure className="overflow-hidden rounded-2xl border border-white/20 bg-slate-950/45 shadow-2xl backdrop-blur-md">
                {!heroImgFailed && VISUAL_ASSETS.heroClinicalAi.src ? (
                  <img
                    src={VISUAL_ASSETS.heroClinicalAi.src}
                    alt={VISUAL_ASSETS.heroClinicalAi.alt}
                    decoding="async"
                    onError={() => setHeroImgFailed(true)}
                    className="aspect-video w-full object-cover"
                  />
                ) : (
                  <div className="flex aspect-video w-full items-center justify-center bg-gradient-to-br from-[#172554] to-[#0f766e] text-xs font-semibold text-teal-200">
                    Illustrative Clinical Intelligence Architecture
                  </div>
                )}
                <figcaption className="flex items-center justify-between border-t border-white/10 px-4 py-2.5 text-[11px] text-teal-200/90">
                  <span>{VISUAL_ASSETS.heroClinicalAi.caption}</span>
                  <span className="font-mono text-indigo-200/80">Conceptual</span>
                </figcaption>
              </figure>
            </div>
          </div>
        </div>
      </section>

      <div className="mx-auto max-w-6xl space-y-14 px-6 py-11 sm:px-11 sm:py-14">
        {/* 2. Editorial Project Overview */}
        <section
          aria-labelledby="d1-inst-about-heading"
          className="grid gap-10 border-b border-slate-200 pb-12 lg:grid-cols-12"
        >
          <div className="space-y-4 lg:col-span-5">
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-widest text-teal-700">
              <BookOpen className="h-4 w-4 text-[#4f46e5]" aria-hidden="true" />
              <span>Research Purpose</span>
            </div>
            <h3
              id="d1-inst-about-heading"
              className="font-serif text-2xl font-bold text-[#172554] sm:text-3xl"
            >
              About MediCortex AI
            </h3>
            <p className="text-sm leading-relaxed text-slate-700">{PROJECT_INTRODUCTION.lead}</p>
            <div className="rounded-xl border-l-4 border-[#0f766e] bg-[#f6f8fc] p-4 text-xs leading-relaxed text-slate-600">
              {PROJECT_INTRODUCTION.detail}
            </div>

            <figure className="overflow-hidden rounded-2xl border border-slate-200 bg-[#f6f8fc] shadow-xs">
              {!overviewImgFailed && VISUAL_ASSETS.overviewResearch.src ? (
                <img
                  src={VISUAL_ASSETS.overviewResearch.src}
                  alt={VISUAL_ASSETS.overviewResearch.alt}
                  loading="lazy"
                  decoding="async"
                  onError={() => setOverviewImgFailed(true)}
                  className="aspect-video w-full object-cover"
                />
              ) : (
                <div className="flex aspect-video w-full items-center justify-center bg-slate-100 text-xs font-medium text-slate-500">
                  Illustrative Clinical Informatics Visual
                </div>
              )}
              <figcaption className="border-t border-slate-200/80 px-3.5 py-2 text-[11px] font-medium text-slate-500">
                {VISUAL_ASSETS.overviewResearch.caption}
              </figcaption>
            </figure>
          </div>

          <div className="divide-y divide-slate-200 border-t border-b border-slate-200 lg:col-span-7">
            {CAPABILITIES.map((cap) => {
              const Icon = CAPABILITY_ICON_MAP[cap.key] || Activity;
              return (
                <div
                  key={cap.key}
                  className="flex items-start gap-4 py-4 transition hover:bg-slate-50/70 sm:px-3"
                >
                  <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-indigo-200/80 bg-indigo-50 text-[#172554]">
                    <Icon className="h-4 w-4 text-[#0f766e]" aria-hidden="true" />
                  </span>
                  <div>
                    <h4 className="text-sm font-bold text-[#172554]">{cap.title}</h4>
                    <p className="mt-1 text-xs leading-relaxed text-slate-600">{cap.detail}</p>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* 3. Research Objectives Manifesto Strip */}
        <section aria-labelledby="d1-inst-obj-heading" className="space-y-6">
          <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <p className="text-xs font-semibold uppercase tracking-widest text-[#4f46e5]">
                Academic Inquiry
              </p>
              <h3
                id="d1-inst-obj-heading"
                className="mt-1 font-serif text-2xl font-bold text-[#172554]"
              >
                Research Objectives
              </h3>
            </div>
            <span className="text-xs font-medium text-slate-500">
              Structured objectives guiding model design and clinical safety
            </span>
          </div>

          <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
            {RESEARCH_OBJECTIVES.map((obj) => (
              <div
                key={obj.number}
                className="border-t-2 border-[#172554] bg-[#f8fafc] p-5 transition hover:border-teal-600 hover:bg-white hover:shadow-sm"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-bold tracking-wider text-teal-700">
                    OBJECTIVE {obj.number}
                  </span>
                  <span className="h-2 w-2 rounded-full bg-[#4f46e5]" />
                </div>
                <h4 className="mt-2.5 text-sm font-bold text-[#172554]">{obj.title}</h4>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{obj.detail}</p>
              </div>
            ))}
          </div>
        </section>

        {/* 4. Visually Rich AI & Engineering Technology Architecture */}
        <section
          aria-labelledby="d1-inst-tech-heading"
          className="rounded-2xl border border-indigo-200/80 bg-[#f6f8fc] p-6 sm:p-9"
        >
          <div className="mb-7 flex flex-wrap items-end justify-between gap-3 border-b border-slate-200 pb-4">
            <div>
              <p className="text-xs font-semibold uppercase tracking-widest text-teal-700">
                Verified Platform Architecture
              </p>
              <h3
                id="d1-inst-tech-heading"
                className="mt-1 font-serif text-2xl font-bold text-[#172554]"
              >
                Technologies and AI Models
              </h3>
            </div>
            <span className="rounded-full border border-indigo-200 bg-white px-3 py-1 text-xs font-semibold text-[#172554]">
              Frontend &bull; Backend &bull; ML &bull; XAI
            </span>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            {/* Frontend + Backend & PostgreSQL */}
            <div className="space-y-4 lg:col-span-5">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                <div className="flex items-center gap-2.5">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                    <Layers className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <h4 className="text-sm font-bold text-[#172554]">Frontend</h4>
                </div>
                <div className="mt-3 flex flex-wrap gap-2">
                  {TECH_CATEGORIES[0].items.map((item) => (
                    <span
                      key={item}
                      className="rounded-lg border border-indigo-200 bg-indigo-50/60 px-3 py-1 text-xs font-semibold text-[#172554]"
                    >
                      {item}
                    </span>
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                <div className="flex items-center gap-2.5">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                    <Server className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <h4 className="text-sm font-bold text-[#172554]">Backend</h4>
                </div>
                <div className="mt-3 flex flex-wrap gap-2">
                  {TECH_CATEGORIES[1].items.map((item) => (
                    <span
                      key={item}
                      className="rounded-lg border border-teal-200 bg-teal-50/60 px-3 py-1 text-xs font-semibold text-teal-950"
                    >
                      {item}
                    </span>
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                <div className="flex items-center gap-2.5">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-100 text-[#172554]">
                    <Database className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <h4 className="text-sm font-bold text-[#172554]">Database</h4>
                </div>
                <div className="mt-3 flex flex-wrap gap-2">
                  {TECH_CATEGORIES[2].items.map((item) => (
                    <span
                      key={item}
                      className="rounded-lg border border-slate-300 bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-900"
                    >
                      {item}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            {/* Machine Learning + Explainable AI Highlight Panel */}
            <div className="flex flex-col justify-between gap-4 lg:col-span-7">
              <div className="rounded-2xl bg-[#172554] p-6 text-white shadow-md">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-500/20 text-teal-300">
                      <Cpu className="h-5 w-5" aria-hidden="true" />
                    </span>
                    <div>
                      <p className="text-[11px] font-semibold uppercase tracking-wider text-teal-300">
                        Branch A &amp; Branch B Core
                      </p>
                      <h4 className="text-base font-bold text-white">AI and Machine Learning</h4>
                    </div>
                  </div>
                </div>

                <div className="mt-4 grid gap-2.5 sm:grid-cols-2">
                  <div className="rounded-xl border border-white/10 bg-white/5 p-3">
                    <p className="text-xs font-bold text-teal-300">LightGBM</p>
                    <p className="mt-0.5 text-[11px] text-indigo-100/85">
                      Gradient-boosted tabular risk scoring over 93 pre-index EHR features.
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/5 p-3">
                    <p className="text-xs font-bold text-teal-300">Bio_ClinicalBERT</p>
                    <p className="mt-0.5 text-[11px] text-indigo-100/85">
                      Clinical transformer embeddings extracted from progress notes.
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/5 p-3">
                    <p className="text-xs font-bold text-teal-300">Multi-Layer Perceptron (MLP)</p>
                    <p className="mt-0.5 text-[11px] text-indigo-100/85">
                      Late-fusion neural combiner integrating structured, GBM, and text signals.
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/5 p-3">
                    <div className="flex flex-wrap items-center gap-1.5 text-xs font-bold text-teal-300">
                      <span>GraphSAGE</span>
                      <span aria-hidden="true">&amp;</span>
                      <span>Bayesian Personalized Ranking (BPR)</span>
                    </div>
                    <p className="mt-0.5 text-[11px] text-indigo-100/85">
                      Heterogeneous graph encoding &amp; pairwise medication candidate ranking.
                    </p>
                  </div>
                </div>
              </div>

              <div className="rounded-2xl border border-teal-200 bg-gradient-to-r from-teal-50 via-white to-indigo-50 p-6 shadow-2xs">
                <div className="flex items-center gap-2.5">
                  <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#0f766e] text-white">
                    <Sparkles className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-teal-700">
                      Clinical Transparency Layer
                    </p>
                    <h4 className="text-base font-bold text-[#172554]">Explainable AI</h4>
                  </div>
                </div>
                <div className="mt-4 flex flex-wrap gap-2.5">
                  {TECH_CATEGORIES[4].items.map((tech) => (
                    <span
                      key={tech}
                      className="rounded-xl border border-teal-300/80 bg-white px-3.5 py-1.5 text-xs font-bold text-[#172554] shadow-2xs"
                    >
                      {tech}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 5. Compact Academic Supervisor Profile Card */}
        <section aria-labelledby="d1-inst-sup-heading" className="space-y-3.5">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-widest text-[#4f46e5]">
            <Award className="h-4 w-4 text-teal-700" aria-hidden="true" />
            <span>Academic Supervision</span>
          </div>
          <h3 id="d1-inst-sup-heading" className="font-serif text-2xl font-bold text-[#172554]">
            Project Supervisor
          </h3>

          <div
            data-testid="supervisor-card"
            className="flex flex-col gap-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs sm:flex-row sm:items-center sm:gap-7 sm:p-5"
          >
            <div
              data-testid="supervisor-photo-frame"
              className="mx-auto w-[210px] max-w-full shrink-0 overflow-hidden rounded-xl bg-slate-100 aspect-[1076/965] sm:mx-0"
            >
              <PortraitAvatar
                src={PROJECT_SUPERVISOR.photoSrc}
                alt={PROJECT_SUPERVISOR.photoAlt}
                initials={PROJECT_SUPERVISOR.initials}
                className="h-full w-full object-cover object-top"
                fallbackClassName="h-full w-full bg-slate-100 text-3xl tracking-wider text-[#172554]"
              />
            </div>

            <div className="flex flex-1 flex-col justify-center space-y-1.5">
              <span className="inline-block w-fit rounded-md bg-teal-50 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-teal-700">
                Faculty Mentor
              </span>
              <h4 className="font-serif text-xl font-bold text-[#172554] sm:text-2xl">
                {PROJECT_SUPERVISOR.name}
              </h4>
              <p className="text-sm font-semibold text-teal-700">
                {PROJECT_SUPERVISOR.designation}
              </p>
              {PROJECT_SUPERVISOR.department && (
                <p className="mt-1 border-t border-slate-100 pt-2.5 text-xs font-medium text-slate-700">
                  <strong className="text-[#172554]">Department:</strong>{' '}
                  {PROJECT_SUPERVISOR.department}
                </p>
              )}
            </div>
          </div>
        </section>

        {/* 6. Compact Four-Member Research Team in Single Desktop Row */}
        <section aria-labelledby="d1-inst-team-heading" className="space-y-4">
          <div className="flex items-center gap-2.5 border-b border-slate-200 pb-2.5">
            <Users className="h-5 w-5 text-teal-700" aria-hidden="true" />
            <div>
              <p className="text-xs font-semibold uppercase tracking-widest text-[#4f46e5]">
                Student Research Contributors
              </p>
              <h3 id="d1-inst-team-heading" className="font-serif text-2xl font-bold text-[#172554]">
                Our Project Team
              </h3>
            </div>
          </div>

          <div
            data-testid="team-members-grid"
            className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4"
          >
            {TEAM_MEMBERS.map((member) => (
              <article
                key={member.rollNumber}
                className="flex h-full flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs transition duration-150 hover:-translate-y-0.5 hover:border-teal-500 hover:shadow-md"
              >
                <div
                  data-testid="team-photo-frame"
                  className="h-[170px] w-full shrink-0 overflow-hidden border-b border-slate-200 bg-gradient-to-br from-[#172554]/10 via-slate-100 to-teal-50"
                >
                  <PortraitAvatar
                    src={member.photoSrc}
                    alt={member.photoAlt}
                    initials={member.initials}
                    className="h-full w-full object-cover object-top"
                    fallbackClassName="h-full w-full bg-gradient-to-br from-[#172554] to-[#0f766e] text-2xl text-white"
                  />
                </div>

                <div className="flex flex-1 flex-col justify-between p-3.5">
                  <h4 className="break-words font-serif text-sm font-bold leading-snug text-[#172554]">
                    {member.name}
                  </h4>

                  <div className="mt-2.5 border-t border-slate-100 pt-2">
                    <p className="font-mono text-[11px] font-bold text-teal-700">
                      Roll No: {member.rollNumber}
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-600">Branch: {member.branch}</p>
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>

        {/* 7. Institutional Identity Section with Official College Logo */}
        <section
          aria-labelledby="d1-inst-college-heading"
          className="rounded-2xl border border-indigo-200/80 bg-gradient-to-r from-[#f6f8fc] via-white to-teal-50/60 p-6 sm:p-8"
        >
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-4">
              <div className="flex h-16 w-16 shrink-0 items-center justify-center overflow-hidden rounded-2xl border border-slate-200 bg-white p-1.5 shadow-xs">
                {!logoImgFailed && INSTITUTION.logoSrc ? (
                  <img
                    src={INSTITUTION.logoSrc}
                    alt={INSTITUTION.logoAlt}
                    loading="lazy"
                    decoding="async"
                    onError={() => setLogoImgFailed(true)}
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <Building2 className="h-7 w-7 text-[#172554]" aria-hidden="true" />
                )}
              </div>
              <div>
                <p className="text-xs font-semibold uppercase tracking-widest text-teal-700">
                  College / Institution
                </p>
                <h3
                  id="d1-inst-college-heading"
                  className="mt-0.5 font-serif text-xl font-bold text-[#172554]"
                >
                  {INSTITUTION.name}
                </h3>
                <p className="mt-0.5 text-xs font-medium text-slate-600">
                  Department of {INSTITUTION.department}
                </p>
              </div>
            </div>
            <span className="w-fit rounded-xl border border-teal-300 bg-white px-4 py-2 text-xs font-semibold text-[#172554]">
              Academic Research Project
            </span>
          </div>
        </section>
      </div>

      {/* 8. Deep Navy Three-Column Institute Footer */}
      <footer className="bg-[#172554] text-slate-200">
        <div className="h-1 bg-gradient-to-r from-[#4f46e5] via-teal-400 to-[#4f46e5]" />
        <div className="mx-auto grid max-w-6xl gap-8 px-6 py-9 sm:px-11 md:grid-cols-3">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-teal-300" aria-hidden="true" />
              <p className="text-base font-bold text-white">{FOOTER_METADATA.brand}</p>
            </div>
            <p className="text-xs leading-relaxed text-indigo-100/85">{FOOTER_METADATA.subtitle}</p>
          </div>
          <div className="space-y-1.5 text-xs">
            <p className="font-semibold uppercase tracking-wider text-teal-300">
              {FOOTER_METADATA.projectLabel}
            </p>
            <p className="font-semibold text-white">{INSTITUTION.name}</p>
            <p className="text-indigo-100/85">Department: {INSTITUTION.department}</p>
            <p className="text-indigo-100/85">Project Supervisor: {PROJECT_SUPERVISOR.name}</p>
          </div>
          <div className="space-y-1.5 text-xs">
            <p className="font-semibold uppercase tracking-wider text-teal-300">Project Team</p>
            <ul className="space-y-1 text-indigo-50/90">
              {TEAM_MEMBERS.map((m) => (
                <li key={m.rollNumber}>{m.name}</li>
              ))}
            </ul>
          </div>
        </div>
        <div className="mx-auto flex max-w-6xl flex-col gap-2 border-t border-white/10 px-6 py-4 text-[11px] text-indigo-200/80 sm:flex-row sm:items-center sm:justify-between sm:px-11">
          <p>{FOOTER_METADATA.copyright}</p>
          <p>{FOOTER_METADATA.disclaimer}</p>
        </div>
      </footer>
    </div>
  );
}

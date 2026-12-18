"""Deterministic Drug-Drug Interaction (DDI) & Contraindication Safety Screener.

Completely separate from GraphSAGE / BPR ML scoring. Inspects PostgreSQL `safety`
ORM models (`DrugIngredient`, `DdiRule`, `ContraindicationRule`) via SQLAlchemy
Session, or explicit illustrative synthetic CSV fixtures for offline software testing.
ML scores can never override safety screening decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.safety import ContraindicationRule, DdiRule, DrugIngredient

from .config import (
    CONTRAINDICATIONS_SAMPLE_PATH,
    DDI_NOT_FOUND_DISCLAIMER,
    DRUGBANK_SAMPLE_PATH,
    SEVERITY_ORDER,
    SEVERE_LEVELS,
)

ScreeningStatus = Literal["flagged", "unresolved", "not_found"]
EligibilityDecision = Literal["eligible", "flagged_excluded_severe", "flagged_caution", "unresolved"]


@dataclass(frozen=True)
class DdiRuleRecord:
    """Normalized in-memory representation of a versioned DDI rule."""

    rule_id: str
    ingredient_a_id: int
    ingredient_b_id: int
    severity: str
    description: str
    source_version: str


@dataclass(frozen=True)
class ContraindicationRuleRecord:
    """Normalized in-memory representation of a contraindication rule."""

    contra_id: str
    ingredient_id: int
    rule_type: str
    condition_spec: dict[str, Any]
    severity: str
    description: str
    source_version: str = "reference"


@dataclass
class PatientClinicalState:
    """Patient context passed to the deterministic safety screener.

    Use `None` when a clinical field is unavailable (returns `unresolved` if a rule
    depends on it) vs an empty collection `[]` when explicitly assessed as absent.
    """

    active_ingredient_ids: list[int] | None = None
    known_allergy_classes: list[str] | None = None
    diagnoses_icd: list[str] | None = None
    labs: dict[str, float | None] = field(default_factory=dict)
    candidate_dose_mg: float | None = None
    candidate_route: str | None = None


def _max_severity(severities: list[str]) -> str | None:
    if not severities:
        return None
    return max(severities, key=lambda s: SEVERITY_ORDER.get(s.lower(), 0)).lower()


class SafetyScreener:
    """Deterministic DDI and contraindication screener backed by ORM or reference rules."""

    def __init__(
        self,
        *,
        ddi_rules: list[DdiRuleRecord],
        contraindication_rules: list[ContraindicationRuleRecord],
        ingredient_names: dict[int, str],
        rule_source: str,
        is_synthetic_rules: bool,
    ) -> None:
        self.ddi_rules = ddi_rules
        self.contraindication_rules = contraindication_rules
        self.ingredient_names = ingredient_names
        self.rule_source = rule_source
        self.is_synthetic_rules = is_synthetic_rules

        # Index DDIs by canonical sorted pair (min_id, max_id) so lookup is order-invariant
        self._ddi_by_pair: dict[tuple[int, int], list[DdiRuleRecord]] = {}
        for rule in ddi_rules:
            pair = (
                min(int(rule.ingredient_a_id), int(rule.ingredient_b_id)),
                max(int(rule.ingredient_a_id), int(rule.ingredient_b_id)),
            )
            self._ddi_by_pair.setdefault(pair, []).append(rule)

        self._contra_by_ing: dict[int, list[ContraindicationRuleRecord]] = {}
        for rule in contraindication_rules:
            self._contra_by_ing.setdefault(int(rule.ingredient_id), []).append(rule)

    @classmethod
    def from_db_session(cls, db: Session) -> "SafetyScreener":
        """Load versioned DDI and contraindication rules from PostgreSQL `safety` ORM tables."""
        ing_rows = db.execute(select(DrugIngredient)).scalars().all()
        ddi_rows = db.execute(select(DdiRule)).scalars().all()
        contra_rows = db.execute(select(ContraindicationRule)).scalars().all()

        ingredient_names = {int(row.ingredient_id): str(row.name) for row in ing_rows}
        ddi_records = [
            DdiRuleRecord(
                rule_id=f"db_ddi_{row.rule_id}",
                ingredient_a_id=int(row.ingredient_a_id),
                ingredient_b_id=int(row.ingredient_b_id),
                severity=str(row.severity).lower(),
                description=str(row.description),
                source_version=str(row.source_version),
            )
            for row in ddi_rows
        ]
        contra_records = [
            ContraindicationRuleRecord(
                contra_id=f"db_contra_{row.contra_id}",
                ingredient_id=int(row.ingredient_id),
                rule_type=str(row.rule_type).lower(),
                condition_spec=dict(row.condition_spec or {}),
                severity=str(row.severity).lower(),
                description=str(row.description),
                source_version="postgresql_safety_schema",
            )
            for row in contra_rows
        ]
        return cls(
            ddi_rules=ddi_records,
            contraindication_rules=contra_records,
            ingredient_names=ingredient_names,
            rule_source="postgresql_safety_orm",
            is_synthetic_rules=False,
        )

    @classmethod
    def from_synthetic_reference_csvs(
        cls,
        *,
        drugbank_path: Path = DRUGBANK_SAMPLE_PATH,
        contraindications_path: Path = CONTRAINDICATIONS_SAMPLE_PATH,
    ) -> "SafetyScreener":
        """Load illustrative synthetic reference CSV fixtures (NOT genuine DrugBank/RxNorm)."""
        ingredient_names: dict[int, str] = {}
        ddi_records: list[DdiRuleRecord] = []
        contra_records: list[ContraindicationRuleRecord] = []

        if drugbank_path.is_file():
            ddi_df = pd.read_csv(drugbank_path)
            for idx, row in enumerate(ddi_df.itertuples(index=False), start=1):
                a_id = int(row.ingredient_a_id)
                b_id = int(row.ingredient_b_id)
                ingredient_names[a_id] = str(row.ingredient_a_name)
                ingredient_names[b_id] = str(row.ingredient_b_name)
                ddi_records.append(
                    DdiRuleRecord(
                        rule_id=f"synth_ddi_{idx}",
                        ingredient_a_id=a_id,
                        ingredient_b_id=b_id,
                        severity=str(row.severity).lower(),
                        description=str(row.description),
                        source_version=str(row.source_version),
                    )
                )

        if contraindications_path.is_file():
            contra_df = pd.read_csv(contraindications_path)
            for row in contra_df.itertuples(index=False):
                ing_id = int(row.ingredient_id)
                ingredient_names.setdefault(ing_id, str(row.ingredient_name))
                spec = json.loads(str(row.condition_spec)) if pd.notna(row.condition_spec) else {}
                contra_records.append(
                    ContraindicationRuleRecord(
                        contra_id=f"synth_contra_{int(row.contra_id)}",
                        ingredient_id=ing_id,
                        rule_type=str(row.rule_type).lower(),
                        condition_spec=spec,
                        severity=str(row.severity).lower(),
                        description=str(row.description),
                        source_version=str(getattr(row, "source_version", "SYNTHETIC_TEST_FIXTURE_V1")),
                    )
                )

        return cls(
            ddi_rules=ddi_records,
            contraindication_rules=contra_records,
            ingredient_names=ingredient_names,
            rule_source="synthetic_reference_csv",
            is_synthetic_rules=True,
        )

    def screen_ddi(
        self,
        candidate_ingredient_id: int | None,
        active_ingredient_ids: list[int] | None,
    ) -> dict[str, Any]:
        """Screen candidate ingredient against active medication ingredients deterministically."""
        if candidate_ingredient_id is None:
            return {
                "ddi_status": "unresolved",
                "severity": None,
                "matched_rules": [],
                "interacting_ingredients": [],
                "missing_information": ["Candidate medication lacks a normalized ingredient_id."],
                "disclaimer": None,
            }

        if active_ingredient_ids is None:
            return {
                "ddi_status": "unresolved",
                "severity": None,
                "matched_rules": [],
                "interacting_ingredients": [],
                "missing_information": ["Patient active medication ingredient list is unavailable."],
                "disclaimer": None,
            }

        cand_id = int(candidate_ingredient_id)
        matched_rules: list[dict[str, Any]] = []
        interacting_names: set[str] = set()
        severities: list[str] = []

        for act_raw in sorted({int(x) for x in active_ingredient_ids}):
            if act_raw == cand_id:
                continue
            pair = (min(cand_id, act_raw), max(cand_id, act_raw))
            for rule in self._ddi_by_pair.get(pair, []):
                act_name = self.ingredient_names.get(act_raw, f"ingredient_{act_raw}")
                interacting_names.add(act_name)
                severities.append(rule.severity)
                matched_rules.append(
                    {
                        "rule_id": rule.rule_id,
                        "source_version": rule.source_version,
                        "severity": rule.severity,
                        "interacting_ingredient_id": act_raw,
                        "interacting_ingredient_name": act_name,
                        "description": rule.description,
                    }
                )

        if matched_rules:
            return {
                "ddi_status": "flagged",
                "severity": _max_severity(severities),
                "matched_rules": matched_rules,
                "interacting_ingredients": sorted(interacting_names),
                "missing_information": [],
                "disclaimer": None,
            }

        return {
            "ddi_status": "not_found",
            "severity": None,
            "matched_rules": [],
            "interacting_ingredients": [],
            "missing_information": [],
            "disclaimer": DDI_NOT_FOUND_DISCLAIMER,
        }

    def screen_contraindications(
        self,
        candidate_ingredient_id: int | None,
        patient_state: PatientClinicalState,
    ) -> dict[str, Any]:
        """Screen candidate ingredient against patient organ function, allergy, ICD, dose, route rules."""
        if candidate_ingredient_id is None:
            return {
                "contraindication_status": "unresolved",
                "allergy_status": "unresolved",
                "severity": None,
                "matched_rules": [],
                "allergy_matched_rules": [],
                "non_allergy_matched_rules": [],
                "missing_information": ["Candidate medication lacks a normalized ingredient_id."],
                "notice": None,
            }

        rules = self._contra_by_ing.get(int(candidate_ingredient_id), [])
        if not rules:
            allergy_status: ScreeningStatus = (
                "unresolved" if patient_state.known_allergy_classes is None else "not_found"
            )
            return {
                "contraindication_status": "not_found",
                "allergy_status": allergy_status,
                "severity": None,
                "matched_rules": [],
                "allergy_matched_rules": [],
                "non_allergy_matched_rules": [],
                "missing_information": [],
                "notice": "No matching contraindication rule found in reference database; does not guarantee safety.",
            }

        flagged_rules: list[dict[str, Any]] = []
        allergy_flagged_rules: list[dict[str, Any]] = []
        non_allergy_flagged_rules: list[dict[str, Any]] = []
        severities: list[str] = []
        missing_info: list[str] = []
        allergy_missing_info: list[str] = []

        for rule in rules:
            spec = rule.condition_spec
            rtype = rule.rule_type

            if rtype == "organ_function":
                handled = False
                for key, threshold in spec.items():
                    if key.endswith("_gt"):
                        handled = True
                        metric = key[:-3]
                        val = patient_state.labs.get(metric)
                        if val is None:
                            missing_info.append(
                                f"Missing pre-index '{metric}' measurement required by rule {rule.contra_id}."
                            )
                        elif float(val) > float(threshold):
                            severities.append(rule.severity)
                            rec = {
                                "rule_id": rule.contra_id,
                                "rule_type": rtype,
                                "source_version": rule.source_version,
                                "severity": rule.severity,
                                "description": rule.description,
                                "observed_value": float(val),
                                "threshold": {key: threshold},
                            }
                            flagged_rules.append(rec)
                            non_allergy_flagged_rules.append(rec)
                    elif key.endswith("_lt"):
                        handled = True
                        metric = key[:-3]
                        val = patient_state.labs.get(metric)
                        if val is None:
                            missing_info.append(
                                f"Missing pre-index '{metric}' measurement required by rule {rule.contra_id}."
                            )
                        elif float(val) < float(threshold):
                            severities.append(rule.severity)
                            rec = {
                                "rule_id": rule.contra_id,
                                "rule_type": rtype,
                                "source_version": rule.source_version,
                                "severity": rule.severity,
                                "description": rule.description,
                                "observed_value": float(val),
                                "threshold": {key: threshold},
                            }
                            flagged_rules.append(rec)
                            non_allergy_flagged_rules.append(rec)
                if not handled:
                    missing_info.append(
                        f"Unsupported organ_function condition keys in rule {rule.contra_id}: {sorted(spec.keys())}."
                    )

            elif rtype == "allergy":
                req_class = str(spec.get("allergy_class", "")).strip().lower()
                if not req_class:
                    msg = f"Rule {rule.contra_id} lacks 'allergy_class' specification."
                    missing_info.append(msg)
                    allergy_missing_info.append(msg)
                elif patient_state.known_allergy_classes is None:
                    msg = f"Patient allergy history missing (cannot verify allergy_class '{req_class}' for rule {rule.contra_id})."
                    missing_info.append(msg)
                    allergy_missing_info.append(msg)
                else:
                    norm_allergies = {a.strip().lower() for a in patient_state.known_allergy_classes}
                    if req_class in norm_allergies:
                        severities.append(rule.severity)
                        rec = {
                            "rule_id": rule.contra_id,
                            "rule_type": rtype,
                            "source_version": rule.source_version,
                            "severity": rule.severity,
                            "description": rule.description,
                            "matched_allergy_class": req_class,
                        }
                        flagged_rules.append(rec)
                        allergy_flagged_rules.append(rec)

            elif rtype in ("indication", "contraindication"):
                prefix = str(spec.get("avoid_icd9_prefix", "")).strip()
                if not prefix:
                    missing_info.append(
                        f"Unsupported indication/contraindication spec in rule {rule.contra_id}: {sorted(spec.keys())}."
                    )
                elif patient_state.diagnoses_icd is None:
                    missing_info.append(
                        f"Patient diagnosis list unavailable for rule {rule.contra_id} (prefix '{prefix}')."
                    )
                else:
                    matched_codes = [
                        c for c in patient_state.diagnoses_icd if str(c).strip().startswith(prefix)
                    ]
                    if matched_codes:
                        severities.append(rule.severity)
                        rec = {
                            "rule_id": rule.contra_id,
                            "rule_type": rtype,
                            "source_version": rule.source_version,
                            "severity": rule.severity,
                            "description": rule.description,
                            "matched_diagnoses": matched_codes,
                        }
                        flagged_rules.append(rec)
                        non_allergy_flagged_rules.append(rec)

            elif rtype == "dosage":
                max_mg = spec.get("max_daily_mg")
                if max_mg is None:
                    missing_info.append(f"Rule {rule.contra_id} lacks 'max_daily_mg' threshold.")
                elif patient_state.candidate_dose_mg is None:
                    missing_info.append(
                        f"Proposed daily dosage (mg) not specified to verify max_daily_mg={max_mg} ({rule.contra_id})."
                    )
                elif float(patient_state.candidate_dose_mg) > float(max_mg):
                    severities.append(rule.severity)
                    rec = {
                        "rule_id": rule.contra_id,
                        "rule_type": rtype,
                        "source_version": rule.source_version,
                        "severity": rule.severity,
                        "description": rule.description,
                        "observed_dose_mg": float(patient_state.candidate_dose_mg),
                        "max_daily_mg": float(max_mg),
                    }
                    flagged_rules.append(rec)
                    non_allergy_flagged_rules.append(rec)

            elif rtype == "route":
                allowed = [str(r).strip().upper() for r in spec.get("allowed_routes", [])]
                if not allowed:
                    missing_info.append(f"Rule {rule.contra_id} lacks 'allowed_routes' specification.")
                elif patient_state.candidate_route is None:
                    missing_info.append(
                        f"Administration route not specified to verify allowed_routes={allowed} ({rule.contra_id})."
                    )
                elif patient_state.candidate_route.strip().upper() not in allowed:
                    severities.append(rule.severity)
                    rec = {
                        "rule_id": rule.contra_id,
                        "rule_type": rtype,
                        "source_version": rule.source_version,
                        "severity": rule.severity,
                        "description": rule.description,
                        "observed_route": patient_state.candidate_route.strip().upper(),
                        "allowed_routes": allowed,
                    }
                    flagged_rules.append(rec)
                    non_allergy_flagged_rules.append(rec)
            else:
                missing_info.append(
                    f"Unsupported contraindication rule_type '{rtype}' in rule {rule.contra_id}."
                )

        if allergy_flagged_rules:
            allergy_status: ScreeningStatus = "flagged"
        elif allergy_missing_info or patient_state.known_allergy_classes is None:
            allergy_status = "unresolved"
        else:
            allergy_status = "not_found"

        if flagged_rules:
            return {
                "contraindication_status": "flagged",
                "allergy_status": allergy_status,
                "severity": _max_severity(severities),
                "matched_rules": flagged_rules,
                "allergy_matched_rules": allergy_flagged_rules,
                "non_allergy_matched_rules": non_allergy_flagged_rules,
                "missing_information": missing_info,
                "notice": None,
            }
        if missing_info:
            return {
                "contraindication_status": "unresolved",
                "allergy_status": allergy_status,
                "severity": None,
                "matched_rules": [],
                "allergy_matched_rules": [],
                "non_allergy_matched_rules": [],
                "missing_information": missing_info,
                "notice": None,
            }
        return {
            "contraindication_status": "not_found",
            "allergy_status": allergy_status,
            "severity": None,
            "matched_rules": [],
            "allergy_matched_rules": [],
            "non_allergy_matched_rules": [],
            "missing_information": [],
            "notice": "No matching contraindication rule triggered; does not guarantee safety.",
        }

    def screen_candidate(
        self,
        *,
        candidate_ingredient_id: int | None,
        candidate_rank: int,
        model_score: float,
        patient_state: PatientClinicalState,
        candidate_ingredient_name: str | None = None,
    ) -> dict[str, Any]:
        """Run independent DDI + contraindication screening and compute final eligibility decision."""
        ddi_res = self.screen_ddi(candidate_ingredient_id, patient_state.active_ingredient_ids)
        contra_res = self.screen_contraindications(candidate_ingredient_id, patient_state)

        combined_severities = [
            s
            for s in (ddi_res.get("severity"), contra_res.get("severity"))
            if s is not None
        ]
        overall_severity = _max_severity(combined_severities)

        rule_ids: list[str] = [
            *(r["rule_id"] for r in ddi_res.get("matched_rules", [])),
            *(r["rule_id"] for r in contra_res.get("matched_rules", [])),
        ]
        explanations: list[str] = [
            *(
                f"DDI ({r['severity']}) with {r['interacting_ingredient_name']}: {r['description']}"
                for r in ddi_res.get("matched_rules", [])
            ),
            *(
                f"Contraindication ({r['rule_type']}, {r['severity']}): {r['description']}"
                for r in contra_res.get("matched_rules", [])
            ),
        ]
        if ddi_res.get("disclaimer"):
            explanations.append(ddi_res["disclaimer"])
        if contra_res.get("notice"):
            explanations.append(contra_res["notice"])

        missing_info = [
            *ddi_res.get("missing_information", []),
            *contra_res.get("missing_information", []),
        ]

        is_flagged = (
            ddi_res["ddi_status"] == "flagged"
            or contra_res["contraindication_status"] == "flagged"
        )
        is_unresolved = (
            ddi_res["ddi_status"] == "unresolved"
            or contra_res["contraindication_status"] == "unresolved"
        )

        if is_flagged:
            if overall_severity in SEVERE_LEVELS:
                decision: EligibilityDecision = "flagged_excluded_severe"
            else:
                decision = "flagged_caution"
            eligible = False
        elif is_unresolved:
            decision = "unresolved"
            eligible = False
        else:
            decision = "eligible"
            eligible = True

        ing_name = candidate_ingredient_name or (
            self.ingredient_names.get(int(candidate_ingredient_id), f"ingredient_{candidate_ingredient_id}")
            if candidate_ingredient_id is not None
            else None
        )

        ddi_details = list(ddi_res.get("matched_rules", []))
        contra_details = list(contra_res.get("non_allergy_matched_rules", []))
        allergy_details = list(contra_res.get("allergy_matched_rules", []))
        rule_source_versions = sorted(
            {
                str(r["source_version"])
                for r in (*ddi_details, *contra_details, *allergy_details)
                if r.get("source_version")
            }
        )
        if not rule_source_versions:
            rule_source_versions = [
                "SYNTHETIC_TEST_FIXTURE_V1" if self.is_synthetic_rules else "postgresql_safety_schema"
            ]

        patient_factors: list[str] = []
        if patient_state.active_ingredient_ids is None:
            patient_factors.append("Active medications: unavailable")
        else:
            patient_factors.append(
                f"Active medications checked: {len(patient_state.active_ingredient_ids)} ingredient(s)"
            )
        if patient_state.known_allergy_classes is None:
            patient_factors.append("Allergy history: unavailable")
        elif len(patient_state.known_allergy_classes) == 0:
            patient_factors.append("Recorded allergies: none reported")
        else:
            patient_factors.append(
                f"Recorded allergies: {', '.join(patient_state.known_allergy_classes)}"
            )
        if patient_state.diagnoses_icd:
            patient_factors.append(f"Pre-index diagnoses checked: {', '.join(patient_state.diagnoses_icd)}")
        lab_parts = [f"{k}={v}" for k, v in sorted(patient_state.labs.items()) if v is not None]
        if lab_parts:
            patient_factors.append(f"Evaluated labs/vitals: {', '.join(lab_parts)}")
        if patient_state.candidate_dose_mg is not None:
            patient_factors.append(f"Proposed daily dose: {patient_state.candidate_dose_mg:g} mg")
        if patient_state.candidate_route:
            patient_factors.append(f"Proposed route: {patient_state.candidate_route}")

        return {
            "candidate_ingredient_id": int(candidate_ingredient_id) if candidate_ingredient_id is not None else None,
            "candidate_ingredient_name": ing_name,
            "candidate_rank": int(candidate_rank),
            "model_score": float(model_score),
            "ddi_status": ddi_res["ddi_status"],
            "contraindication_status": contra_res["contraindication_status"],
            "allergy_status": contra_res.get("allergy_status", "not_found"),
            "severity": overall_severity,
            "rule_identifiers": rule_ids,
            "interacting_ingredients": ddi_res.get("interacting_ingredients", []),
            "explanation": explanations,
            "ddi_disclaimer": ddi_res.get("disclaimer"),
            "missing_clinical_information": missing_info,
            "final_eligibility_decision": decision,
            "is_eligible": eligible,
            "rule_source": self.rule_source,
            "rule_source_versions": rule_source_versions,
            "is_synthetic_rules": self.is_synthetic_rules,
            "ddi_details": ddi_details,
            "contraindication_details": contra_details,
            "allergy_details": allergy_details,
            "patient_specific_safety_factors": patient_factors,
        }

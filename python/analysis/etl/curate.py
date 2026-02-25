from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg

from analysis.db import query_df, replace_table
from analysis.utils import sum_existing, to_numeric, yes_no_to_bool


@dataclass(frozen=True)
class RawTables:
    enrollment: pd.DataFrame
    school_characteristics: pd.DataFrame
    lea_characteristics: pd.DataFrame
    advanced_placement: pd.DataFrame
    calculus: pd.DataFrame
    computer_science: pd.DataFrame
    data_science: pd.DataFrame
    gifted: pd.DataFrame
    suspensions: pd.DataFrame
    expulsions: pd.DataFrame
    referrals: pd.DataFrame
    internet: pd.DataFrame
    supports: pd.DataFrame


KEYS = ["combokey", "leaid", "schid", "lea_state", "lea_state_name", "lea_name", "sch_name"]


def _cast_numeric(df: pd.DataFrame, skip: set[str]) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col in skip:
            continue
        out[col] = to_numeric(out[col])
    return out


def _raw(conn: psycopg.Connection, table: str, columns: list[str]) -> pd.DataFrame:
    cols = ", ".join(columns)
    return query_df(conn, f"SELECT {cols} FROM raw.{table}")


def load_raw_tables(conn: psycopg.Connection) -> RawTables:
    enrollment_cols = KEYS + [
        "jj",
        "tot_enr_m",
        "tot_enr_f",
        "tot_ideaenr_m",
        "tot_ideaenr_f",
        "sch_enr_el_m",
        "sch_enr_el_f",
    ]
    sch_char_cols = [
        "combokey",
        "sch_virt_ind",
        "sch_status_charter",
        "sch_status_magnet",
        "sch_status_alt",
        "sch_grade_ps",
        "sch_grade_kg",
        "sch_grade_g01",
        "sch_grade_g02",
        "sch_grade_g03",
        "sch_grade_g04",
        "sch_grade_g05",
        "sch_grade_g06",
        "sch_grade_g07",
        "sch_grade_g08",
        "sch_grade_g09",
        "sch_grade_g10",
        "sch_grade_g11",
        "sch_grade_g12",
    ]
    lea_char_cols = [
        "leaid",
        "lea_state",
        "lea_state_name",
        "lea_name",
        "lea_enr",
        "lea_schools",
        "lea_ps_ind",
        "lea_hbpolicy_ind",
        "lea_desegplan",
        "lea_address",
        "lea_city",
        "lea_zip",
        "cjj",
        "lea_hbpolicy_url",
    ]
    ap_cols = KEYS + ["jj", "sch_apenr_ind", "sch_apcourses", "tot_apenr_m", "tot_apenr_f"]
    calc_cols = KEYS + ["jj", "sch_mathclasses_calc", "tot_mathenr_calc_m", "tot_mathenr_calc_f"]
    cs_cols = KEYS + ["jj", "sch_compclasses_csci", "tot_compenr_csci_m", "tot_compenr_csci_f"]
    ds_cols = KEYS + ["jj", "tot_dataenr_dsci_m", "tot_dataenr_dsci_f"]
    gifted_cols = KEYS + [
        "jj",
        "sch_gt_ind",
        "tot_gtenr_m",
        "tot_gtenr_f",
        "sch_gtenr_idea_m",
        "sch_gtenr_idea_f",
        "sch_gtenr_el_m",
        "sch_gtenr_el_f",
    ]
    suspension_cols = KEYS + [
        "jj",
        "tot_discwodis_singoos_m",
        "tot_discwodis_singoos_f",
        "tot_discwodis_multoos_m",
        "tot_discwodis_multoos_f",
        "tot_discwodis_iss_m",
        "tot_discwodis_iss_f",
        "tot_daysmissed_m",
        "tot_daysmissed_f",
    ]
    expulsion_cols = KEYS + [
        "jj",
        "tot_discwodis_expwe_m",
        "tot_discwodis_expwe_f",
        "tot_discwodis_expwoe_m",
        "tot_discwodis_expwoe_f",
    ]
    referral_cols = KEYS + [
        "jj",
        "tot_discwodis_ref_m",
        "tot_discwodis_ref_f",
        "tot_discwodis_arr_m",
        "tot_discwodis_arr_f",
    ]
    internet_cols = KEYS + [
        "jj",
        "sch_internet_fiber",
        "sch_internet_wifi",
        "sch_internet_schdev",
        "sch_internet_studdev",
        "sch_internet_wifiendev",
    ]
    supports_cols = KEYS + [
        "jj",
        "sch_fteteach_tot",
        "sch_fteteach_cert",
        "sch_fteteach_notcert",
        "sch_ftecounselors",
        "sch_fteservices_nur",
        "sch_fteservices_psy",
        "sch_fteservices_soc",
        "sch_ftesecurity_leo",
        "sch_ftesecurity_gua",
    ]

    return RawTables(
        enrollment=_raw(conn, "sch_enrollment", enrollment_cols),
        school_characteristics=_raw(conn, "sch_school_characteristics", sch_char_cols),
        lea_characteristics=_raw(conn, "lea_lea_characteristics", lea_char_cols),
        advanced_placement=_raw(conn, "sch_advanced_placement", ap_cols),
        calculus=_raw(conn, "sch_calculus", calc_cols),
        computer_science=_raw(conn, "sch_computer_science", cs_cols),
        data_science=_raw(conn, "sch_data_science", ds_cols),
        gifted=_raw(conn, "sch_gifted_and_talented", gifted_cols),
        suspensions=_raw(conn, "sch_suspensions", suspension_cols),
        expulsions=_raw(conn, "sch_expulsions", expulsion_cols),
        referrals=_raw(conn, "sch_referrals_and_arrests", referral_cols),
        internet=_raw(conn, "sch_internet_access_and_devices", internet_cols),
        supports=_raw(conn, "sch_school_support", supports_cols),
    )


def build_dim_school(raw: RawTables) -> pd.DataFrame:
    enr = _cast_numeric(raw.enrollment, skip=set(KEYS + ["jj"]))
    sch = raw.school_characteristics.copy()

    base = enr[KEYS + ["tot_enr_m", "tot_enr_f", "tot_ideaenr_m", "tot_ideaenr_f", "sch_enr_el_m", "sch_enr_el_f"]].copy()
    base["total_enrollment"] = base[["tot_enr_m", "tot_enr_f"]].sum(axis=1, min_count=1)
    base["idea_enrollment"] = base[["tot_ideaenr_m", "tot_ideaenr_f"]].sum(axis=1, min_count=1)
    base["ell_enrollment"] = base[["sch_enr_el_m", "sch_enr_el_f"]].sum(axis=1, min_count=1)

    chars = sch[[
        "combokey",
        "sch_virt_ind",
        "sch_status_charter",
        "sch_status_magnet",
        "sch_status_alt",
        "sch_grade_ps",
        "sch_grade_kg",
        "sch_grade_g01",
        "sch_grade_g02",
        "sch_grade_g03",
        "sch_grade_g04",
        "sch_grade_g05",
        "sch_grade_g06",
        "sch_grade_g07",
        "sch_grade_g08",
        "sch_grade_g09",
        "sch_grade_g10",
        "sch_grade_g11",
        "sch_grade_g12",
    ]].copy()

    for col in ["sch_virt_ind", "sch_status_charter", "sch_status_magnet", "sch_status_alt"]:
        chars[col] = yes_no_to_bool(chars[col])

    grade_cols = [c for c in chars.columns if c.startswith("sch_grade_")]
    for col in grade_cols:
        chars[col] = yes_no_to_bool(chars[col]).astype(float)

    chars["school_level"] = np.select(
        [
            chars[["sch_grade_g09", "sch_grade_g10", "sch_grade_g11", "sch_grade_g12"]].sum(axis=1) > 0,
            chars[["sch_grade_g06", "sch_grade_g07", "sch_grade_g08"]].sum(axis=1) > 0,
            chars[["sch_grade_kg", "sch_grade_g01", "sch_grade_g02", "sch_grade_g03", "sch_grade_g04", "sch_grade_g05"]].sum(axis=1) > 0,
        ],
        ["high_or_secondary", "middle", "elementary"],
        default="other",
    )

    dim = base.merge(chars, on="combokey", how="left")
    return dim


def build_dim_lea(raw: RawTables, dim_school: pd.DataFrame) -> pd.DataFrame:
    lea = raw.lea_characteristics.copy()
    lea_num = _cast_numeric(
        lea,
        skip={
            "lea_state",
            "lea_state_name",
            "leaid",
            "lea_name",
            "lea_address",
            "lea_city",
            "lea_zip",
            "cjj",
            "lea_hbpolicy_url",
            "lea_ps_ind",
            "lea_hbpolicy_ind",
            "lea_desegplan",
        },
    )

    lea_base = lea_num[
        [
            "leaid",
            "lea_state",
            "lea_state_name",
            "lea_name",
            "lea_enr",
            "lea_schools",
            "lea_ps_ind",
            "lea_hbpolicy_ind",
            "lea_desegplan",
        ]
    ].drop_duplicates(subset=["leaid"])

    lea_base["lea_ps_ind"] = yes_no_to_bool(lea_base["lea_ps_ind"])
    lea_base["lea_hbpolicy_ind"] = yes_no_to_bool(lea_base["lea_hbpolicy_ind"])
    lea_base["lea_desegplan"] = yes_no_to_bool(lea_base["lea_desegplan"])

    school_rollup = (
        dim_school.groupby("leaid", dropna=False)
        .agg(
            schools_seeded=("combokey", "count"),
            school_enrollment_total=("total_enrollment", "sum"),
        )
        .reset_index()
    )

    return lea_base.merge(school_rollup, on="leaid", how="left")


def build_fact_courses(raw: RawTables, dim_school: pd.DataFrame) -> pd.DataFrame:
    ap = _cast_numeric(raw.advanced_placement, skip=set(KEYS + ["jj", "sch_apenr_ind", "sch_apsel"]))
    calc = _cast_numeric(raw.calculus, skip=set(KEYS + ["jj"]))
    cs = _cast_numeric(raw.computer_science, skip=set(KEYS + ["jj"]))
    ds = _cast_numeric(raw.data_science, skip=set(KEYS + ["jj"]))

    frame = dim_school[KEYS + ["total_enrollment"]].copy()

    ap_small = ap[["combokey", "sch_apenr_ind", "sch_apcourses", "tot_apenr_m", "tot_apenr_f"]].copy()
    ap_small["ap_offered"] = yes_no_to_bool(ap_small["sch_apenr_ind"])
    ap_small["ap_courses"] = to_numeric(ap_small["sch_apcourses"])
    ap_small["ap_students"] = ap_small[["tot_apenr_m", "tot_apenr_f"]].sum(axis=1, min_count=1)

    calc_small = calc[["combokey", "sch_mathclasses_calc", "tot_mathenr_calc_m", "tot_mathenr_calc_f"]].copy()
    calc_small["calculus_classes"] = to_numeric(calc_small["sch_mathclasses_calc"])
    calc_small["calculus_students"] = calc_small[["tot_mathenr_calc_m", "tot_mathenr_calc_f"]].sum(axis=1, min_count=1)

    cs_small = cs[["combokey", "sch_compclasses_csci", "tot_compenr_csci_m", "tot_compenr_csci_f"]].copy()
    cs_small["cs_classes"] = to_numeric(cs_small["sch_compclasses_csci"])
    cs_small["cs_students"] = cs_small[["tot_compenr_csci_m", "tot_compenr_csci_f"]].sum(axis=1, min_count=1)

    ds_small = ds[["combokey", "tot_dataenr_dsci_m", "tot_dataenr_dsci_f"]].copy()
    ds_small["data_science_students"] = ds_small[["tot_dataenr_dsci_m", "tot_dataenr_dsci_f"]].sum(axis=1, min_count=1)

    out = frame.merge(ap_small[["combokey", "ap_offered", "ap_courses", "ap_students"]], on="combokey", how="left")
    out = out.merge(calc_small[["combokey", "calculus_classes", "calculus_students"]], on="combokey", how="left")
    out = out.merge(cs_small[["combokey", "cs_classes", "cs_students"]], on="combokey", how="left")
    out = out.merge(ds_small[["combokey", "data_science_students"]], on="combokey", how="left")

    return out


def build_fact_discipline(raw: RawTables, dim_school: pd.DataFrame) -> pd.DataFrame:
    susp = _cast_numeric(raw.suspensions, skip=set(KEYS + ["jj"]))
    exp = _cast_numeric(raw.expulsions, skip=set(KEYS + ["jj"]))
    ref = _cast_numeric(raw.referrals, skip=set(KEYS + ["jj"]))

    out = dim_school[KEYS + ["total_enrollment"]].copy()

    s = pd.DataFrame({"combokey": susp["combokey"]})
    s["suspension_single_oos"] = sum_existing(susp, ["tot_discwodis_singoos_m", "tot_discwodis_singoos_f"])
    s["suspension_multi_oos"] = sum_existing(susp, ["tot_discwodis_multoos_m", "tot_discwodis_multoos_f"])
    s["suspension_iss"] = sum_existing(susp, ["tot_discwodis_iss_m", "tot_discwodis_iss_f"])
    s["days_missed"] = sum_existing(susp, ["tot_daysmissed_m", "tot_daysmissed_f"])

    e = pd.DataFrame({"combokey": exp["combokey"]})
    e["expulsion_with_services"] = sum_existing(exp, ["tot_discwodis_expwe_m", "tot_discwodis_expwe_f"])
    e["expulsion_without_services"] = sum_existing(exp, ["tot_discwodis_expwoe_m", "tot_discwodis_expwoe_f"])

    r = pd.DataFrame({"combokey": ref["combokey"]})
    r["referrals"] = sum_existing(ref, ["tot_discwodis_ref_m", "tot_discwodis_ref_f"])
    r["arrests"] = sum_existing(ref, ["tot_discwodis_arr_m", "tot_discwodis_arr_f"])

    out = out.merge(s, on="combokey", how="left")
    out = out.merge(e, on="combokey", how="left")
    out = out.merge(r, on="combokey", how="left")

    return out


def build_fact_digital_access(raw: RawTables, dim_school: pd.DataFrame) -> pd.DataFrame:
    net = raw.internet.copy()
    out = dim_school[KEYS + ["total_enrollment"]].merge(
        net[[
            "combokey",
            "sch_internet_fiber",
            "sch_internet_wifi",
            "sch_internet_schdev",
            "sch_internet_studdev",
            "sch_internet_wifiendev",
        ]],
        on="combokey",
        how="left",
    )

    out["has_fiber"] = yes_no_to_bool(out["sch_internet_fiber"])
    out["has_wifi"] = yes_no_to_bool(out["sch_internet_wifi"])
    out["school_devices_provided"] = yes_no_to_bool(out["sch_internet_schdev"])
    out["student_devices_provided"] = yes_no_to_bool(out["sch_internet_studdev"])
    out["wifi_enabled_devices"] = to_numeric(out["sch_internet_wifiendev"])

    keep = KEYS + [
        "total_enrollment",
        "has_fiber",
        "has_wifi",
        "school_devices_provided",
        "student_devices_provided",
        "wifi_enabled_devices",
    ]
    return out[keep]


def build_fact_supports(raw: RawTables, dim_school: pd.DataFrame) -> pd.DataFrame:
    sup = _cast_numeric(raw.supports, skip=set(KEYS + ["jj"]))
    out = dim_school[KEYS + ["total_enrollment"]].merge(
        sup[[
            "combokey",
            "sch_fteteach_tot",
            "sch_fteteach_cert",
            "sch_fteteach_notcert",
            "sch_ftecounselors",
            "sch_fteservices_nur",
            "sch_fteservices_psy",
            "sch_fteservices_soc",
            "sch_ftesecurity_leo",
            "sch_ftesecurity_gua",
        ]],
        on="combokey",
        how="left",
    )

    out["teachers_fte"] = out["sch_fteteach_tot"]
    out["teachers_certified_fte"] = out["sch_fteteach_cert"]
    out["teachers_not_certified_fte"] = out["sch_fteteach_notcert"]
    out["counselors_fte"] = out["sch_ftecounselors"]
    out["nurses_fte"] = out["sch_fteservices_nur"]
    out["psychologists_fte"] = out["sch_fteservices_psy"]
    out["social_workers_fte"] = out["sch_fteservices_soc"]
    out["security_law_enforcement_fte"] = out["sch_ftesecurity_leo"]
    out["security_guard_fte"] = out["sch_ftesecurity_gua"]

    keep = KEYS + [
        "total_enrollment",
        "teachers_fte",
        "teachers_certified_fte",
        "teachers_not_certified_fte",
        "counselors_fte",
        "nurses_fte",
        "psychologists_fte",
        "social_workers_fte",
        "security_law_enforcement_fte",
        "security_guard_fte",
    ]
    return out[keep]


def build_fact_representation(raw: RawTables, dim_school: pd.DataFrame) -> pd.DataFrame:
    gt = _cast_numeric(raw.gifted, skip=set(KEYS + ["jj", "sch_gt_ind"]))
    out = dim_school[
        KEYS + ["total_enrollment", "idea_enrollment", "ell_enrollment"]
    ].merge(
        gt[[
            "combokey",
            "sch_gt_ind",
            "tot_gtenr_m",
            "tot_gtenr_f",
            "sch_gtenr_idea_m",
            "sch_gtenr_idea_f",
            "sch_gtenr_el_m",
            "sch_gtenr_el_f",
        ]],
        on="combokey",
        how="left",
    )

    out["gifted_offered"] = yes_no_to_bool(out["sch_gt_ind"])
    out["gifted_students"] = sum_existing(out, ["tot_gtenr_m", "tot_gtenr_f"])
    out["gifted_idea_students"] = sum_existing(out, ["sch_gtenr_idea_m", "sch_gtenr_idea_f"])
    out["gifted_ell_students"] = sum_existing(out, ["sch_gtenr_el_m", "sch_gtenr_el_f"])

    keep = KEYS + [
        "total_enrollment",
        "idea_enrollment",
        "ell_enrollment",
        "gifted_offered",
        "gifted_students",
        "gifted_idea_students",
        "gifted_ell_students",
    ]
    return out[keep]


def metric_catalog() -> pd.DataFrame:
    rows = [
        ("ap_enrollment_rate", "(ap_students / total_enrollment) * 100", "total_enrollment", "Percent of students enrolled in AP."),
        ("calculus_enrollment_rate", "(calculus_students / total_enrollment) * 100", "total_enrollment", "Percent of students enrolled in calculus."),
        ("cs_enrollment_rate", "(cs_students / total_enrollment) * 100", "total_enrollment", "Percent of students enrolled in computer science."),
        ("discipline_event_rate", "(discipline_events / total_enrollment) * 100", "total_enrollment", "Suspension + expulsion + referral + arrest events per 100 students."),
        ("days_missed_per_student", "days_missed / total_enrollment", "total_enrollment", "Instructional days missed due to suspension per student."),
        ("support_index", "z(teachers_per_100 + counselors_per_100 + nurses_per_100 + psychologists_per_100 + social_workers_per_100)", "n/a", "Composite support staffing availability index."),
        ("digital_access_index", "mean(has_wifi, has_fiber, school_devices_provided, student_devices_provided)", "n/a", "Composite digital access availability indicator."),
        ("representation_gap_idea", "gifted_idea_share - idea_enrollment_share", "total_enrollment", "Difference between IDEA representation in gifted and overall enrollment."),
    ]
    return pd.DataFrame(rows, columns=["metric_name", "formula", "denominator", "notes"])


def materialize_curated_tables(conn: psycopg.Connection) -> dict[str, int]:
    raw = load_raw_tables(conn)
    dim_school = build_dim_school(raw)
    dim_lea = build_dim_lea(raw, dim_school)
    fact_courses = build_fact_courses(raw, dim_school)
    fact_discipline = build_fact_discipline(raw, dim_school)
    fact_digital = build_fact_digital_access(raw, dim_school)
    fact_supports = build_fact_supports(raw, dim_school)
    fact_representation = build_fact_representation(raw, dim_school)
    catalog = metric_catalog()

    replace_table(conn, "analysis", "dim_school", dim_school)
    replace_table(conn, "analysis", "dim_lea", dim_lea)
    replace_table(conn, "analysis", "fact_courses", fact_courses)
    replace_table(conn, "analysis", "fact_discipline", fact_discipline)
    replace_table(conn, "analysis", "fact_digital_access", fact_digital)
    replace_table(conn, "analysis", "fact_supports", fact_supports)
    replace_table(conn, "analysis", "fact_representation", fact_representation)
    replace_table(conn, "analysis", "metric_catalog", catalog)

    return {
        "dim_school": len(dim_school),
        "dim_lea": len(dim_lea),
        "fact_courses": len(fact_courses),
        "fact_discipline": len(fact_discipline),
        "fact_digital_access": len(fact_digital),
        "fact_supports": len(fact_supports),
        "fact_representation": len(fact_representation),
    }

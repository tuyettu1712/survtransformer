"""Seeded synthetic data with exactly the columns of schema.py.

How it works (mirrors what the data provider does on the real database):

1. Simulate a small *population* of customers with full dose histories 2022-01 -> 2026-10:
   multi-dose regimens timed from the regimen interval (B_4 ``interval_days``) plus a real
   delay (some early, most a little late, a long late tail), dropouts, brand switches,
   doses given elsewhere (entered at the next visit to the provider), yearly flu,
   package / single / hybrid buyers, prices and promotions, "returning" customers, and a
   dip around Tết.
2. ``weekly_doses`` (B_7) = weekly counts over the whole population.
3. Draw a stratified sample (cohort x age_bin x internal_region x customer_type, scaled-down
   version of brief step 2) -> ``sample_allocation`` (B_6) with weight = N_h / n_h, and the
   ``customer`` / ``dose_history`` rows of the sampled customers.

``generate()`` returns the tables with the spec columns (schema.py). ``write()`` writes
``dose_history`` the way the data provider delivers it (data_spec "delivery notes of the data provider for B_2"), so the
loader's mapping is exercised on every run.

``processed_tables()`` gives the cleaned part 2 tables (with the flag columns of clause 2.3) and the
shared inputs of part 3 (vaccine_disease, visits, spells, candidates); ``main`` writes them to
``data/synthetic/processed/`` with the same names and columns as ``data/processed/`` (clause 1.4).

Two more files, ``geography_customer`` and ``geography_dose`` (see geography.py), give the province and
geography_region of each customer and dose, outside the tables of the data contract.

All names (vaccines, centers, provinces, regions) are made up. Run:
``uv run python -m schedpred.synth [--out DIR] [--format parquet|csv.gz]``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import config, geography, groups, schema

DAY = pd.Timedelta(days=1)
Y = 365

# --- Made-up catalogue -----------------------------------------------------


@dataclass(frozen=True)
class Regimen:
    regimen_id: int
    diseases: str
    products: tuple[tuple[int, str, float], ...]  # (vaccine_id, name, list price VND); first = regimen product
    intervals: tuple[int | None, ...]  # B_4 interval_days per dose row (days to the next dose); None on the last
    min_age_days: int
    max_age_days: tuple[int, ...]  # per dose
    start_age_days: int  # typical age at dose 1 (catch-up starts later)
    uptake_child: float  # probability a child customer takes it
    uptake_adult: float
    boosters: tuple[int, ...] = ()  # dose numbers that are boosters
    yearly: bool = False
    female_factor: float = 1.0  # uptake multiplier for women (HPV)
    last_use_date: str | None = None  # the regimen is in use until this day (None: still in use)
    created_at: str = "2019-06-01"

    @property
    def n_doses(self) -> int:
        return len(self.intervals)


REGIMENS: tuple[Regimen, ...] = (
    Regimen(101, "Diphtheria | Tetanus | Pertussis | Polio | Hib | Hepatitis B",
            ((1001, "HEXA-A", 1_050_000), (1002, "HEXA-B", 980_000)),
            (30, 30, 300, None), 42, (7 * Y,) * 4, 60, 0.80, 0.0, boosters=(4,)),
    Regimen(102, "Rotavirus", ((1011, "ROTA-ORAL", 830_000),), (30, None), 42, (105, 240), 60, 0.60, 0.0),
    Regimen(103, "Pneumococcal", ((1021, "PCV-A", 1_200_000), (1022, "PCV-B", 1_150_000)),
            (30, 30, 270, None), 42, (5 * Y,) * 4, 70, 0.55, 0.05, boosters=(4,)),
    Regimen(104, "Measles | Mumps | Rubella", ((1031, "MMR-TRI", 450_000),), (90, None), 270, (50 * Y,) * 2,
            365, 0.60, 0.05),
    Regimen(105, "Varicella", ((1041, "VARI-ONE", 900_000),), (90, None), 365, (50 * Y,) * 2, 380, 0.50, 0.08),
    Regimen(106, "Hepatitis A", ((1051, "HEPA-KID", 600_000),), (180, None), 365, (18 * Y,) * 2, 400, 0.35, 0.0),
    Regimen(107, "Meningococcal", ((1061, "MENI-BC", 1_000_000),), (60, None), 180, (50 * Y,) * 2, 270, 0.30, 0.05),
    Regimen(108, "Influenza", ((1071, "FLU-QA", 350_000), (1072, "FLU-QB", 330_000)), (None,), 180, (120 * Y,),
            210, 0.55, 0.40, yearly=True),
    Regimen(109, "HPV", ((1081, "HPV-NINE", 2_900_000),), (60, 120, None), 9 * Y, (45 * Y,) * 3, 12 * Y, 0.0, 0.10,
            female_factor=3.0),
    Regimen(110, "Hepatitis B", ((1091, "HEPB-ADULT", 250_000),), (30, 150, None), 18 * Y, (120 * Y,) * 3,
            25 * Y, 0.0, 0.12),
    Regimen(111, "Japanese encephalitis", ((1101, "JE-LIVE", 700_000),), (30, None), 270, (50 * Y,) * 2, 300,
            0.30, 0.02),
    # Retired regimen: replaced by 101 at the start of 2023, still in the history of older customers.
    Regimen(112, "Diphtheria | Tetanus | Pertussis | Polio | Hib", ((1111, "PENTA-OLD", 800_000),),
            (30, 30, None), 42, (7 * Y,) * 3, 60, 0.0, 0.0, last_use_date="2022-12-31", created_at="2015-03-01"),
)
REGIMEN_BY_ID = {r.regimen_id: r for r in REGIMENS}
OLD_REGIMEN_UNTIL = pd.Timestamp("2022-12-31")  # 112 used instead of 101 for some starts before this

GEO_REGIONS = ("geo_north", "geo_central", "geo_highland", "geo_south")
GEO_SHARE = (0.38, 0.17, 0.07, 0.38)
INTERNAL_REGIONS = {"geo_north": "int_1", "geo_central": "int_2", "geo_highland": "int_2", "geo_south": "int_3"}
PROVINCES = {g: [f"Province {g[4:].title()} {i}" for i in range(1, 5)] for g in GEO_REGIONS}
CENTERS = {g: [f"C{gi}{i:02d}" for i in range(1, 9 if g in ("geo_north", "geo_south") else 4)]
           for gi, g in enumerate(GEO_REGIONS, start=1)}
# A center opened during the data period: only used as an injection center after it opened.
NEW_CENTERS = {"C109": ("geo_north", pd.Timestamp("2025-03-01"))}
CENTER_REGION = {c: g for g, cs in CENTERS.items() for c in cs} | {c: g for c, (g, _) in NEW_CENTERS.items()}
PAYMENT_METHODS = ("cash", "card", "transfer", "e_wallet")
CALL_OUTCOMES = ("answered_confirmed", "answered_rescheduled", "refused", "no_answer")


def _promo_weeks() -> list[pd.Timestamp]:
    """Promotion weeks (Mondays): 2 weeks from the first Monday of March, June and September."""
    weeks = []
    for year in range(2021, 2028):
        for month in (3, 6, 9):
            first = pd.Timestamp(year=year, month=month, day=1)
            monday = first + pd.Timedelta(days=(7 - first.weekday()) % 7)
            weeks += [monday, monday + pd.Timedelta(days=7)]
    return weeks


PROMO_WEEKS = tuple(_promo_weeks())
_PROMO_SET = frozenset(PROMO_WEEKS)
_PROMO_STARTS = tuple(PROMO_WEEKS[::2])


def in_promo(d: pd.Timestamp) -> bool:
    return (d - pd.Timedelta(days=d.weekday())).normalize() in _PROMO_SET

# Fixed public holidays (month, day) other than Tết, plus Hùng Kings' day (lunar, listed).
SOLAR_HOLIDAYS = {(1, 1): "New Year", (4, 30): "Reunification Day", (5, 1): "Labour Day",
                  (9, 2): "National Day", (9, 1): "National Day"}
HUNG_KINGS = ("2021-04-21", "2022-04-10", "2023-04-29", "2024-04-18", "2025-04-07", "2026-04-26",
              "2027-04-16")


@dataclass
class SynthParams:
    seed: int = config.SEED
    n_population: int = 20_000
    n_sample: int = 2_000
    # Scaled-down versions of n_min_cell / n_min_group (data_spec Parameters).
    n_min_cell: int = 4
    n_min_group: int = 40
    child_share: float = 0.58
    package_share: float = 0.35
    returning_share: float = 0.12  # of customers first seen before mid-2023
    external_rate: float = 0.06
    late_rate: float = 0.15
    tet_dip: float = 0.75  # share of visits in the Tết window that get pushed after Tết
    history_start: pd.Timestamp = config.HISTORY_START
    data_end: pd.Timestamp = config.DATA_END


# --- Helpers ---------------------------------------------------------------


def _tet_shift(d: pd.Timestamp, rng: np.random.Generator, p: float) -> pd.Timestamp:
    """Push a visit that falls in [Tết - 10d, Tết + 6d] to after the holiday, with prob p."""
    tet = config.TET_DATES.get(d.year)
    if tet is None:
        return d
    if tet - 10 * DAY <= d <= tet + 6 * DAY and rng.random() < p:
        return tet + int(rng.integers(7, 21)) * DAY
    return d


def _draw_first_visit(rng: np.random.Generator, n: int, p: SynthParams) -> np.ndarray:
    """First-visit dates with a mild upward trend and a dip around Tết (rejection sampling)."""
    start, end = p.history_start, p.data_end
    span = (end - start).days
    out: list[pd.Timestamp] = []
    while len(out) < n:
        k = (n - len(out)) * 2
        u = rng.random(k)
        days = (np.sqrt(0.5 + u * 1.5) - np.sqrt(0.5)) / (np.sqrt(2.0) - np.sqrt(0.5)) * span
        cand = start + pd.to_timedelta(days.astype(int), unit="D")
        for d in cand:
            tet = config.TET_DATES.get(d.year)
            if tet is not None and tet - 10 * DAY <= d <= tet + 6 * DAY and rng.random() < p.tet_dip:
                continue
            out.append(d)
            if len(out) == n:
                break
    return np.array(out, dtype="datetime64[ns]")


def _ts(d: pd.Timestamp, rng: np.random.Generator) -> pd.Timestamp:
    return d + pd.Timedelta(seconds=int(rng.integers(7 * 3600, 20 * 3600)))


def _delay(rng: np.random.Generator, interval: int, late_rate: float) -> int:
    """Days between the regimen reference date (prev + interval_days) and the real visit."""
    if rng.random() < 0.12:  # a little early
        return -int(rng.integers(0, max(1, min(7, interval // 4)) + 1))
    d = int(rng.gamma(1.4, 6))
    if rng.random() < late_rate:
        d += int(rng.gamma(1.3, 40))
    return d


# --- Population simulation ---------------------------------------------------


def _simulate_customers(rng: np.random.Generator, p: SynthParams) -> pd.DataFrame:
    n = p.n_population
    ids = [f"K{i:07d}" for i in range(1, n + 1)]
    first_visit = pd.to_datetime(_draw_first_visit(rng, n, p))
    is_child = rng.random(n) < p.child_share
    # Children: mostly infants at first visit; some toddlers / school age.
    child_age = np.where(
        rng.random(n) < 0.7, rng.integers(42, 120, n),
        np.where(rng.random(n) < 0.6, rng.integers(180, 4 * Y, n), rng.integers(4 * Y, 17 * Y, n)),
    )
    adult_age = rng.integers(18 * Y, 80 * Y, n)
    age_days = np.where(is_child, child_age, adult_age)
    birth = first_visit - pd.to_timedelta(age_days, unit="D")
    region = rng.choice(GEO_REGIONS, n, p=GEO_SHARE)
    home_center = [CENTERS[g][rng.integers(len(CENTERS[g]))] for g in region]
    province = [PROVINCES[g][rng.integers(len(PROVINCES[g]))] for g in region]
    package_mode = rng.random(n) < np.where(is_child, p.package_share * 1.3, p.package_share * 0.5)
    # Customer-level dropout propensity per dose.
    drop = np.clip(rng.beta(1.2, 12, n) * np.where(package_mode, 0.5, 1.2) * np.where(is_child, 1.0, 1.6), 0, 0.8)
    loyalty = rng.beta(2, 2, n)  # how likely to start later regimens
    # Returning (project rules 8f/8m): came before the window, silent for 2 years, back after the origin.
    returning = (first_visit < pd.Timestamp("2023-06-01")) & (rng.random(n) < p.returning_share)
    profile_created = first_visit - pd.to_timedelta(rng.integers(0, 30, n), unit="D")
    return pd.DataFrame({
        "customer_id": ids, "birth_date": birth.normalize(), "sex": rng.choice(config.SEXES, n),
        "province_name": province, "home_geo_region": region, "home_center": home_center,
        "is_child": is_child, "package_mode": package_mode, "drop": drop, "loyalty": loyalty,
        "returning": returning, "first_visit_target": first_visit.normalize(),
        "profile_created_at": profile_created + pd.to_timedelta(rng.integers(8 * 3600, 18 * 3600, n), unit="s"),
    })


def _plan(c, rng: np.random.Generator) -> list[tuple[Regimen, pd.Timestamp]]:
    """Regimens a customer starts, with the start date of each."""
    fv = c.first_visit_target
    female = c.sex == "F"
    plan: list[tuple[Regimen, pd.Timestamp]] = []
    for r in REGIMENS:
        uptake = r.uptake_child if c.is_child else r.uptake_adult
        if female:
            uptake = min(1.0, uptake * r.female_factor)
        if rng.random() >= uptake:
            continue
        start = max(c.birth_date + r.start_age_days * DAY, fv, c.birth_date + r.min_age_days * DAY)
        if (start - c.birth_date).days > r.max_age_days[0]:
            continue
        if start > fv:  # a later regimen: needs loyalty, comes with some delay
            if rng.random() > 0.35 + 0.6 * c.loyalty:
                continue
            start = start + int(rng.gamma(1.5, 12)) * DAY
            # Promotions pull regimen starts forward or back into the promotion weeks (8n).
            nxt = next((w for w in _PROMO_STARTS if w >= start), None)
            if nxt is not None and (nxt - start).days <= 30 and rng.random() < 0.4:
                start = nxt + int(rng.integers(0, 12)) * DAY
        if r.regimen_id == 101 and start <= OLD_REGIMEN_UNTIL and rng.random() < 0.4:
            r = REGIMEN_BY_ID[112]
        plan.append((r, start))
    if not plan or min(s for _, s in plan) > fv:
        # Everyone gets at least one dose on the first visit.
        age_fv = (fv - c.birth_date).days
        options = [r for r in REGIMENS if r.last_use_date is None and (r.uptake_child if c.is_child else r.uptake_adult) > 0
                   and r.max_age_days[0] >= age_fv >= r.min_age_days]
        r = options[rng.integers(len(options))] if options else REGIMEN_BY_ID[108]
        plan = [(r, fv)] + [(q, s) for q, s in plan if q is not r]
    if c.returning:  # the visit that brings them back, after the origin
        back = config.FIRST_FORECAST_DAY + int(rng.integers(0, 330)) * DAY
        plan.append((REGIMEN_BY_ID[108], back))
    return plan


def _simulate_doses(
    cust: pd.DataFrame, rng: np.random.Generator, p: SynthParams
) -> tuple[pd.DataFrame, dict[str, pd.Timestamp]]:
    """Dose rows (spec columns) for the population, and the first package-contract date per customer."""
    rows: list[dict] = []
    first_contract: dict[str, pd.Timestamp] = {}
    dose_seq = 0
    end = p.data_end
    gap_lo, gap_hi = config.ACTIVE_WINDOW

    for c in cust.itertuples(index=False):
        fv = c.first_visit_target
        contracts: list[tuple[str, pd.Timestamp]] = []
        package_until = fv + Y * DAY if c.package_mode else None
        later_package = (not c.package_mode) and rng.random() < 0.15

        def silent(d: pd.Timestamp) -> bool:  # returning customers do nothing in the active window
            return c.returning and gap_lo <= d <= gap_hi

        for plan_no, (r, start) in enumerate(_plan(c, rng), start=1):
            instances = [start]
            if r.yearly:
                s = start
                while True:
                    s = s + int(rng.integers(330, 420)) * DAY
                    if s > end or rng.random() > (0.55 if c.is_child else 0.4):
                        break
                    instances.append(s)
            for inst_no, inst_start in enumerate(instances, start=1):
                if inst_start > end or silent(inst_start):
                    continue
                # Payment for this regimen instance.
                if c.package_mode and inst_start <= package_until and inst_no == 1:
                    pay = "package"
                    if not contracts:
                        contracts.append((f"P{c.customer_id[1:]}01", fv))
                    package_id, contract_date = contracts[0]
                elif later_package and inst_start > fv and inst_no == 1 and rng.random() < 0.5:
                    pay = "package"
                    contracts.append((f"P{c.customer_id[1:]}{len(contracts) + 1:02d}", inst_start))
                    package_id, contract_date = contracts[-1]
                else:
                    pay, package_id, contract_date = "single", None, None
                product = r.products[0] if len(r.products) == 1 or rng.random() < 0.7 else r.products[1]
                # dose_center_id = center where the regimen instance was created (project rules 8l).
                center = c.home_center if rng.random() < 0.9 else CENTERS[c.home_geo_region][
                    rng.integers(len(CENTERS[c.home_geo_region]))]
                inst = {"customer_id": c.customer_id, "regimen": r, "pay": pay, "package_id": package_id,
                        "contract_date": contract_date,
                        "center": center, "pr_id": f"PR{c.customer_id[1:]}-{r.regimen_id}-{plan_no}-{inst_no}"}
                prev_date: pd.Timestamp | None = None
                slot_created: pd.Timestamp | None = None  # schedule row created ahead of the dose
                pending_external: dict | None = None  # entered at the next visit to the provider
                for k in range(1, r.n_doses + 1):
                    dose_seq += 1
                    if k == 1:
                        date = inst_start
                    else:
                        interval = r.intervals[k - 2]
                        date = prev_date + (interval + _delay(rng, interval, p.late_rate)) * DAY
                    date = _tet_shift(date, rng, p.tet_dip)
                    dropped = k > 1 and rng.random() < c.drop
                    too_old = (date - c.birth_date).days > r.max_age_days[k - 1]
                    not_yet = date > end
                    if dropped or too_old or not_yet or silent(date):
                        if slot_created is not None:  # a slot was created ahead and never used
                            rows.append(_row(inst, k, f"D{dose_seq:09d}", product, rng,
                                             status=_unused_status(pay, prev_date, r, k, end, not_yet, rng),
                                             created=slot_created,
                                             due=prev_date + (r.intervals[k - 2] or 0) * DAY))
                        break
                    can_be_external = c.is_child and 1 < k < r.n_doses and not c.returning
                    if can_be_external and rng.random() < p.external_rate:
                        pending_external = {"k": k, "dose_id": f"D{dose_seq:09d}", "date": date}
                        slot_created = None
                        prev_date = date
                        continue
                    if k > 1 and len(r.products) > 1 and rng.random() < 0.1:  # brand switch
                        product = r.products[1] if product == r.products[0] else r.products[0]
                    if pending_external is not None:
                        # The customer tells the provider about the external dose at this visit.
                        rows.append(_row(inst, pending_external["k"], pending_external["dose_id"], r.products[0],
                                         rng, status="external", created=date,
                                         completed=pending_external["date"]))
                        pending_external = None
                    created = slot_created if slot_created is not None else date
                    rows.append(_row(inst, k, f"D{dose_seq:09d}", product, rng,
                                     status="completed" if rng.random() > 0.004 else "refunded",
                                     created=created, completed=date))
                    prev_date = date
                    # Next slot created on the day of this dose (always for packages).
                    slot_created = date if (k < r.n_doses and (pay == "package" or rng.random() < 0.85)) else None
        if contracts:
            first_contract[c.customer_id] = min(d for _, d in contracts)

    df = pd.DataFrame(rows)
    for col in ("completed_on", "expected_date", "schedule_created_at", "recorded_at", "schedule_updated_at",
                "status_updated_at", "prescribed_date", "sms_sent_at"):
        df[col] = pd.to_datetime(df[col])
    for col in ("list_price", "discount_amount", "patient_pay", "package_discount_pct", "package_discount_amount"):
        df[col] = pd.to_numeric(df[col])
    df["price_source"] = df.price_source.astype(str)
    return df, first_contract


def _unused_status(pay, prev_date, r, k, end, not_yet, rng) -> str:
    due = prev_date + (r.intervals[k - 2] or 0) * DAY
    if not_yet:
        return "open"
    if pay == "package" and rng.random() < 0.3:
        return "cancelled" if rng.random() < 0.85 else "swapped"
    if (end - due).days > 365 and rng.random() < 0.6:
        return "closed"
    return "open"


def _row(inst: dict, k: int, dose_id: str, product, rng, *, status: str, created: pd.Timestamp,
         completed: pd.Timestamp | None = None, due: pd.Timestamp | None = None) -> dict:
    """One B_2 row with the spec columns."""
    r: Regimen = inst["regimen"]
    vaccine_id, name, price = product
    center = inst["center"]
    region = CENTER_REGION[center]
    given = completed is not None
    external = status == "external"
    pay = inst["pay"]
    created_ts = _ts(created, rng) - pd.Timedelta(hours=1) if given and created >= completed else _ts(created, rng)

    # Price (project rules 8n): packages are priced by the contract, singles by the invoice.
    if external:
        price_source = "none"
    elif pay == "package":
        price_source = "contract"
    elif given:
        price_source = rng.choice(["invoice_session", "invoice_date", "none"], p=[0.9, 0.07, 0.03])
    else:
        price_source = "none"
    if price_source == "none":
        list_price = discount = None
    else:
        list_price = float(price)
        if pay == "package":  # contract price: deeper discount if signed during a promotion
            rate = 0.15 if in_promo(inst["contract_date"]) else 0.10
        elif completed is not None and in_promo(completed) and rng.random() < 0.7:
            rate = 0.15
        else:
            rate = 0.05 if rng.random() < 0.2 else 0.0
        discount = float(round(price * rate))
    day = completed if given else (due if due is not None else created)

    # Injection center (project rules 8l): the center of the injection invoice line, matched for
    # package doses too (their price still comes from the contract); unmatched or not given ->
    # the center of the regimen; empty for external doses. Regions follow it. Buying a package
    # at one center and injecting at another is rare.
    if pay == "package":
        invoice_matched = given and rng.random() < 0.97
        moves = 0.03
    else:
        invoice_matched = price_source in ("invoice_session", "invoice_date")
        moves = 0.10
    if external:
        injection = None
    elif invoice_matched and rng.random() < moves:
        pool = [x for x in CENTERS[region] if x != center]
        pool += [x for x, (g, opened) in NEW_CENTERS.items() if g == region and completed >= opened]
        injection = pool[rng.integers(len(pool))] if pool else center
    else:
        injection = center
    region = CENTER_REGION[injection or center]
    place = injection or center

    row = {
        "dose_id": dose_id, "customer_id": inst["customer_id"], "regimen_id": r.regimen_id, "dose_no": k,
        "recommended_interval_days": r.intervals[k - 1] if r.intervals[k - 1] is not None else pd.NA,
        "vaccine_id": vaccine_id, "vaccine_name": name, "disease_list": r.diseases,
        "expected_date": completed if given else day + int(rng.integers(0, 30)) * DAY,
        "schedule_created_at": created_ts, "recorded_at": created_ts,
        "schedule_updated_at": _ts(min(day, config.DATA_END), rng),
        "completed_on": completed, "source": "external" if external else "internal",
        "status": status, "status_updated_at": _ts(min(day, config.DATA_END), rng),
        "center_id": center, "injection_center_id": injection,
        "internal_region": INTERNAL_REGIONS[region],
        "center_province": _province(place),
        # From the dose row (IsGoi / HopDongID); empty for external doses (8l).
        "payment_type": None if external else pay, "package_id": inst["package_id"] if not external else None,
        "list_price": list_price, "discount_amount": discount,
        "patient_pay": None if list_price is None else list_price - discount, "price_source": price_source,
        "max_age_days": r.max_age_days[k - 1], "min_age_days": r.min_age_days,
        "is_booster": int(k in r.boosters), "patient_regimen_id": inst["pr_id"],
        "package_discount_pct": rate * 100 if price_source == "contract" else pd.NA,
        "package_discount_amount": discount if price_source == "contract" else pd.NA,
    }
    if given and not external:
        row.update({
            "qty": 1.0, "unit_id": 1, "payment_method": PAYMENT_METHODS[rng.integers(len(PAYMENT_METHODS))],
            "is_after_hours": bool(rng.random() < 0.08), "room_id": int(rng.integers(1, 6)),
            "is_mobile_room": bool(rng.random() < 0.02), "is_reserved": bool(rng.random() < 0.05),
            "days_to_expiry": int(rng.integers(60, 700)), "prescribed_date": completed,
            "doctor_id": f"DR{rng.integers(1, 200):03d}", "counter_id": int(rng.integers(1, 40)),
            "sms_sent_at": _ts(completed - 2 * DAY, rng) if created < completed - 2 * DAY else pd.NaT,
        })
    return row


# --- Tables ----------------------------------------------------------------


def regimen_table() -> pd.DataFrame:
    """B_4: one row per regimen x dose."""
    rows = []
    for r in REGIMENS:
        for k in range(1, r.n_doses + 1):
            rows.append({
                "regimen_id": r.regimen_id, "dose_no": k, "n_doses": r.n_doses, "product_id": r.products[0][0],
                "disease_list": r.diseases, "interval_days": r.intervals[k - 1],
                "interval_type": 1 if r.intervals[k - 1] is not None else pd.NA,
                "min_age_days": r.min_age_days, "max_age_days": r.max_age_days[k - 1],
                "regimen_first_use_date": pd.Timestamp(r.created_at), "regimen_last_use_date": pd.Timestamp(r.last_use_date) if r.last_use_date else pd.NaT,
                "regimen_created_at": pd.Timestamp(r.created_at) + pd.Timedelta(hours=9),
            })
    return pd.DataFrame(rows)


def _province(center: str) -> str:
    g = CENTER_REGION[center]
    return PROVINCES[g][int(center[-2:]) % len(PROVINCES[g])]


def center_table() -> pd.DataFrame:
    """B_8: one row per center."""
    return pd.DataFrame([
        {"center_id": c, "center_province": _province(c), "internal_region": INTERNAL_REGIONS[g],
         "opened_date": NEW_CENTERS[c][1] if c in NEW_CENTERS else pd.Timestamp("2018-01-01")
         + pd.Timedelta(days=37 * int(c[-2:])), "closed_date": pd.NaT}
        for c, g in CENTER_REGION.items()
    ])


def _customer_table(cust: pd.DataFrame, doses: pd.DataFrame, first_contract: dict, rng) -> pd.DataFrame:
    internal = doses[(doses.source == "internal") & doses.completed_on.notna()]
    first_visit = internal.groupby("customer_id").completed_on.min()
    single = internal[internal.payment_type == "single"].groupby("customer_id").completed_on.min()
    out = cust[["customer_id", "birth_date", "sex", "province_name",
                "profile_created_at"]].copy()
    out["first_visit_date"] = out.customer_id.map(first_visit)
    out["first_package_date"] = out.customer_id.map(pd.Series(first_contract, dtype="datetime64[ns]"))
    out["first_single_date"] = out.customer_id.map(single)

    # Households: consecutive customers grouped into households of 1-3 profiles.
    sizes = rng.choice([1, 2, 3], size=len(out), p=[0.6, 0.28, 0.12])
    hh = np.repeat(np.arange(len(out)), sizes)[: len(out)]
    out["household_id"] = [f"H{h:07d}" for h in hh]
    out["household_size"] = out.groupby("household_id").customer_id.transform("size")

    n = len(out)
    out["created_via_web"] = rng.random(n) < 0.2
    out["nationality"] = np.where(rng.random(n) < 0.98, "VN", "OTHER")
    out["occupation_code"] = rng.integers(1, 30, n)
    out["is_anonymous"] = False
    out["is_expected_birth"] = False
    out["pregnancy_weeks"] = pd.NA
    gest = np.where(cust.is_child & (rng.random(n) < 0.5), rng.integers(34, 42, n), -1)
    out["gestational_age_at_birth"] = pd.Series(gest, index=out.index).where(gest > 0)
    return out


def _strata(customer: pd.DataFrame, doses: pd.DataFrame) -> pd.DataFrame:
    """Strata of every customer in the sampling frame (B_6 rules), indexed by customer_id."""
    act = groups.provider_activity(doses)
    window = act[act.date.between(config.SAMPLE_START, config.SAMPLE_END)]
    entry = window.sort_values(["customer_id", "date"]).groupby("customer_id").first()
    active = act[act.date.between(*config.ACTIVE_WINDOW)].groupby("customer_id").size() > 0
    first_row = act.groupby("customer_id").date.min()

    c = customer.set_index("customer_id").loc[entry.index]
    first_seen = c.first_visit_date.fillna(first_row.reindex(entry.index))
    df = pd.DataFrame({
        "cohort": groups.cohort(first_seen, active.reindex(entry.index, fill_value=False)),
        "age_bin": groups.age_bin(c.birth_date, entry.date),
        "internal_region": entry.center_id.map(CENTER_REGION).map(INTERNAL_REGIONS).astype("string"),  # injection center (8l)
        # Lifetime type, strata only (project rules 8g2).
        "customer_type": groups.customer_type_at(c.first_package_date, c.first_single_date, config.SAMPLE_END),
    }, index=entry.index)
    df["strata_id"] = groups.strata_id(df.cohort, df.age_bin, df.internal_region, df.customer_type)
    return df


def _allocate(N_h: pd.Series, df: pd.DataFrame, p: SynthParams) -> pd.Series:
    """Brief step 2 (d)-(e), scaled: proportional, small cells taken whole, every group >= n_min_group."""
    total = N_h.sum()
    n_h = np.maximum(np.round(p.n_sample * N_h / total), 1).astype(int)
    n_h = np.where(N_h < p.n_min_cell, N_h, np.maximum(n_h, p.n_min_cell))
    n_h = pd.Series(np.minimum(n_h, N_h), index=N_h.index)
    for dim in ("cohort", "age_bin", "internal_region", "customer_type"):
        key = df.loc[N_h.index, dim]
        for _, idx in key.groupby(key).groups.items():
            have, cap = n_h[idx].sum(), N_h[idx].sum()
            wanted = min(p.n_min_group, cap)
            if have < wanted:
                n_h[idx] = np.minimum(np.ceil(n_h[idx] * wanted / have), N_h[idx]).astype(int)
    return n_h


def _sample(strata: pd.DataFrame, p: SynthParams) -> tuple[pd.DataFrame, pd.Index]:
    N_h = strata.groupby("strata_id").size()
    cells = strata.groupby("strata_id")[["cohort", "age_bin", "internal_region", "customer_type"]].first()
    n_h = _allocate(N_h, cells, p)
    # Fixed pseudo-random order per cell (stands in for FARM_FINGERPRINT(customer_id + seed)).
    order = pd.util.hash_pandas_object(strata.index.to_series() + str(p.seed), index=False)
    ranked = strata.assign(_order=order.to_numpy()).sort_values("_order")
    ranked["_rank"] = ranked.groupby("strata_id").cumcount()
    picked = ranked.index[ranked._rank.to_numpy() < ranked.strata_id.map(n_h).to_numpy()]

    alloc = cells.copy()
    alloc["N_h"] = N_h
    alloc["pct_population"] = N_h / N_h.sum() * 100
    alloc["n_h"] = n_h
    alloc["pct_sample"] = n_h / n_h.sum() * 100
    alloc["weight"] = N_h / n_h
    return alloc.reset_index(), picked


def _weekly_doses(doses: pd.DataFrame, customer: pd.DataFrame) -> pd.DataFrame:
    """B_7 over the whole population: every internal dose with completed_on, refunds included (8h)."""
    d = doses[(doses.source == "internal") & doses.completed_on.notna()].copy()
    c = customer.set_index("customer_id")
    d = d.join(c[["birth_date", "first_package_date", "first_single_date", "first_visit_date"]], on="customer_id")
    d["week_start"] = groups.week_start(d.completed_on)
    d["age_bin"] = groups.age_bin(d.birth_date, d.completed_on).to_numpy()
    d["customer_type"] = groups.customer_type_at(d.first_package_date, d.first_single_date, d.completed_on).to_numpy()
    d["first_visit_week"] = groups.week_start(d.first_visit_date)
    d["had_appointment"] = (d.schedule_created_at.dt.normalize() < d.completed_on).astype(int)
    d["is_regimen_start"] = (d.dose_no == 1).astype(int)
    d["discounted"] = (d.discount_amount > 0).astype(int)
    keys = list(schema.WEEKLY_DOSES.key)
    out = d.groupby(keys, dropna=False).agg(
        doses=("dose_id", "size"),
        doses_discounted=("discounted", "sum"),
        discount_total=("discount_amount", "sum"),
        list_price_total=("list_price", "sum"),
        customers=("customer_id", "nunique"),
    ).reset_index()
    visits = (d.drop_duplicates(["customer_id", "completed_on", "injection_center_id"])
                .groupby(keys, dropna=False).size().rename("visits").reset_index())
    return out.merge(visits, on=keys, how="left")


def calendar_week() -> pd.DataFrame:
    """B_3 with an approximate holiday calendar (the data provider delivers the official one)."""
    weeks = pd.date_range(config.CALENDAR_START, config.CALENDAR_END, freq="W-MON")
    tets = pd.Series(sorted(config.TET_DATES.values()))
    tet_mondays = groups.week_start(tets)
    rows = []
    hung = {pd.Timestamp(d) for d in HUNG_KINGS}
    for ws in weeks:
        nearest = int(np.argmin(np.abs((tets - ws).dt.days)))
        tet = tets[nearest]
        days = pd.date_range(ws, periods=7)
        tet_off = [d for d in days if tet - 2 * DAY <= d <= tet + 4 * DAY and d.weekday() < 5]
        names, hol = [], 0
        for d in days:
            name = SOLAR_HOLIDAYS.get((d.month, d.day)) or ("Hung Kings" if d in hung else None)
            if name:
                names.append(name)
                hol += d.weekday() < 5
        if tet_off:
            names.insert(0, "Tet")
        iso = ws.isocalendar()
        rows.append({
            "week_start": ws, "iso_year": iso.year, "iso_week": iso.week,
            "month": (ws + 3 * DAY).month, "tet_date": tet,
            "weeks_to_tet": (ws - tet_mondays[nearest]).days // 7,
            "tet_days_in_week": len(tet_off), "holiday_days_in_week": hol,
            "holiday_names": config.DISEASE_SEP.join(dict.fromkeys(names)) or pd.NA,
        })
    return pd.DataFrame(rows)


def _callcenter(doses: pd.DataFrame, rng) -> pd.DataFrame:
    slots = doses[(doses.source == "internal") & (doses.dose_no > 1)]
    slots = slots.sample(frac=0.3, random_state=int(rng.integers(1 << 31)))
    when = slots.schedule_created_at + pd.to_timedelta(rng.integers(20, 60, len(slots)), unit="D")
    outcome = rng.choice(CALL_OUTCOMES, len(slots), p=[0.45, 0.2, 0.1, 0.25])
    new_date = (when.dt.normalize() + pd.to_timedelta(rng.integers(1, 21, len(slots)), unit="D")).where(
        outcome == "answered_rescheduled")
    out = pd.DataFrame({"customer_id": slots.customer_id, "dose_id": slots.dose_id, "call_datetime": when,
                        "call_outcome": outcome, "new_appointment_date": new_date})
    return out[out.call_datetime <= config.DATA_END + DAY].reset_index(drop=True)


def synthetic_province_reference() -> pd.DataFrame:
    """Reference table for the made-up provinces: each province is its own "new" province.

    Columns as in ``geography.province_reference()``; the region is the made-up geographic region.
    """
    rows = [{"old_province": prov, "new_province": prov, "geography_region": g,
             "region_status": "synthetic"} for g, provs in PROVINCES.items() for prov in provs]
    return pd.DataFrame(rows)


def _geography_tables(customer: pd.DataFrame, dose_history: pd.DataFrame, center: pd.DataFrame,
                      home_center: pd.Series) -> dict[str, pd.DataFrame]:
    """geography_customer and geography_dose of the sample (no random numbers are drawn here).

    ``home_center``: customer_id -> the center where the simulated customer registered.
    """
    ref = synthetic_province_reference()
    registered = customer[["customer_id", "province_name"]].assign(
        center_id=customer.customer_id.map(home_center))
    return {
        "geography_customer": geography.build_geography_customer(registered, center, ref),
        "geography_dose": geography.build_geography_dose(
            dose_history, center, ref, dose_center_column="center_id"),
    }


def _conform(df: pd.DataFrame, table: schema.Table) -> pd.DataFrame:
    """Exactly the schema columns, in order, with schema dtypes."""
    out = pd.DataFrame(index=df.index)
    for col in table.columns:
        s = df[col.name] if col.name in df else pd.Series(pd.NA, index=df.index)
        if col.spec_type in schema.DATE_TYPES:
            s = pd.to_datetime(s)
            if col.spec_type == "DATE":
                s = s.dt.normalize()
        out[col.name] = s.astype(col.dtype)
    return out.reset_index(drop=True)


def generate(params: SynthParams | None = None) -> dict[str, pd.DataFrame]:
    """All tables (code name -> DataFrame, spec columns) plus hidden ground truth under ``_*`` keys."""
    p = params or SynthParams()
    rng = np.random.default_rng(p.seed)
    cust = _simulate_customers(rng, p)
    doses, first_contract = _simulate_doses(cust, rng, p)
    customer = _customer_table(cust, doses, first_contract, rng)

    strata = _strata(customer, doses)
    alloc, picked = _sample(strata, p)

    sample_customer = customer.set_index("customer_id").loc[picked].reset_index()
    sample_customer["strata_id"] = sample_customer.customer_id.map(strata.strata_id)
    sample_customer["sample_weight"] = sample_customer.strata_id.map(alloc.set_index("strata_id").weight)
    sample_customer = sample_customer.sort_values("customer_id")
    sample_doses = doses[doses.customer_id.isin(picked)].sort_values("dose_id")

    tables = {
        "customer": _conform(sample_customer, schema.CUSTOMER),
        "dose_history": _conform(sample_doses, schema.DOSE_HISTORY),
        "calendar_week": _conform(calendar_week(), schema.CALENDAR_WEEK),
        "regimen": _conform(regimen_table(), schema.REGIMEN),
        "center": _conform(center_table(), schema.CENTER),
        "callcenter_call": _conform(_callcenter(sample_doses, rng), schema.CALLCENTER_CALL),
        "sample_allocation": _conform(alloc, schema.SAMPLE_ALLOCATION),
        "weekly_doses": _conform(_weekly_doses(doses, customer), schema.WEEKLY_DOSES),
    }
    # Separate geography files (geography_region is not part of the delivered tables).
    tables.update(_geography_tables(
        tables["customer"], tables["dose_history"], tables["center"],
        cust.set_index("customer_id").home_center))
    # Ground truth for tests only, never written to disk.
    tables["_population_customer"] = customer
    tables["_population_strata"] = strata
    tables["_returning"] = cust.loc[cust.returning, "customer_id"]
    return tables


# --- Cleaned part 2 and shared inputs part 3 (data contract clause 1.4) -----------------------------
PROCESSED_SUBDIR = "processed"  # data/synthetic/processed/: same files and columns as data/processed/


def cleaned_part2(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The part 2 tables as the cleaning writes them (schema.PART2_TABLES), from generate().

    Adds is_last_dose, is_interval_missing and is_next_dose_same_day to regimen (and 2099-12-31 as the last use date of
    a regimen still in use), and the flag columns of
    clause 2.3 to dose_history: price_filled / price_fill_basis / price_fill_n
    (prices are never missing in synthetic data, so no fill), vaccine_id_missing, is_interval_missing and
    is_next_dose_same_day (from the regimen interval of the dose; the last dose of a regimen gets neither).
    Example: a dose 1 of a regimen with interval 30 -> is_interval_missing False, is_next_dose_same_day False.
    """
    out = {n: tables[n].copy() for n in schema.PART2_TABLES}
    r = out["regimen"]
    r_last = r.dose_no.eq(r.groupby("regimen_id").dose_no.transform("max"))  # last dose = highest dose_no
    r["is_last_dose"] = r_last.to_numpy(bool)
    r["is_interval_missing"] = (~r_last & r.interval_days.isna()).to_numpy(bool)
    r["is_next_dose_same_day"] = (~r_last & r.interval_days.eq(0).fillna(False)).to_numpy(bool)
    # 2099-12-31 stands for "not stopped": a regimen with no last use date is still in use, and one fixed date avoids empty
    # cells, as in the cleaning of the real table (preprocess_regimen.derive_use_dates).
    r["regimen_last_use_date"] = pd.to_datetime(r.regimen_last_use_date).fillna(config.NO_STOP_DATE)
    d = out["dose_history"]
    reg = out["regimen"][["regimen_id", "dose_no", "n_doses", "interval_days"]]
    m = d[["regimen_id", "dose_no"]].merge(reg, on=["regimen_id", "dose_no"], how="left")
    not_last = (m.dose_no < m.n_doses).fillna(False).to_numpy(bool)
    d["price_filled"] = False
    d["price_fill_basis"] = pd.Series(pd.NA, index=d.index, dtype="string")
    d["vaccine_id_missing"] = d.vaccine_id.isna().to_numpy(bool)
    d["is_interval_missing"] = not_last & m.interval_days.isna().to_numpy(bool)
    d["price_fill_n"] = pd.Series(pd.NA, index=d.index, dtype="Int64")
    d["is_next_dose_same_day"] = not_last & m.interval_days.eq(0).fillna(False).to_numpy(bool)
    return {n: _conform(df, schema.PART2_TABLES[n]) for n, df in out.items()}


def processed_tables(tables: dict[str, pd.DataFrame], origin: pd.Timestamp, train_start: pd.Timestamp,
                     data_end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Cleaned part 2 plus the shared inputs part 3 (preprocess_inputs.build_all), for data/synthetic/processed/.
    origin, train_start and data_end are explicit (clause 1.2)."""
    from schedpred import preprocess_inputs  # imported here: preprocess_inputs imports due_dates, not synth

    part2 = cleaned_part2(tables)
    part2["regimen"] = preprocess_inputs.regimen_catalog(part2["regimen"], part2["dose_history"])  # whole history, once
    return {**part2, **preprocess_inputs.build_all(part2, origin, train_start, data_end)}


# Columns of B_2 the data provider does not deliver (data_spec "delivery notes of the data provider for B_2").
NOT_DELIVERED_IN_B2 = ("recorded_at", "status_updated_at", "internal_region",
                       "center_province", "max_age_days", "min_age_days", "recommended_interval_days")


def as_delivered(dose_history: pd.DataFrame) -> pd.DataFrame:
    """B_2 the way the data provider delivers it: is_external instead of source, dose_center_id, fewer columns."""
    d = dose_history.drop(columns=list(NOT_DELIVERED_IN_B2))
    d.insert(d.columns.get_loc("source"), "is_external", (d.source == "external").astype("Int8"))
    d = d.drop(columns=["source"])
    return d.rename(columns={v: k for k, v in schema.DOSE_HISTORY_RENAMES.items()})


def write(tables: dict[str, pd.DataFrame], out_dir: Path = config.SYNTHETIC_DIR, fmt: str = "parquet",
          delivered: bool = True) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in tables.items():
        if name.startswith("_"):
            continue
        if name == "dose_history" and delivered:
            df = as_delivered(df)
        path = out_dir / f"{name}.{fmt}"
        if fmt == "parquet":
            df.to_parquet(path, index=False)
        elif fmt == "csv.gz":
            df.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S", compression="gzip")
        else:
            raise ValueError(f"unknown format {fmt!r}")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=config.SYNTHETIC_DIR)
    ap.add_argument("--format", choices=["parquet", "csv.gz"], default="parquet")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--population", type=int, default=SynthParams.n_population)
    ap.add_argument("--sample", type=int, default=SynthParams.n_sample)
    ap.add_argument("--origin", required=True, help="forecast origin, end of day, e.g. 2025-10-31")
    ap.add_argument("--train-start", required=True, help="first day of the training window, e.g. 2023-11-01")
    ap.add_argument("--data-end", required=True, help="last day of data, e.g. 2026-10-31")
    args = ap.parse_args(argv)
    tables = generate(SynthParams(seed=args.seed, n_population=args.population, n_sample=args.sample))
    for path in write(tables, args.out, args.format):
        print(f"wrote {path}  ({len(tables[path.name.split('.')[0]]):,} rows)")
    processed = processed_tables(tables, pd.Timestamp(args.origin), pd.Timestamp(args.train_start),
                                 pd.Timestamp(args.data_end))
    for path in write(processed, args.out / PROCESSED_SUBDIR, "parquet", delivered=False):
        print(f"wrote {path}  ({len(processed[path.name.split('.')[0]]):,} rows)")


if __name__ == "__main__":
    main()

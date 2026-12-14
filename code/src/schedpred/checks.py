"""Data quality report for a set of loaded tables.

Run: ``uv run python -m schedpred.checks ../data/synthetic`` (or ``../data/raw``), from code/.

Each check gives a level: ``ok``, ``info`` (a fact to keep in mind), ``warn`` (look at it) or
``error`` (breaks the contract or a rule the models rely on). ``status`` is only summarised
here, never used for modelling (project rules 8b).
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from schedpred import config, groups, io, prices, schema


@dataclass
class Check:
    table: str
    name: str
    level: str  # ok / info / warn / error
    detail: str = ""


@dataclass
class QualityReport:
    row_counts: pd.Series
    columns: pd.DataFrame  # table, column, required, present, null_rate
    date_ranges: pd.DataFrame  # table, column, min, max
    status_counts: pd.DataFrame
    price_sources: pd.DataFrame
    checks: list[Check] = field(default_factory=list)

    @property
    def errors(self) -> list[Check]:
        return [c for c in self.checks if c.level == "error"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.level == "warn"]

    def to_text(self) -> str:
        lines = ["== Row counts ==", self.row_counts.to_string(), ""]
        lines += ["== Checks ==", *(f"[{c.level.upper():5}] {c.table}: {c.name}" + (f" - {c.detail}" if c.detail else "")
                                     for c in self.checks), ""]
        lines += ["== Date ranges ==", self.date_ranges.to_string(index=False), ""]
        lines += ["== Status / source (data checks only) ==", self.status_counts.to_string(index=False), ""]
        lines += ["== price_source (doses given at the provider) ==", self.price_sources.to_string(index=False), ""]
        cols = self.columns[(self.columns.null_rate > 0) | ~self.columns.present]
        lines += ["== Columns missing or with nulls ==", cols.to_string(index=False)]
        return "\n".join(lines)


def _add(checks: list[Check], table: str, name: str, ok: bool, detail: str = "", fail: str = "error") -> None:
    checks.append(Check(table, name, "ok" if ok else fail, detail))


def _count(checks, table, name, n: int, detail: str = "rows", fail: str = "error") -> None:
    _add(checks, table, name, n == 0, f"{n:,} {detail}", fail)


def _column_summary(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols, dates = [], []
    for name, df in tables.items():
        table = schema.TABLES[name]
        absent = set(df.attrs.get("missing_optional", [])) | set(df.attrs.get("deferred_required", []))
        for c in table.columns:
            present = c.name in df.columns and c.name not in absent
            rate = float(df[c.name].isna().mean()) if c.name in df.columns and len(df) else 1.0
            cols.append({"table": name, "column": c.name, "required": c.required,
                         "present": present, "null_rate": round(rate, 4)})
            if present and c.spec_type in schema.DATE_TYPES:
                dates.append({"table": name, "column": c.name, "min": df[c.name].min(), "max": df[c.name].max()})
    return pd.DataFrame(cols), pd.DataFrame(dates)


def _generic_checks(tables, checks) -> None:
    for name, df in tables.items():
        table = schema.TABLES[name]
        for note in df.attrs.get("adapted", []):
            checks.append(Check(name, "loader mapping", "info", note))
        for c in df.attrs.get("deferred_required", []):
            checks.append(Check(name, f"{c} not delivered yet", "warn", "added empty"))
        for c in table.columns:
            if not c.nullable and c.name in df and c.name not in df.attrs.get("deferred_required", []):
                _count(checks, name, f"no empty {c.name}", int(df[c.name].isna().sum()), "empty")
        key = [k for k in table.key if k in df and not df[k].isna().all()]
        if key:
            _count(checks, name, f"unique key {key if len(key) > 1 else key[0]}", int(df.duplicated(key).sum()),
                   "duplicates")


def _domain(checks, table, df, column, allowed, fail="error") -> None:
    if column not in df:
        return
    bad = df[column].dropna()
    bad = bad[~bad.isin(allowed)]
    _add(checks, table, f"{column} values in {sorted(allowed) if len(allowed) < 8 else 'spec list'}",
         bad.empty, f"unexpected: {bad.value_counts().head(5).to_dict()}", fail)


def _customer_checks(tables, checks) -> None:
    cust, alloc = tables.get("customer"), tables.get("sample_allocation")
    if cust is None:
        return
    _domain(checks, "customer", cust, "sex", config.SEXES)
    _count(checks, "customer", "birth_date <= first_visit_date", int((cust.birth_date > cust.first_visit_date).sum()),
           fail="warn")
    _count(checks, "customer", "first_visit_date present (else cohort uses the first schedule row, 8g2)",
           int(cust.first_visit_date.isna().sum()), "customers", fail="info")
    if alloc is None:
        return
    total_w, total_N = float(cust.sample_weight.sum()), float(alloc.N_h.sum())
    _add(checks, "customer", "sum(sample_weight) = sum(N_h)", abs(total_w - total_N) <= 1e-6 * max(total_N, 1) + 0.5,
         f"sum sample_weight = {total_w:,.1f}, sum N_h = {total_N:,.0f}")
    _count(checks, "customer", "strata_id found in sample_allocation", int((~cust.strata_id.isin(alloc.strata_id)).sum()),
           "unknown")
    a = alloc.set_index("strata_id")
    w_diff = (cust.sample_weight - cust.strata_id.map(a.weight)).abs()
    _count(checks, "customer", "sample_weight = weight of its stratum", int((w_diff > 1e-6).sum()), "rows differ")
    counts = cust.strata_id.value_counts().reindex(a.index, fill_value=0)
    _count(checks, "sample_allocation", "n_h = number of sampled customers in the cell", int((counts != a.n_h).sum()),
           "cells differ")
    ratio = (a.weight - a.N_h / a.n_h).abs()
    _add(checks, "sample_allocation", "weight = N_h / n_h", bool((ratio < 1e-6).all()))
    _domain(checks, "sample_allocation", alloc, "cohort", config.COHORT_LABELS)
    _domain(checks, "sample_allocation", alloc, "age_bin", config.AGE_BIN_LABELS)
    _domain(checks, "sample_allocation", alloc, "customer_type", config.CUSTOMER_TYPES)
    _count(checks, "sample_allocation", "strata_id has no spaces", int(alloc.strata_id.str.contains(" ").sum()),
           "cells", fail="warn")
    parts = groups.split_strata_id(alloc.strata_id)
    same = (parts.reset_index(drop=True) == alloc[parts.columns].astype("string").reset_index(drop=True)).all(axis=1)
    _count(checks, "sample_allocation", "strata_id = cohort|age_bin|internal_region|customer_type",
           int((~same).sum()), "cells differ", fail="warn")


def _reference_checks(tables, checks) -> None:
    reg, center = tables.get("regimen"), tables.get("center")
    if reg is not None:
        size = reg.groupby("regimen_id").dose_no.agg(["min", "max", "count"])
        n_doses = reg.groupby("regimen_id").n_doses.agg(["min", "max"])
        bad = (size["min"] != 1) | (size["max"] != size["count"]) | (n_doses["min"] != n_doses["max"]) \
            | (n_doses["max"] != size["count"])
        _count(checks, "regimen", "dose_no = 1..n_doses for every regimen", int(bad.sum()), "regimens")
        last = reg.dose_no == reg.n_doses
        _count(checks, "regimen", "interval_days present except on the last dose",
               int((~last & reg.interval_days.isna()).sum()), fail="warn")
        _count(checks, "regimen", "min_age_days <= max_age_days", int((reg.min_age_days > reg.max_age_days).sum()))
        _count(checks, "regimen", "disease_list present", int(reg.disease_list.isna().sum()), fail="warn")
        if "regimen_last_use_date" in reg:
            stopped = reg.drop_duplicates("regimen_id").regimen_last_use_date
            checks.append(Check("regimen", "regimens with a last use date before the extraction", "info",
                                f"{int((pd.to_datetime(stopped) < pd.Timestamp('2026-12-10')).sum())} regimens"))
    if center is not None:
        _count(checks, "center", "internal_region present", int(center.internal_region.isna().sum()), fail="warn")


def _dose_checks(tables, checks) -> None:
    d, cust = tables.get("dose_history"), tables.get("customer")
    reg, center = tables.get("regimen"), tables.get("center")
    if d is None:
        return
    _domain(checks, "dose_history", d, "source", config.SOURCES)
    _domain(checks, "dose_history", d, "payment_type", config.PAYMENT_TYPES)
    _domain(checks, "dose_history", d, "price_source", config.PRICE_SOURCES)
    _domain(checks, "dose_history", d, "status", config.DOSE_STATUSES, fail="warn")
    if cust is not None:
        _count(checks, "dose_history", "customer_id found in customer", int((~d.customer_id.isin(cust.customer_id)).sum()))
        internal = d[(d.source == "internal") & d.completed_on.notna()]
        fv = internal.groupby("customer_id").completed_on.min()
        mism = (cust.set_index("customer_id").first_visit_date - fv).dropna()
        _count(checks, "customer", "first_visit_date = first internal completed_on",
               int((mism != pd.Timedelta(0)).sum()), "customers differ (history may start before the delivered rows)",
               fail="warn")
    if center is not None:
        for col in ("center_id", "injection_center_id"):
            unknown = d[col].notna() & ~d[col].isin(center.center_id)
            _count(checks, "dose_history", f"{col} found in center table", int(unknown.sum()))
        if center.opened_date.notna().any():
            opened = d.injection_center_id.map(center.set_index("center_id").opened_date)
            _count(checks, "dose_history", "dose given after its injection center opened",
                   int((d.completed_on < opened).sum()), fail="warn")
    internal_given = d.source.eq("internal") & d.completed_on.notna()
    _count(checks, "dose_history", "internal given doses have injection_center_id",
           int((internal_given & d.injection_center_id.isna()).sum()), fail="warn")
    ext_rows = d.source.eq("external")
    _count(checks, "dose_history", "external doses have no injection center and no payment_type",
           int((ext_rows & (d.injection_center_id.notna() | d.payment_type.notna())).sum()), fail="warn")
    _count(checks, "dose_history", "doses at the provider have payment_type",
           int((~ext_rows & d.payment_type.isna()).sum()), fail="warn")
    moved = internal_given & d.injection_center_id.notna() & (d.injection_center_id != d.center_id)
    checks.append(Check("dose_history", "regions use injection_center_id (8l)", "info",
                        f"{int(moved.sum()):,} of {int(internal_given.sum()):,} doses given at another center "
                        "than the one that created the regimen"))
    if reg is not None:
        keys = reg.set_index(["regimen_id", "dose_no"])
        idx = pd.MultiIndex.from_frame(d[["regimen_id", "dose_no"]])
        _count(checks, "dose_history", "(regimen_id, dose_no) found in B_4", int((~idx.isin(keys.index)).sum()))
        found = idx.isin(keys.index)
        ref_max = keys.max_age_days.reindex(idx[found]).to_numpy()
        diff = d.loc[found, "max_age_days"].to_numpy() != ref_max
        _count(checks, "dose_history", "max_age_days = B_4", int(pd.Series(diff).fillna(False).sum()), fail="warn")

    # Given = has completed_on (project rules 8h); status only cross-checked.
    for col in ("vaccine_id", "disease_list"):
        _count(checks, "dose_history", f"{col} on every row", int(d[col].isna().sum()), fail="warn")
    if d.status.notna().any():
        _count(checks, "dose_history", "completed/external rows have completed_on",
               int((d.status.isin(["completed", "external"]) & d.completed_on.isna()).sum()), fail="warn")
        _count(checks, "dose_history", "open/closed/cancelled/swapped rows have no completed_on",
               int((d.status.isin(["open", "closed", "cancelled", "swapped"]) & d.completed_on.notna()).sum()),
               fail="warn")
    _count(checks, "dose_history", f"completed_on <= data_end {config.DATA_END.date()}",
           int((d.completed_on > config.DATA_END).sum()))
    _count(checks, "dose_history", "dose_no >= 1", int((d.dose_no < 1).sum()))
    missing = prices.price_missing(d) & d.completed_on.notna() & d.source.eq("internal")
    n_given = int((d.completed_on.notna() & d.source.eq("internal")).sum())
    checks.append(Check("dose_history", "doses given at the provider without a known price", "info",
                        f"{int(missing.sum()):,} of {n_given:,} ({missing.sum() / max(n_given, 1):.1%}); kept, flagged (8n)"))
    priced = d.price_source.isin(["contract", "invoice_session", "invoice_date"])
    _count(checks, "dose_history", "price_source = none has no price",
           int((d.price_source.eq("none") & d.list_price.notna()).sum()), fail="warn")
    _count(checks, "dose_history", "priced doses have list_price", int((priced & d.list_price.isna()).sum()), fail="warn")
    _count(checks, "dose_history", "discount_amount <= list_price", int((d.discount_amount > d.list_price).sum()),
           fail="warn")

    # External doses (8c): known from schedule_created_at, always after the injection date.
    ext = d[d.source == "external"]
    if len(ext):
        same_day = int((ext.schedule_created_at.dt.normalize() <= ext.completed_on).sum())
        _count(checks, "dose_history", "external: schedule_created_at after completed_on", same_day,
               f"of {len(ext):,} external rows entered on/before the injection day", fail="warn")
    given = d.completed_on.notna()
    dup = int(d[given].duplicated(["patient_regimen_id", "dose_no"]).sum())
    _count(checks, "dose_history", "one given dose per (patient_regimen_id, dose_no)", dup, fail="warn")
    n = int((d.groupby("patient_regimen_id").regimen_id.nunique() > 1).sum())
    checks.append(Check("dose_history", "patient_regimen_id with several regimen_id", "ok" if n == 0 else "info",
                        f"{n:,} instances (brand switch?)"))
    # Rows created before the dose was given is what had_appointment / Type (a) rely on.
    _count(checks, "dose_history", "internal: schedule_created_at <= completed_on",
           int((d.source.eq("internal") & given & (d.schedule_created_at.dt.normalize() > d.completed_on)).sum()),
           fail="warn")


def _group_summary(tables, checks) -> None:
    """Customers per group at the forecast origin (8m), in the sample and in the population (sum of sample_weight)."""
    d, cust = tables.get("dose_history"), tables.get("customer")
    if d is None or cust is None:
        return
    act = groups.provider_activity(d)
    c = cust.set_index("customer_id")
    first = c.first_visit_date.fillna(act.groupby("customer_id").date.min().reindex(c.index))
    grp = groups.customer_group(first, act, config.FORECAST_ORIGIN)
    summary = pd.DataFrame({"sample": grp.value_counts(), "population": c.sample_weight.groupby(grp).sum().round(0)})
    detail = ", ".join(f"{g}: {int(r['sample']):,} / {r['population']:,.0f}"
                       for g, r in summary.reindex(config.CUSTOMER_GROUPS).dropna().iterrows())
    checks.append(Check("customer", f"groups at origin {config.FORECAST_ORIGIN.date()} (sample / population)", "info",
                        detail))
    # Cohort 'returning' and group 'returning' at the forecast origin describe the same customers.
    cohort = c.strata_id.str.split(config.STRATA_SEP, regex=False).str[0]
    n = int(((cohort == "returning") != (grp == "returning")).sum())
    _count(checks, "customer", "cohort returning = group returning at the origin", n, "customers differ", fail="warn")


def _calendar_checks(tables, checks) -> None:
    cal = tables.get("calendar_week")
    if cal is None:
        return
    ws = cal.week_start.sort_values()
    _add(checks, "calendar_week", "week_start is Monday", bool((ws.dt.day_of_week == 0).all()))
    _add(checks, "calendar_week", "weeks are consecutive", bool((ws.diff().dropna() == pd.Timedelta(days=7)).all()))
    for week, expected in (("2025-12-08", -10), ("2026-02-16", 0)):  # data_spec B_3 examples
        got = cal.loc[cal.week_start == pd.Timestamp(week), "weeks_to_tet"]
        _add(checks, "calendar_week", f"weeks_to_tet({week}) = {expected}",
             len(got) == 1 and int(got.iloc[0]) == expected, f"got {got.tolist()}")
    _add(checks, "calendar_week", "tet_date in config.TET_DATES", bool(cal.tet_date.isin(set(config.TET_DATES.values())).all()))
    for col in ("tet_days_in_week", "holiday_days_in_week"):
        _add(checks, "calendar_week", f"{col} in 0..7", bool(cal[col].between(0, 7).all()))


def _weekly_checks(tables, checks) -> None:
    w = tables.get("weekly_doses")
    if w is None:
        return
    _add(checks, "weekly_doses", "week_start is Monday", bool((w.week_start.dt.day_of_week == 0).all()))
    _add(checks, "weekly_doses", "doses > 0", bool((w.doses > 0).all()))
    _domain(checks, "weekly_doses", w, "age_bin", config.AGE_BIN_LABELS)
    _domain(checks, "weekly_doses", w, "customer_type", config.CUSTOMER_TYPES[:3], fail="warn")
    _count(checks, "weekly_doses", "doses_discounted <= doses", int((w.doses_discounted > w.doses).sum()))
    _count(checks, "weekly_doses", "discount_total <= list_price_total",
           int((w.discount_total > w.list_price_total).sum()), fail="warn")
    # Sample x weight should roughly reproduce the population in the last training year.
    d, cust = tables.get("dose_history"), tables.get("customer")
    if d is not None and cust is not None:
        year = (config.TRAIN_END - pd.DateOffset(years=1) + pd.Timedelta(days=1), config.TRAIN_END)
        given = d[(d.source == "internal") & d.completed_on.between(*year)]
        est = float(given.customer_id.map(cust.set_index("customer_id").sample_weight).sum())
        true = float(w.loc[w.week_start.between(year[0] - pd.Timedelta(days=6), year[1]), "doses"].sum())
        ratio = est / true if true else float("nan")
        _add(checks, "weekly_doses", "sample x weight vs B_7 doses (last training year)", 0.8 <= ratio <= 1.2,
             f"ratio {ratio:.3f} (estimate {est:,.0f} vs B_7 {true:,.0f})", "warn")


def quality_report(tables: dict[str, pd.DataFrame]) -> QualityReport:
    tables = {k: v for k, v in tables.items() if k in schema.TABLES}
    checks: list[Check] = []
    for name in schema.CORE_TABLES:
        _add(checks, name, "table delivered", name in tables)
    columns, date_ranges = _column_summary(tables)
    _generic_checks(tables, checks)
    _customer_checks(tables, checks)
    _reference_checks(tables, checks)
    _dose_checks(tables, checks)
    _calendar_checks(tables, checks)
    _weekly_checks(tables, checks)
    _group_summary(tables, checks)

    d = tables.get("dose_history")
    if d is not None:
        status = d.groupby(["source", "status"], dropna=False).size().rename("rows").reset_index()
        given = d[(d.source == "internal") & d.completed_on.notna()]
        prices = given.price_source.value_counts(dropna=False).rename_axis("price_source").rename("doses").reset_index()
        prices["share"] = (prices.doses / prices.doses.sum()).round(4)
    else:
        status = pd.DataFrame(columns=["source", "status", "rows"])
        prices = pd.DataFrame(columns=["price_source", "doses", "share"])
    rows = pd.Series({k: len(v) for k, v in tables.items()}, name="rows")
    return QualityReport(rows, columns, date_ranges, status, prices, checks)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Data quality report")
    ap.add_argument("directory", type=Path, nargs="?", default=config.RAW_DIR)
    args = ap.parse_args(argv)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", io.DataWarning)
        tables = io.load_all(args.directory)
    report = quality_report(tables)
    if caught:
        print("== Loader warnings ==")
        for w in caught:
            print(f"- {w.message}")
        print()
    print(report.to_text())
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

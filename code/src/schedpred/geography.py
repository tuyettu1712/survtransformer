"""Provinces after the 2025 merger, and the geography_region built from them.

The data holds three addresses for a customer: the home province, the province of the center
where the customer registered, and the province of the center where each dose was given. They can
differ, so each is put on the same reference: the 34 provinces that exist after the merger of
2025. The old-to-new table follows Resolution 202/2025/QH15 of the National Assembly (adopted
12 June 2025, article 1): every old province joins one new province as a whole, so province level
is enough and ward level is not used.

geography_region is one of the six socio-economic regions set by the National Assembly on
10 December 2025 (copy of the original text in the project folder docs/), given to each NEW
province: 9, 6, 5, 6, 3 and 5 provinces. The final region table was fixed on
1 December 2026, so ``REGION_STATUS`` is "approved".

All functions are pure: they return new tables and never read or write files, except
``write_province_reference``. Main entry points:

- ``province_reference()``: the table old province, new province, geography_region.
- ``standardize_province(values, reference)``: new province of every value.
- ``build_geography_customer`` and ``build_geography_dose``: the two geography files.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from schedpred import config

# --- Regions ---------------------------------------------------------------

NORTHERN_MOUNTAINS = "northern_midlands_and_mountains"
RED_RIVER_DELTA = "red_river_delta"
NORTH_CENTRAL_COAST = "north_central_coast"
SOUTH_CENTRAL_AND_HIGHLANDS = "south_central_coast_and_central_highlands"
SOUTH_EAST = "south_east"
MEKONG_DELTA = "mekong_delta"
REGIONS = (
    NORTHERN_MOUNTAINS, RED_RIVER_DELTA, NORTH_CENTRAL_COAST, SOUTH_CENTRAL_AND_HIGHLANDS, SOUTH_EAST, MEKONG_DELTA,
)

REGION_STATUS = "approved"  # the final region table was fixed on 2026-12-01

# --- The 34 new provinces: new name -> (region, the old provinces that formed it) -----------------
# Old-to-new part: Resolution 202/2025/QH15 of the National Assembly, article 1 (23 new provinces
# formed by merger, 11 provinces unchanged), checked line by line. Regions: the six regions set by the
# National Assembly on 10 December 2025.

NEW_PROVINCES: dict[str, tuple[str, tuple[str, ...]]] = {
    "Hà Nội": (RED_RIVER_DELTA, ("Hà Nội",)),
    "Huế": (NORTH_CENTRAL_COAST, ("Thừa Thiên Huế",)),
    "Lai Châu": (NORTHERN_MOUNTAINS, ("Lai Châu",)),
    "Điện Biên": (NORTHERN_MOUNTAINS, ("Điện Biên",)),
    "Sơn La": (NORTHERN_MOUNTAINS, ("Sơn La",)),
    "Lạng Sơn": (NORTHERN_MOUNTAINS, ("Lạng Sơn",)),
    "Cao Bằng": (NORTHERN_MOUNTAINS, ("Cao Bằng",)),
    "Quảng Ninh": (RED_RIVER_DELTA, ("Quảng Ninh",)),
    "Thanh Hóa": (NORTH_CENTRAL_COAST, ("Thanh Hóa",)),
    "Nghệ An": (NORTH_CENTRAL_COAST, ("Nghệ An",)),
    "Hà Tĩnh": (NORTH_CENTRAL_COAST, ("Hà Tĩnh",)),
    "Tuyên Quang": (NORTHERN_MOUNTAINS, ("Tuyên Quang", "Hà Giang")),
    "Lào Cai": (NORTHERN_MOUNTAINS, ("Lào Cai", "Yên Bái")),
    "Thái Nguyên": (NORTHERN_MOUNTAINS, ("Thái Nguyên", "Bắc Kạn")),
    "Phú Thọ": (NORTHERN_MOUNTAINS, ("Phú Thọ", "Vĩnh Phúc", "Hòa Bình")),
    "Bắc Ninh": (RED_RIVER_DELTA, ("Bắc Ninh", "Bắc Giang")),
    "Hưng Yên": (RED_RIVER_DELTA, ("Hưng Yên", "Thái Bình")),
    "Hải Phòng": (RED_RIVER_DELTA, ("Hải Phòng", "Hải Dương")),
    "Ninh Bình": (RED_RIVER_DELTA, ("Ninh Bình", "Hà Nam", "Nam Định")),
    "Quảng Trị": (NORTH_CENTRAL_COAST, ("Quảng Trị", "Quảng Bình")),
    "Đà Nẵng": (SOUTH_CENTRAL_AND_HIGHLANDS, ("Đà Nẵng", "Quảng Nam")),
    "Quảng Ngãi": (SOUTH_CENTRAL_AND_HIGHLANDS, ("Quảng Ngãi", "Kon Tum")),
    "Gia Lai": (SOUTH_CENTRAL_AND_HIGHLANDS, ("Gia Lai", "Bình Định")),
    "Khánh Hòa": (SOUTH_CENTRAL_AND_HIGHLANDS, ("Khánh Hòa", "Ninh Thuận")),
    "Lâm Đồng": (SOUTH_CENTRAL_AND_HIGHLANDS, ("Lâm Đồng", "Đắk Nông", "Bình Thuận")),
    "Đắk Lắk": (SOUTH_CENTRAL_AND_HIGHLANDS, ("Đắk Lắk", "Phú Yên")),
    "Hồ Chí Minh": (SOUTH_EAST, ("Hồ Chí Minh", "Bà Rịa - Vũng Tàu", "Bình Dương")),
    "Đồng Nai": (SOUTH_EAST, ("Đồng Nai", "Bình Phước")),
    "Tây Ninh": (SOUTH_EAST, ("Tây Ninh", "Long An")),
    "Cần Thơ": (MEKONG_DELTA, ("Cần Thơ", "Sóc Trăng", "Hậu Giang")),
    "Vĩnh Long": (MEKONG_DELTA, ("Vĩnh Long", "Bến Tre", "Trà Vinh")),
    "Đồng Tháp": (MEKONG_DELTA, ("Đồng Tháp", "Tiền Giang")),
    "Cà Mau": (MEKONG_DELTA, ("Cà Mau", "Bạc Liêu")),
    "An Giang": (MEKONG_DELTA, ("An Giang", "Kiên Giang")),
}

# --- Cleaning of names -------------------------------------------------------

_PREFIX = re.compile(r"^(tỉnh|thành phố|tp\.?)\s+")


def normalize_province_name(value) -> str | None:
    """Clean a province name so that its spellings meet: no Tỉnh / Tp. / Thành Phố, lower case.

    Input: any value. Output: the cleaned name, or None when the value is empty or not text.
    Example: "Tp. Hồ Chí Minh", "Thành Phố Hồ Chí Minh" and " hồ chí minh " all give "hồ chí minh".
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    text = unicodedata.normalize("NFC", str(value)).strip().lower()
    text = _PREFIX.sub("", text)
    text = re.sub(r"\s*-\s*", " - ", re.sub(r"\s+", " ", text)).strip()
    return text or None


# --- Reference table -----------------------------------------------------------


def province_reference() -> pd.DataFrame:
    """The reference table: one row per old province.

    Columns: old_province, new_province, geography_region, region_status. 63 rows (the 63
    provinces before the merger; Thừa Thiên Huế is the old name of Huế).
    Example: the row of "Bình Dương" is new_province "Hồ Chí Minh", geography_region "south_east".
    """
    rows = [
        {"old_province": old, "new_province": new, "geography_region": region, "region_status": REGION_STATUS}
        for new, (region, olds) in NEW_PROVINCES.items() for old in olds
    ]
    return pd.DataFrame(rows).sort_values("old_province").reset_index(drop=True)


def write_province_reference(path: Path | None = None) -> Path:
    """Write the reference table as CSV (default: data/processed/province_reference.csv, never committed)."""
    path = path or config.PROCESSED_DIR / "province_reference.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    province_reference().to_csv(path, index=False)
    return path


def _lookup(reference: pd.DataFrame) -> dict[str, str]:
    """Cleaned name -> new province, for every old province and every new province of the reference."""
    keys: dict[str, str] = {}
    for new in reference["new_province"].unique():
        keys[normalize_province_name(new)] = new
    for old, new in zip(reference["old_province"], reference["new_province"]):
        keys[normalize_province_name(old)] = new
    return keys


# --- Standardizing a column ------------------------------------------------------


def standardize_province(values: pd.Series, reference: pd.DataFrame) -> pd.Series:
    """New province of every value; empty (NA) when the name is unknown.

    Input: a column of province names in any spelling and a reference table (``province_reference()``).
    Output: a column of the same length with the new province name.
    Example: "Tỉnh Tiền Giang" gives "Đồng Tháp"; "Tp. Đồng Nai" gives "Đồng Nai" (the wrong Tp.
    prefix does not matter); "bệnh xá của quân đội" gives empty.
    """
    keys = _lookup(reference)
    mapping = {v: keys.get(normalize_province_name(v)) for v in values.dropna().unique()}
    return values.map(mapping).astype("string")


def unmapped_values(values: pd.Series, reference: pd.DataFrame) -> pd.DataFrame:
    """Values that could not be mapped, with the number of rows: columns value and count.

    Empty and null values are included (null is shown as "<null>"). Example: 10 empty strings,
    1 null and 1 "bệnh xá của quân đội" in the home province of the real customers.
    """
    new = standardize_province(values, reference)
    bad = values[new.isna()].astype("string").fillna("<null>")
    out = bad.value_counts().rename_axis("value").reset_index(name="count")
    return out


def region_of(new_provinces: pd.Series, reference: pd.DataFrame) -> pd.Series:
    """geography_region of every new province; empty when the value is empty or not a new province."""
    mapping = reference.drop_duplicates("new_province").set_index("new_province")["geography_region"]
    return new_provinces.map(mapping).astype("string")


# --- The two geography files ----------------------------------------------------------

GEOGRAPHY_CUSTOMER_COLUMNS = (
    "customer_id", "home_province_new", "register_province_new",
    "home_geography_region", "register_geography_region",
)
GEOGRAPHY_DOSE_COLUMNS = ("dose_id", "dose_province_new", "dose_geography_region", "geography_source")


def _center_provinces(center: pd.DataFrame, reference: pd.DataFrame) -> pd.Series:
    """New province of every center, indexed by center_id."""
    return pd.Series(
        standardize_province(center["center_province"], reference).to_numpy(),
        index=center["center_id"].astype("string"), dtype="string",
    )


def build_geography_customer(
    customer: pd.DataFrame, center: pd.DataFrame, reference: pd.DataFrame,
    home_column: str = "province_name", register_center_column: str = "center_id",
) -> pd.DataFrame:
    """One row per customer: home province and registration province, each with its region.

    Input: ``customer`` with customer_id, the home province column and the id of the registration
    center; ``center`` with center_id and center_province; the reference table.
    Output: the table geography_customer (``GEOGRAPHY_CUSTOMER_COLUMNS``). The home province and the
    registration province are standardized separately and never overwrite each other. A home value
    that cannot be mapped stays empty.
    Example: home "Tỉnh Bình Dương" (old) and registration center in Đắk Lắk give home_province_new
    "Hồ Chí Minh" and register_province_new "Đắk Lắk".
    """
    centers = _center_provinces(center, reference)
    home = standardize_province(customer[home_column], reference)
    register = customer[register_center_column].astype("string").map(centers).astype("string")
    return pd.DataFrame({
        "customer_id": customer["customer_id"].to_numpy(),
        "home_province_new": home.to_numpy(),
        "register_province_new": register.to_numpy(),
        "home_geography_region": region_of(home, reference).to_numpy(),
        "register_geography_region": region_of(register, reference).to_numpy(),
    }).astype({c: "string" for c in GEOGRAPHY_CUSTOMER_COLUMNS[1:]})


def build_geography_dose(
    dose: pd.DataFrame, center: pd.DataFrame, reference: pd.DataFrame,
    dose_center_column: str = "dose_center_id", injection_center_column: str = "injection_center_id",
) -> pd.DataFrame:
    """One row per dose: province and region of the center where it was given.

    Input: ``dose`` with dose_id, the center that created the regimen and the center that invoiced
    the dose (empty when not yet injected or injected elsewhere); ``center``; the reference table.
    Output: the table geography_dose (``GEOGRAPHY_DOSE_COLUMNS``). geography_source is "injection"
    when the province comes from the injection center, "dose_center" when it falls back to the
    center of the regimen (dose not yet injected, as internal_region does in the data specification).
    Example: a dose with no injection center and dose center in Hà Nội gives province "Hà Nội",
    source "dose_center".
    """
    centers = _center_provinces(center, reference)
    injection = dose[injection_center_column].astype("string").map(centers).astype("string")
    fallback = dose[dose_center_column].astype("string").map(centers).astype("string")
    province = injection.fillna(fallback)
    source = pd.Series(pd.NA, index=dose.index, dtype="string")
    source = source.mask(province.notna() & fallback.notna() & injection.isna(), "dose_center")
    source = source.mask(injection.notna(), "injection")
    return pd.DataFrame({
        "dose_id": dose["dose_id"].to_numpy(),
        "dose_province_new": province.to_numpy(),
        "dose_geography_region": region_of(province, reference).to_numpy(),
        "geography_source": source.to_numpy(),
    }).astype({c: "string" for c in GEOGRAPHY_DOSE_COLUMNS[1:]})

import pandas as pd
import pytest

from schedpred import geography as geo


@pytest.fixture(scope="module")
def reference():
    return geo.province_reference()


def test_thirty_four_new_provinces_and_sixty_three_old_ones(reference):
    assert len(geo.NEW_PROVINCES) == 34
    assert reference.old_province.nunique() == len(reference) == 63
    assert reference.new_province.nunique() == 34
    assert set(geo.NEW_PROVINCES[n][0] for n in geo.NEW_PROVINCES) <= set(geo.REGIONS)


def test_merged_provinces_follow_the_resolution(reference):
    new = dict(zip(reference.old_province, reference.new_province))
    assert new["Bình Dương"] == new["Bà Rịa - Vũng Tàu"] == new["Hồ Chí Minh"] == "Hồ Chí Minh"
    assert new["Tiền Giang"] == "Đồng Tháp"
    assert new["Thừa Thiên Huế"] == "Huế"
    assert new["Hà Nội"] == "Hà Nội"
    merged = reference.groupby("new_province").size()
    assert (merged > 1).sum() == 23  # 23 new provinces formed by merger, 11 unchanged
    assert merged.sum() == 63


def test_every_new_province_has_one_region_and_the_table_is_approved(reference):
    assert reference.groupby("new_province").geography_region.nunique().eq(1).all()
    assert set(reference.region_status) == {geo.REGION_STATUS} == {"approved"}


def test_six_regions_of_the_national_assembly(reference):
    """Every new province has exactly one region; the counts follow the original text (9, 6, 5, 6, 3, 5)."""
    assert len(geo.REGIONS) == 6 and set(geo.REGIONS) == {r for r, _ in geo.NEW_PROVINCES.values()}
    assert reference.groupby("new_province").geography_region.nunique().eq(1).all()
    by_region = pd.Series({n: r for n, (r, _) in geo.NEW_PROVINCES.items()}).value_counts()
    assert [int(by_region[r]) for r in geo.REGIONS] == [9, 6, 5, 6, 3, 5]
    region = {n: r for n, (r, _) in geo.NEW_PROVINCES.items()}
    assert region["Bắc Ninh"] == geo.RED_RIVER_DELTA
    assert region["Tây Ninh"] == geo.SOUTH_EAST
    assert region["Đà Nẵng"] == region["Gia Lai"] == geo.SOUTH_CENTRAL_AND_HIGHLANDS
    assert region["Huế"] == region["Quảng Trị"] == geo.NORTH_CENTRAL_COAST


def test_spellings_meet():
    names = ["Tp. Hồ Chí Minh", "Thành Phố Hồ Chí Minh", " hồ chí minh ", "Tỉnh Hồ  Chí Minh"]
    assert {geo.normalize_province_name(n) for n in names} == {"hồ chí minh"}
    assert geo.normalize_province_name("Tỉnh Bà Rịa-Vũng Tàu") == "bà rịa - vũng tàu"
    assert geo.normalize_province_name("") is None and geo.normalize_province_name(None) is None


def test_standardize_province(reference):
    values = pd.Series(["Tỉnh Tiền Giang", "Tp. Đồng Nai", "hà nội", "Vĩnh Long", "bệnh xá của quân đội", "", None])
    out = geo.standardize_province(values, reference)
    assert out.tolist()[:4] == ["Đồng Tháp", "Đồng Nai", "Hà Nội", "Vĩnh Long"]
    assert out.iloc[4:].isna().all()
    bad = geo.unmapped_values(values, reference).set_index("value")["count"]
    assert bad["bệnh xá của quân đội"] == 1 and bad["<null>"] == 1 and bad[""] == 1


def test_region_of(reference):
    out = geo.region_of(pd.Series(["Đồng Tháp", "Hà Nội", "Không có", None]), reference)
    assert out.iloc[0] == geo.MEKONG_DELTA and out.iloc[1] == geo.RED_RIVER_DELTA
    assert out.iloc[2:].isna().all()


@pytest.fixture
def centers():
    return pd.DataFrame({"center_id": ["c1", "c2", "c3"],
                         "center_province": ["Hồ Chí Minh", "Đắk Lắk", "Hà Nội"]})


def test_three_addresses_stay_separate(reference, centers):
    customer = pd.DataFrame({"customer_id": ["a", "b"], "province_name": ["Tỉnh Bình Dương", "Tp. Hà Nội"],
                             "center_id": ["c2", "c3"]})
    out = geo.build_geography_customer(customer, centers, reference)
    assert list(out.columns) == list(geo.GEOGRAPHY_CUSTOMER_COLUMNS)
    a = out.iloc[0]
    assert (a.home_province_new, a.register_province_new) == ("Hồ Chí Minh", "Đắk Lắk")
    assert (a.home_geography_region, a.register_geography_region) == (geo.SOUTH_EAST, geo.SOUTH_CENTRAL_AND_HIGHLANDS)
    assert out.iloc[1].home_province_new == out.iloc[1].register_province_new == "Hà Nội"


def test_unmappable_home_stays_empty(reference, centers):
    customer = pd.DataFrame({"customer_id": ["a"], "province_name": [""], "center_id": ["c1"]})
    out = geo.build_geography_customer(customer, centers, reference)
    assert pd.isna(out.home_province_new.iloc[0]) and out.register_province_new.iloc[0] == "Hồ Chí Minh"


def test_dose_province_from_injection_else_dose_center(reference, centers):
    dose = pd.DataFrame({"dose_id": ["d1", "d2", "d3"], "dose_center_id": ["c1", "c1", None],
                         "injection_center_id": ["c2", None, None]})
    out = geo.build_geography_dose(dose, centers, reference)
    assert list(out.columns) == list(geo.GEOGRAPHY_DOSE_COLUMNS)
    assert out.dose_province_new.iloc[:2].tolist() == ["Đắk Lắk", "Hồ Chí Minh"]
    assert out.geography_source.tolist()[:2] == ["injection", "dose_center"]
    assert pd.isna(out.dose_province_new.iloc[2]) and pd.isna(out.geography_source.iloc[2])


def test_write_province_reference(tmp_path):
    path = geo.write_province_reference(tmp_path / "ref.csv")
    assert len(pd.read_csv(path)) == 63

from tools import calc_stamp_duty_and_fee, check_tds, run_tool


def test_stamp_duty_uses_higher_value():
    r = calc_stamp_duty_and_fee(4_500_000, 5_200_000)
    assert r["value_used"] == 5_200_000
    assert r["stamp_duty"] == 416_000
    assert r["registration_fee"] == 104_000
    assert r["e_stamping_required"] is True


def test_part_of_100_rounds_up():
    assert calc_stamp_duty_and_fee(12_345, 1)["stamp_duty"] == 992  # 124 hundreds x 8


def test_tds_applies_on_stamp_duty_value():
    r = check_tds(4_500_000, 5_200_000)
    assert r["applies"] is True and r["tds_amount"] == 52_000


def test_tds_below_threshold():
    assert check_tds(4_000_000, 4_000_000)["applies"] is False


def test_tds_rural_agricultural_exempt():
    assert check_tds(9_000_000, 9_000_000, rural_agricultural_land=True)["applies"] is False


def test_bad_input_returns_error():
    assert "error" in run_tool("calc_stamp_duty_and_fee", {"consideration": -5, "fair_value": 10})
    assert "error" in run_tool("nope", {})
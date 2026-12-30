import math

# Rates are read from stamp_duty_and_fees.pdf (Kerala fee table, G.O.(P) 113/2019/TD).
# Verify them against the current Registration Department figures before relying on them.
STAMP_DUTY_PER_100 = 8          # Rs 8 for every Rs 100 or part thereof (Art. 21/22 conveyance)
REGISTRATION_FEE_RATE = 0.02    # 2% of fair value or consideration, whichever is higher
E_STAMP_THRESHOLD = 100_000     # SOP: e-stamping if stamp duty is Rs 1 lakh or more

# Rates read from tds_194ia_property_purchase_itd.pdf (refers to the 1961 Act, section 194-IA).
TDS_RATE = 0.01
TDS_THRESHOLD = 5_000_000       # Rs 50 lakh


def _check(value: float, name: str) -> float:
    if value is None or value <= 0:
        raise ValueError(f"{name} must be a positive number of rupees")
    return float(value)


def calc_stamp_duty_and_fee(consideration: float, fair_value: float) -> dict:
    consideration = _check(consideration, "consideration")
    fair_value = _check(fair_value, "fair_value")
    base = max(consideration, fair_value)
    stamp_duty = math.ceil(base / 100) * STAMP_DUTY_PER_100
    fee = round(base * REGISTRATION_FEE_RATE)
    return {
        "value_used": base,
        "basis": "higher of consideration and fair value",
        "stamp_duty": stamp_duty,
        "registration_fee": fee,
        "total": stamp_duty + fee,
        "e_stamping_required": stamp_duty >= E_STAMP_THRESHOLD,
        "note": "Sale deed (conveyance). Rates from a 2019 fee table; verify current rates.",
    }


def check_tds(consideration: float, stamp_duty_value: float,
              seller_is_resident: bool = True, rural_agricultural_land: bool = False) -> dict:
    consideration = _check(consideration, "consideration")
    stamp_duty_value = _check(stamp_duty_value, "stamp_duty_value")
    base = max(consideration, stamp_duty_value)
    if rural_agricultural_land:
        return {"applies": False, "reason": "Section 194-IA does not apply to rural agricultural land."}
    if not seller_is_resident:
        return {"applies": False, "reason": "For a non-resident seller TDS is deducted under section 195, not 194-IA."}
    if base < TDS_THRESHOLD:
        return {"applies": False, "value_used": base,
                "reason": "Both the consideration and the stamp duty value are below Rs 50 lakh."}
    return {"applies": True, "value_used": base, "tds_amount": round(base * TDS_RATE),
            "form": "Form 26QB, within 30 days from the end of the month of deduction",
            "note": "Source refers to the Income-tax Act 1961; check current Act and section numbering."}


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "calc_stamp_duty_and_fee",
        "description": "Compute stamp duty and registration fee for a sale deed in Kerala. Use only when the user gave both the sale price and the fair value.",
        "parameters": {"type": "object", "properties": {
            "consideration": {"type": "number", "description": "Sale price in rupees"},
            "fair_value": {"type": "number", "description": "Fair value of the land in rupees"}},
            "required": ["consideration", "fair_value"]}}},
    {"type": "function", "function": {
        "name": "check_tds",
        "description": "Check whether the buyer must deduct 1% TDS (section 194-IA) on a property purchase and compute the amount.",
        "parameters": {"type": "object", "properties": {
            "consideration": {"type": "number", "description": "Sale price in rupees"},
            "stamp_duty_value": {"type": "number", "description": "Value used for stamp duty (fair value) in rupees"},
            "seller_is_resident": {"type": "boolean"},
            "rural_agricultural_land": {"type": "boolean"}},
            "required": ["consideration", "stamp_duty_value"]}}},
]

_TOOLS = {"calc_stamp_duty_and_fee": calc_stamp_duty_and_fee, "check_tds": check_tds}


def run_tool(name: str, args: dict) -> dict:
    try:
        return _TOOLS[name](**args)
    except KeyError:
        return {"error": f"unknown tool {name}"}
    except (TypeError, ValueError) as exc:
        return {"error": str(exc)}
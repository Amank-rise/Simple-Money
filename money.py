"""Strict Decimal arithmetic for INR amounts, GST breakdown, gold weight, and SIP scheduling.

Zero floating-point math is used anywhere in this module. Every rounding
operation uses ROUND_HALF_UP to match Simplify Money / Kuber.AI receipts
(e.g., ₹10.00 total = ₹9.71 gold value + ₹0.29 GST at 3%).
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

INR_QUANT = Decimal("0.01")
GRAM_QUANT = Decimal("0.0001")
ZERO = Decimal("0")
ONE = Decimal("1")


class AmountValidationError(ValueError):
    """Raised when a monetary amount fails deterministic business validation."""

    def __init__(self, message: str, code: str = "invalid_amount") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass(frozen=True)
class GoldBreakdown:
    total_inr: Decimal
    gold_value_inr: Decimal
    gst_inr: Decimal
    gst_rate: Decimal
    price_per_gram: Decimal
    gold_grams: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "total_inr": format_inr(self.total_inr),
            "gold_value_inr": format_inr(self.gold_value_inr),
            "gst_inr": format_inr(self.gst_inr),
            "gst_rate": str(self.gst_rate.quantize(INR_QUANT, rounding=ROUND_HALF_UP)),
            "price_per_gram": format_inr(self.price_per_gram),
            "gold_grams": format_grams(self.gold_grams),
        }


def quantize_inr(value: Decimal) -> Decimal:
    return value.quantize(INR_QUANT, rounding=ROUND_HALF_UP)


def quantize_grams(value: Decimal) -> Decimal:
    return value.quantize(GRAM_QUANT, rounding=ROUND_HALF_UP)


def format_inr(value: Decimal) -> str:
    return f"{quantize_inr(value):.2f}"


def format_grams(value: Decimal) -> str:
    return f"{quantize_grams(value):.4f}"


def parse_decimal_strict(raw: object, field_name: str = "amount_inr") -> Decimal:
    """Parse an input value into a finite Decimal without floating-point arithmetic."""
    if isinstance(raw, bool):
        raise AmountValidationError(f"{field_name} must be a numeric amount, not a boolean.")
    if isinstance(raw, Decimal):
        value = raw
    elif isinstance(raw, int):
        value = Decimal(raw)
    elif isinstance(raw, str):
        cleaned = raw.strip().replace(",", "").replace("₹", "")
        if not cleaned:
            raise AmountValidationError(f"{field_name} cannot be empty.")
        if len(cleaned) > 64:
            raise AmountValidationError(
                f"{field_name} is too long to be a valid monetary amount.",
                code="invalid_amount",
            )
        try:
            value = Decimal(cleaned)
        except InvalidOperation as exc:
            raise AmountValidationError(f"{field_name} must be a valid decimal number.") from exc
    else:
        # Defensive conversion for JSON numbers decoded before custom parsing.
        raw_str = str(raw)
        if len(raw_str) > 64:
            raise AmountValidationError(
                f"{field_name} is too long to be a valid monetary amount.",
                code="invalid_amount",
            )
        try:
            value = Decimal(raw_str)
        except InvalidOperation as exc:
            raise AmountValidationError(f"{field_name} must be a valid decimal number.") from exc

    if not value.is_finite():
        raise AmountValidationError(f"{field_name} must be a finite number.")
    return value


def validate_purchase_amount(
    raw: object,
    *,
    min_inr: Decimal = Decimal("10.00"),
    max_inr: Decimal = Decimal("200000.00"),
) -> Decimal:
    """Validate and quantize a digital gold purchase amount in INR."""
    amount = parse_decimal_strict(raw, "amount_inr")

    if amount <= ZERO:
        raise AmountValidationError(
            "Purchase amount must be greater than ₹0.00.",
            code="non_positive_amount",
        )

    # Check upper bound BEFORE quantize() so huge exponents like '1e9999999'
    # return a clean 400 error instead of raising decimal.InvalidOperation (500).
    if amount > max_inr:
        raise AmountValidationError(
            f"Maximum single transaction limit is ₹{format_inr(max_inr)}. "
            "Please enter a smaller amount.",
            code="above_maximum",
        )

    try:
        quantized = quantize_inr(amount)
    except InvalidOperation as exc:
        raise AmountValidationError(
            f"{amount} is not a valid INR amount.",
            code="invalid_amount",
        ) from exc

    if quantized <= ZERO:
        raise AmountValidationError(
            f"Purchase amount is too small. Minimum purchase is ₹{format_inr(min_inr)}.",
            code="below_minimum",
        )

    if quantized < min_inr:
        raise AmountValidationError(
            f"Minimum digital gold purchase is ₹{format_inr(min_inr)}. "
            f"You entered ₹{format_inr(quantized)}.",
            code="below_minimum",
        )

    if quantized > max_inr:
        raise AmountValidationError(
            f"Maximum single transaction limit is ₹{format_inr(max_inr)}. "
            f"You entered ₹{format_inr(quantized)}.",
            code="above_maximum",
        )

    return quantized


def calculate_gold_breakdown(
    total_inr: Decimal,
    price_per_gram: Decimal,
    gst_rate: Decimal = Decimal("0.03"),
) -> GoldBreakdown:
    """Compute GST-inclusive digital gold purchase breakdown.

    Formula (matches live Kuber.AI receipt):
      total_inr      -> quantized to 2 dp (ROUND_HALF_UP)
      gold_value_inr -> total_inr / (1 + gst_rate), quantized to 2 dp (ROUND_HALF_UP)
      gst_inr        -> total_inr - gold_value_inr (guarantees exact sum reconciliation)
      gold_grams     -> gold_value_inr / price_per_gram, quantized to 4 dp (ROUND_HALF_UP)
    """
    if price_per_gram <= ZERO:
        raise AmountValidationError("Gold price per gram must be positive.", code="invalid_price")
    if gst_rate < ZERO:
        raise AmountValidationError("GST rate cannot be negative.", code="invalid_gst_rate")

    total = quantize_inr(total_inr)
    divisor = ONE + gst_rate
    gold_value = quantize_inr(total / divisor)
    gst_amount = quantize_inr(total - gold_value)
    grams = quantize_grams(gold_value / price_per_gram)

    return GoldBreakdown(
        total_inr=total,
        gold_value_inr=gold_value,
        gst_inr=gst_amount,
        gst_rate=gst_rate,
        price_per_gram=quantize_inr(price_per_gram),
        gold_grams=grams,
    )


def clamp_day_to_month(year: int, month: int, anchor_day: int) -> date:
    """Clamp anchor_day to the last valid calendar day of (year, month)."""
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(anchor_day, last_day))


def compute_next_due_date(current_due: date, frequency: str, anchor_day: int) -> date:
    """Compute the next SIP due date, preserving anchor_day across shorter months.

    Examples (monthly, anchor_day=31):
      2027-01-31 -> 2027-02-28 -> 2027-03-31 -> 2027-04-30 -> 2027-05-31
      2028-01-31 -> 2028-02-29 (leap year) -> 2028-03-31
    """
    freq = frequency.lower()
    if freq == "daily":
        return current_due + timedelta(days=1)
    if freq == "weekly":
        return current_due + timedelta(days=7)
    if freq == "monthly":
        next_month = current_due.month + 1
        next_year = current_due.year
        if next_month > 12:
            next_month = 1
            next_year += 1
        return clamp_day_to_month(next_year, next_month, anchor_day)
    raise ValueError(f"Unsupported SIP frequency: {frequency}")

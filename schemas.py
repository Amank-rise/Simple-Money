"""Pydantic v2 request and response schemas for Kuber.AI Digital Gold Backend."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

SIPFrequency = Literal["daily", "weekly", "monthly"]
SIPStatus = Literal["active", "paused", "cancelled"]
ChatLanguage = Literal["en", "hinglish"]


class SuggestedAction(BaseModel):
    type: Literal["purchase", "create_sip", "check_price", "view_ledger", "none"]
    label: str = Field(..., max_length=40, description="Short, complete UI action label.")
    endpoint: str | None = None
    method: Literal["GET", "POST"] | None = None
    payload: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    user_id: str
    intent: str
    language: ChatLanguage
    reply: str
    llm_provider: str
    guardrail_triggered: bool = False
    quote: dict[str, str] | None = None
    suggested_action: SuggestedAction
    quick_replies: list[str] = Field(default_factory=list)


class PurchaseRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    amount_inr: str | int | Decimal = Field(
        ...,
        description="Total INR amount (3% GST inclusive), e.g. '500.00'.",
        examples=["500.00"],
    )
    simulate_price_outage: bool = False


class PurchaseResponse(BaseModel):
    id: str
    idempotency_key: str
    user_id: str
    amount_inr: str
    gold_value_inr: str
    gst_inr: str
    gst_rate: str
    price_per_gram: str
    gold_grams: str
    price_source: str
    status: str
    source_sip_id: str | None = None
    sip_due_date: str | None = None
    created_at: str
    idempotent_replay: bool = False


class SIPCreateRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    amount_inr: str | int | Decimal = Field(..., examples=["1000.00"])
    frequency: SIPFrequency
    start_date: date


class SIPExecuteRequest(BaseModel):
    execution_date: date | None = Field(
        default=None,
        description="Optional override due date (defaults to the SIP's next_due_date).",
    )
    simulate_price_outage: bool = False


class SIPResponse(BaseModel):
    id: str
    idempotency_key: str
    user_id: str
    amount_inr: str
    frequency: SIPFrequency
    start_date: str
    anchor_day: int
    next_due_date: str
    status: SIPStatus
    instalments_executed: int
    created_at: str
    updated_at: str
    idempotent_replay: bool = False


class SIPExecuteResponse(BaseModel):
    sip: SIPResponse
    purchase: PurchaseResponse
    idempotent_replay: bool = False


class LedgerSummary(BaseModel):
    purchase_count: int
    sip_count: int
    total_spent_inr: str
    total_gold_value_inr: str
    total_gst_inr: str
    total_gold_grams: str


class LedgerResponse(BaseModel):
    user_id: str
    summary: LedgerSummary
    purchases: list[PurchaseResponse]
    sips: list[SIPResponse]


class LogEntry(BaseModel):
    timestamp: str
    level: str
    request_id: str | None = None
    user_id: str | None = None
    event: str
    payload: dict[str, Any] = Field(default_factory=dict)


class UserLogsResponse(BaseModel):
    user_id: str
    event_count: int
    events: list[LogEntry]


class PriceResponse(BaseModel):
    price_per_gram: str
    currency: str
    purity: str
    price_source: str
    fetched_at: str


class HealthResponse(BaseModel):
    status: str
    version: str
    db_ok: bool
    cached_price_available: bool
    llm_mode: str

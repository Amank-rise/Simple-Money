"""FastAPI entrypoint for the Kuber.AI Digital Gold Backend."""

from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
from typing import AsyncIterator
from uuid import uuid4

from fastapi import Body, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from config import get_settings
from db import (
    compute_request_hash,
    db_session,
    get_latest_cached_price,
    init_db,
    row_to_purchase_dict,
    row_to_sip_dict,
    utc_now_iso,
    write_transaction,
)
from llm_service import generate_chat_response
from logger import log_event, read_user_logs, request_id_var, user_id_var
from money import (
    ZERO,
    AmountValidationError,
    calculate_gold_breakdown,
    compute_next_due_date,
    format_grams,
    format_inr,
    validate_purchase_amount,
)
from price_service import PriceUnavailableError, get_gold_price
from schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    LedgerResponse,
    LedgerSummary,
    PriceResponse,
    PurchaseRequest,
    PurchaseResponse,
    SIPCreateRequest,
    SIPExecuteRequest,
    SIPExecuteResponse,
    SIPResponse,
    UserLogsResponse,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    init_db(settings.db_path)
    llm_mode = (
        "gemini"
        if settings.gemini_api_key
        else "groq"
        if settings.groq_api_key
        else "deterministic_fallback"
    )
    log_event(
        "app_started",
        payload={
            "version": settings.app_version,
            "db_path": str(settings.db_path),
            "log_path": str(settings.log_path),
            "llm_mode": llm_mode,
        },
    )
    yield


app = FastAPI(
    title="Kuber.AI Digital Gold Backend",
    description=(
        "Production-grade FastAPI backend reproducing and improving Simplify Money's "
        "Kuber.AI digital gold purchase journey with strict Decimal math, SQLite "
        "idempotency, recurring SIPs, and guardrail-wrapped conversational guidance."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    incoming_req_id = request.headers.get("X-Request-ID")
    req_id = incoming_req_id.strip() if incoming_req_id and incoming_req_id.strip() else f"req_{uuid4().hex[:12]}"
    req_token = request_id_var.set(req_id)
    user_token = user_id_var.set(None)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_var.reset(req_token)
        user_id_var.reset(user_token)


def _require_idempotency_key(raw_key: str | None) -> str:
    if raw_key is None or not raw_key.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required header: Idempotency-Key",
        )
    key = raw_key.strip()
    if len(key) > 200:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Idempotency-Key header must be 200 characters or fewer.",
        )
    return key


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    settings = get_settings()
    db_ok = False
    cached_ok = False
    try:
        with db_session() as conn:
            conn.execute("SELECT 1;").fetchone()
            db_ok = True
            cached_ok = get_latest_cached_price(conn) is not None
    except Exception:  # noqa: BLE001
        db_ok = False

    llm_mode = (
        "gemini"
        if settings.gemini_api_key
        else "groq"
        if settings.groq_api_key
        else "deterministic_fallback"
    )
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=settings.app_version,
        db_ok=db_ok,
        cached_price_available=cached_ok,
        llm_mode=llm_mode,
    )


@app.get("/price", response_model=PriceResponse, tags=["pricing"])
def get_price(simulate_price_outage: bool = False) -> PriceResponse:
    settings = get_settings()
    try:
        with db_session() as conn:
            quote = get_gold_price(conn, simulate_price_outage=simulate_price_outage)
    except PriceUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return PriceResponse(
        price_per_gram=format_inr(quote.price_per_gram),
        currency=quote.currency,
        purity=settings.gold_purity,
        price_source=quote.price_source,
        fetched_at=quote.fetched_at,
    )


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(body: ChatRequest) -> ChatResponse:
    user_id_var.set(body.user_id)
    log_event(
        "chat_received",
        user_id=body.user_id,
        payload={"message": body.message},
    )

    try:
        with db_session() as conn:
            price_quote = get_gold_price(conn, user_id=body.user_id)
    except PriceUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    result = generate_chat_response(body.user_id, body.message, price_quote)

    log_event(
        "chat_responded",
        user_id=body.user_id,
        payload={
            "intent": result.intent,
            "language": result.language,
            "llm_provider": result.llm_provider,
            "guardrail_triggered": result.guardrail_triggered,
            "suggested_action_type": result.suggested_action.type,
            "price_source": price_quote.price_source,
        },
    )
    return result


@app.post(
    "/purchase",
    response_model=PurchaseResponse,
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": PurchaseResponse, "description": "Idempotent replay"}},
    tags=["purchases"],
)
def create_purchase(
    body: PurchaseRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> PurchaseResponse | JSONResponse:
    user_id_var.set(body.user_id)
    key = _require_idempotency_key(idempotency_key)
    settings = get_settings()

    try:
        amount_inr = validate_purchase_amount(
            body.amount_inr,
            min_inr=settings.min_purchase_inr,
            max_inr=settings.max_purchase_inr,
        )
    except AmountValidationError as exc:
        log_event(
            "purchase_rejected",
            level="WARNING",
            user_id=body.user_id,
            payload={"reason": exc.code, "message": exc.message, "raw_amount": str(body.amount_inr)},
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message) from exc

    req_hash = compute_request_hash("purchase", body.user_id, format_inr(amount_inr))

    try:
        with db_session() as conn:
            with write_transaction(conn):
                existing = conn.execute(
                    "SELECT * FROM purchases WHERE idempotency_key = ?;",
                    (key,),
                ).fetchone()
                if existing is not None:
                    if existing["request_hash"] != req_hash:
                        log_event(
                            "purchase_idempotency_conflict",
                            level="WARNING",
                            user_id=body.user_id,
                            payload={"idempotency_key": key},
                        )
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail="Idempotency-Key was already used with a different purchase payload.",
                        )
                    payload = row_to_purchase_dict(existing, idempotent_replay=True)
                    log_event(
                        "purchase_idempotent_replay",
                        user_id=body.user_id,
                        payload={"purchase_id": existing["id"], "idempotency_key": key},
                    )
                    return JSONResponse(status_code=status.HTTP_200_OK, content=payload)

                quote = get_gold_price(
                    conn,
                    simulate_price_outage=body.simulate_price_outage,
                    user_id=body.user_id,
                )
                breakdown = calculate_gold_breakdown(
                    amount_inr,
                    quote.price_per_gram,
                    settings.gst_rate,
                )
                purchase_id = f"pur_{uuid4().hex[:12]}"
                created_at = utc_now_iso()
                conn.execute(
                    """
                    INSERT INTO purchases (
                        id, idempotency_key, request_hash, user_id,
                        amount_inr, gold_value_inr, gst_inr, gst_rate,
                        price_per_gram, gold_grams, price_source, status,
                        source_sip_id, sip_due_date, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', NULL, NULL, ?);
                    """,
                    (
                        purchase_id,
                        key,
                        req_hash,
                        body.user_id,
                        format_inr(breakdown.total_inr),
                        format_inr(breakdown.gold_value_inr),
                        format_inr(breakdown.gst_inr),
                        str(breakdown.gst_rate.quantize(Decimal("0.01"))),
                        format_inr(breakdown.price_per_gram),
                        format_grams(breakdown.gold_grams),
                        quote.price_source,
                        created_at,
                    ),
                )
                row = conn.execute("SELECT * FROM purchases WHERE id = ?;", (purchase_id,)).fetchone()
    except PriceUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except sqlite3.IntegrityError:
        # Rare cross-process race fallback: return the committed row cleanly.
        with db_session() as conn:
            existing = conn.execute(
                "SELECT * FROM purchases WHERE idempotency_key = ?;",
                (key,),
            ).fetchone()
            if existing is not None and existing["request_hash"] == req_hash:
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content=row_to_purchase_dict(existing, idempotent_replay=True),
                )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Duplicate idempotency key conflict.",
        )

    assert row is not None
    result = row_to_purchase_dict(row, idempotent_replay=False)
    response.status_code = status.HTTP_201_CREATED
    log_event(
        "purchase_created",
        user_id=body.user_id,
        payload={
            "purchase_id": result["id"],
            "idempotency_key": key,
            "amount_inr": result["amount_inr"],
            "gold_value_inr": result["gold_value_inr"],
            "gst_inr": result["gst_inr"],
            "gold_grams": result["gold_grams"],
            "price_per_gram": result["price_per_gram"],
            "price_source": result["price_source"],
        },
    )
    return PurchaseResponse(**result)


@app.post(
    "/sip",
    response_model=SIPResponse,
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": SIPResponse, "description": "Idempotent replay"}},
    tags=["sip"],
)
def create_sip(
    body: SIPCreateRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> SIPResponse | JSONResponse:
    user_id_var.set(body.user_id)
    key = _require_idempotency_key(idempotency_key)
    settings = get_settings()

    try:
        amount_inr = validate_purchase_amount(
            body.amount_inr,
            min_inr=settings.min_purchase_inr,
            max_inr=settings.max_purchase_inr,
        )
    except AmountValidationError as exc:
        log_event(
            "sip_rejected",
            level="WARNING",
            user_id=body.user_id,
            payload={"reason": exc.code, "message": exc.message},
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message) from exc

    today = date.today()
    if body.start_date < today:
        msg = (
            f"start_date cannot be in the past. Received {body.start_date.isoformat()}, "
            f"earliest allowed date is {today.isoformat()}."
        )
        log_event(
            "sip_rejected",
            level="WARNING",
            user_id=body.user_id,
            payload={"reason": "past_start_date", "start_date": body.start_date.isoformat()},
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

    req_hash = compute_request_hash(
        "sip",
        body.user_id,
        format_inr(amount_inr),
        body.frequency,
        body.start_date.isoformat(),
    )

    with db_session() as conn:
        with write_transaction(conn):
            existing = conn.execute(
                "SELECT * FROM sips WHERE idempotency_key = ?;",
                (key,),
            ).fetchone()
            if existing is not None:
                if existing["request_hash"] != req_hash:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Idempotency-Key was already used with a different SIP payload.",
                    )
                payload = row_to_sip_dict(existing, idempotent_replay=True)
                log_event(
                    "sip_idempotent_replay",
                    user_id=body.user_id,
                    payload={"sip_id": existing["id"], "idempotency_key": key},
                )
                return JSONResponse(status_code=status.HTTP_200_OK, content=payload)

            sip_id = f"sip_{uuid4().hex[:12]}"
            now = utc_now_iso()
            anchor_day = body.start_date.day
            conn.execute(
                """
                INSERT INTO sips (
                    id, idempotency_key, request_hash, user_id,
                    amount_inr, frequency, start_date, anchor_day,
                    next_due_date, status, instalments_executed,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', 0, ?, ?);
                """,
                (
                    sip_id,
                    key,
                    req_hash,
                    body.user_id,
                    format_inr(amount_inr),
                    body.frequency,
                    body.start_date.isoformat(),
                    anchor_day,
                    body.start_date.isoformat(),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()

    assert row is not None
    result = row_to_sip_dict(row, idempotent_replay=False)
    response.status_code = status.HTTP_201_CREATED
    log_event(
        "sip_created",
        user_id=body.user_id,
        payload={
            "sip_id": result["id"],
            "idempotency_key": key,
            "amount_inr": result["amount_inr"],
            "frequency": result["frequency"],
            "start_date": result["start_date"],
            "anchor_day": result["anchor_day"],
        },
    )
    return SIPResponse(**result)


@app.post(
    "/sip/{sip_id}/execute",
    response_model=SIPExecuteResponse,
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": SIPExecuteResponse, "description": "Instalment replay"}},
    tags=["sip"],
)
def execute_sip(
    sip_id: str,
    response: Response,
    body: SIPExecuteRequest | None = Body(default=None),
) -> SIPExecuteResponse | JSONResponse:
    req = body or SIPExecuteRequest()
    settings = get_settings()

    try:
        with db_session() as conn:
            with write_transaction(conn):
                sip_row = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()
                if sip_row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"SIP '{sip_id}' not found.",
                    )

                user_id = str(sip_row["user_id"])
                user_id_var.set(user_id)

                if sip_row["status"] != "active":
                    msg = f"Cannot execute SIP '{sip_id}' because its status is '{sip_row['status']}'."
                    log_event(
                        "sip_execute_rejected",
                        level="WARNING",
                        user_id=user_id,
                        payload={"sip_id": sip_id, "status": sip_row["status"]},
                    )
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

                due_date = req.execution_date or date.fromisoformat(sip_row["next_due_date"])
                due_date_str = due_date.isoformat()
                idem_key = f"sip:{sip_id}:{due_date_str}"

                existing_purchase = conn.execute(
                    "SELECT * FROM purchases WHERE idempotency_key = ?;",
                    (idem_key,),
                ).fetchone()
                if existing_purchase is not None:
                    log_event(
                        "sip_instalment_replay",
                        user_id=user_id,
                        payload={
                            "sip_id": sip_id,
                            "due_date": due_date_str,
                            "purchase_id": existing_purchase["id"],
                        },
                    )
                    replay_payload = {
                        "sip": row_to_sip_dict(sip_row, idempotent_replay=False),
                        "purchase": row_to_purchase_dict(existing_purchase, idempotent_replay=True),
                        "idempotent_replay": True,
                    }
                    return JSONResponse(status_code=status.HTTP_200_OK, content=replay_payload)

                amount_inr = Decimal(sip_row["amount_inr"])
                quote = get_gold_price(
                    conn,
                    simulate_price_outage=req.simulate_price_outage,
                    user_id=user_id,
                )
                breakdown = calculate_gold_breakdown(
                    amount_inr,
                    quote.price_per_gram,
                    settings.gst_rate,
                )
                purchase_id = f"pur_{uuid4().hex[:12]}"
                now = utc_now_iso()
                req_hash = compute_request_hash("sip_exec", sip_id, due_date_str, format_inr(amount_inr))

                conn.execute(
                    """
                    INSERT INTO purchases (
                        id, idempotency_key, request_hash, user_id,
                        amount_inr, gold_value_inr, gst_inr, gst_rate,
                        price_per_gram, gold_grams, price_source, status,
                        source_sip_id, sip_due_date, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, ?, ?);
                    """,
                    (
                        purchase_id,
                        idem_key,
                        req_hash,
                        user_id,
                        format_inr(breakdown.total_inr),
                        format_inr(breakdown.gold_value_inr),
                        format_inr(breakdown.gst_inr),
                        str(breakdown.gst_rate.quantize(Decimal("0.01"))),
                        format_inr(breakdown.price_per_gram),
                        format_grams(breakdown.gold_grams),
                        quote.price_source,
                        sip_id,
                        due_date_str,
                        now,
                    ),
                )

                next_due = compute_next_due_date(
                    due_date,
                    str(sip_row["frequency"]),
                    int(sip_row["anchor_day"]),
                )
                conn.execute(
                    """
                    UPDATE sips
                    SET next_due_date = ?,
                        instalments_executed = instalments_executed + 1,
                        updated_at = ?
                    WHERE id = ?;
                    """,
                    (next_due.isoformat(), now, sip_id),
                )

                updated_sip = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()
                new_purchase = conn.execute("SELECT * FROM purchases WHERE id = ?;", (purchase_id,)).fetchone()
    except PriceUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    assert updated_sip is not None and new_purchase is not None
    response.status_code = status.HTTP_201_CREATED
    log_event(
        "sip_instalment_executed",
        user_id=str(updated_sip["user_id"]),
        payload={
            "sip_id": sip_id,
            "purchase_id": purchase_id,
            "idempotency_key": idem_key,
            "executed_due_date": due_date_str,
            "next_due_date": updated_sip["next_due_date"],
            "amount_inr": new_purchase["amount_inr"],
            "gold_grams": new_purchase["gold_grams"],
            "price_source": new_purchase["price_source"],
        },
    )
    return SIPExecuteResponse(
        sip=SIPResponse(**row_to_sip_dict(updated_sip)),
        purchase=PurchaseResponse(**row_to_purchase_dict(new_purchase)),
        idempotent_replay=False,
    )


@app.post("/sip/{sip_id}/pause", response_model=SIPResponse, tags=["sip"])
def pause_sip(sip_id: str) -> SIPResponse:
    with db_session() as conn:
        with write_transaction(conn):
            sip_row = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()
            if sip_row is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"SIP '{sip_id}' not found.")
            if sip_row["status"] == "cancelled":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Cannot pause a cancelled SIP.",
                )
            user_id_var.set(str(sip_row["user_id"]))
            conn.execute(
                "UPDATE sips SET status = 'paused', updated_at = ? WHERE id = ?;",
                (utc_now_iso(), sip_id),
            )
            updated = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()

    assert updated is not None
    log_event(
        "sip_paused",
        user_id=str(updated["user_id"]),
        payload={"sip_id": sip_id},
    )
    return SIPResponse(**row_to_sip_dict(updated))


@app.post("/sip/{sip_id}/cancel", response_model=SIPResponse, tags=["sip"])
def cancel_sip(sip_id: str) -> SIPResponse:
    with db_session() as conn:
        with write_transaction(conn):
            sip_row = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()
            if sip_row is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"SIP '{sip_id}' not found.")
            user_id_var.set(str(sip_row["user_id"]))
            conn.execute(
                "UPDATE sips SET status = 'cancelled', updated_at = ? WHERE id = ?;",
                (utc_now_iso(), sip_id),
            )
            updated = conn.execute("SELECT * FROM sips WHERE id = ?;", (sip_id,)).fetchone()

    assert updated is not None
    log_event(
        "sip_cancelled",
        user_id=str(updated["user_id"]),
        payload={"sip_id": sip_id},
    )
    return SIPResponse(**row_to_sip_dict(updated))


@app.get("/ledger/{user_id}", response_model=LedgerResponse, tags=["ledger"])
def get_ledger(user_id: str) -> LedgerResponse:
    user_id_var.set(user_id)
    with db_session() as conn:
        purchase_rows = conn.execute(
            "SELECT * FROM purchases WHERE user_id = ? ORDER BY created_at ASC, id ASC;",
            (user_id,),
        ).fetchall()
        sip_rows = conn.execute(
            "SELECT * FROM sips WHERE user_id = ? ORDER BY created_at ASC, id ASC;",
            (user_id,),
        ).fetchall()

    purchases = [PurchaseResponse(**row_to_purchase_dict(r)) for r in purchase_rows]
    sips = [SIPResponse(**row_to_sip_dict(r)) for r in sip_rows]

    total_spent = sum((Decimal(p.amount_inr) for p in purchases), start=ZERO)
    total_gold_value = sum((Decimal(p.gold_value_inr) for p in purchases), start=ZERO)
    total_gst = sum((Decimal(p.gst_inr) for p in purchases), start=ZERO)
    total_grams = sum((Decimal(p.gold_grams) for p in purchases), start=ZERO)

    log_event(
        "ledger_viewed",
        user_id=user_id,
        payload={"purchase_count": len(purchases), "sip_count": len(sips)},
    )
    return LedgerResponse(
        user_id=user_id,
        summary=LedgerSummary(
            purchase_count=len(purchases),
            sip_count=len(sips),
            total_spent_inr=format_inr(total_spent),
            total_gold_value_inr=format_inr(total_gold_value),
            total_gst_inr=format_inr(total_gst),
            total_gold_grams=format_grams(total_grams),
        ),
        purchases=purchases,
        sips=sips,
    )


@app.get("/logs/{user_id}", response_model=UserLogsResponse, tags=["observability"])
def get_user_logs(user_id: str) -> UserLogsResponse:
    events = read_user_logs(user_id)
    return UserLogsResponse(
        user_id=user_id,
        event_count=len(events),
        events=events,  # type: ignore[arg-type]
    )

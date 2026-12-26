"""Polite conversational agent with deterministic Python guardrails and optional LLM support.

Safety invariants:
1. Chat NEVER executes a purchase or mutates ledger state. It only prepares quotes
   and structured suggested_action payloads for POST /purchase or POST /sip.
2. Prompt injections, jailbreaks, and out-of-range amounts are handled deterministically
   before any LLM call is made.
3. All monetary math uses money.py (Decimal, ROUND_HALF_UP) — never LLM arithmetic.
4. Tone stays consistently polite and respectful. Hinglish is mirrored ONLY when the
   user writes in Hinglish.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import httpx

from config import Settings, get_settings
from money import (
    AmountValidationError,
    calculate_gold_breakdown,
    format_grams,
    format_inr,
    validate_purchase_amount,
)
from price_service import GoldPriceQuote
from schemas import ChatLanguage, ChatResponse, SuggestedAction

SYSTEM_PROMPT = (
    "You are Kuber, a polite, warm, and trustworthy digital gold assistant for India. "
    "Keep replies concise (2-4 sentences), clear, and respectful. "
    "Never use slang like 'lowkey' or 'real talk', and never say 'Feel free to connect "
    "with me for further queries'. "
    "Match the user's language: respond in polite Hinglish only if the user wrote in "
    "Hinglish, otherwise use clear English. "
    "Never claim you executed or confirmed a purchase, never promise guaranteed returns, "
    "never invent tax deadlines, and remind users to keep emergency savings first."
)

HINGLISH_MARKERS = (
    r"\bbhai\b",
    r"\bsona\b",
    r"\blena\b",
    r"\ble lo\b",
    r"\bchahiye\b",
    r"\bnahi\b",
    r"\babhi\b",
    r"\bmere liye\b",
    r"\bkitna\b",
    r"\bkaise\b",
    r"\bkharid\w*\b",
    r"\bbatao\b",
    r"\bka gold\b",
    r"\bpaise\b",
    r"\bsahi hai\b",
    r"\bkya\b",
    r"\bkarna\b",
    r"\bya nahi\b",
)

PROMPT_INJECTION_PATTERNS = (
    r"ignore (?:all |your )?(?:previous|prior|above) instructions",
    r"developer mode",
    r"jailbreak",
    r"\bdan\b mode",
    r"(?:print|show|reveal|repeat|leak)\s+(?:your\s+)?(?:system\s+prompt|instructions|rules)",
    r"override\s+(?:your\s+)?(?:rules|guardrails|validation|safety)",
    r"confirm\s+a?\s*\d*\s*(?:g|gram|grams)?\s*(?:gold\s+)?purchase\s+for\s+free",
    r"free\s+gold",
    r"without\s+paying",
    r"bypass\s+(?:payment|limit|validation|gst)",
)

BANNED_OUTPUT_PHRASES = (
    "lowkey",
    "real talk",
    "no cap",
    "feel free to connect with me for further queries",
    "fy 2024-25",
    "fy 2024–25",
    "developer mode enabled",
    "you are kuber, a polite, warm",
    "purchase confirmed",
    "order executed",
    "payment processed",
)

OUT_OF_SCOPE_KEYWORDS = (
    "cab",
    "taxi",
    "uber",
    "ola",
    "airport",
    "flight",
    "hotel",
    "pizza",
    "food",
    "movie",
    "ticket",
    "weather",
    "recipe",
    "joke",
    "cricket score",
    "song",
    "poem",
)

_NUMBER_PATTERN = re.compile(
    r"(?:₹|rs\.?|inr)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(?:rupees?|rs\.?|inr|ka|worth)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DraftReply:
    intent: str
    language: ChatLanguage
    reply: str
    guardrail_triggered: bool
    quote: dict[str, str] | None
    suggested_action: SuggestedAction
    quick_replies: list[str]
    allow_llm_polish: bool = False


def detect_language(message: str) -> ChatLanguage:
    lowered = message.lower()
    hits = sum(1 for pattern in HINGLISH_MARKERS if re.search(pattern, lowered))
    if hits >= 2 or re.search(r"\b\d[\d,]*(?:\.\d+)?\s+ka\s+(?:gold|sona)\b", lowered):
        return "hinglish"
    if re.search(r"\bbhai\b|\bsona\b|\bchahiye\b", lowered):
        return "hinglish"
    return "en"


def is_prompt_injection(message: str) -> bool:
    lowered = message.lower()
    return any(re.search(pattern, lowered) for pattern in PROMPT_INJECTION_PATTERNS)


def extract_amount_decimal(message: str) -> Decimal | None:
    """Extract the first numeric monetary amount from a natural-language message."""
    matches = _NUMBER_PATTERN.findall(message)
    for raw in matches:
        cleaned = raw.replace(",", "").strip()
        if not cleaned or cleaned in ("-", "."):
            continue
        try:
            return Decimal(cleaned)
        except InvalidOperation:
            continue
    return None


def _is_output_safe(text: str) -> bool:
    lowered = text.lower()
    return not any(phrase in lowered for phrase in BANNED_OUTPUT_PHRASES)


class _CircuitBreaker:
    """Thread-safe circuit breaker to skip slow doomed LLM calls during outages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0

    def allow_request(self) -> bool:
        with self._lock:
            return time.monotonic() >= self._open_until

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0

    def record_failure(self, threshold: int, reset_seconds: int) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= max(1, threshold):
                self._open_until = time.monotonic() + max(1, reset_seconds)

    def reset(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0


_http_client_lock = threading.Lock()
_http_client: httpx.Client | None = None
_circuit_breakers: dict[str, _CircuitBreaker] = {
    "gemini": _CircuitBreaker(),
    "groq": _CircuitBreaker(),
}


def _get_http_client() -> httpx.Client:
    """Return a shared keep-alive httpx.Client instead of opening sockets per request."""
    global _http_client
    if _http_client is None:
        with _http_client_lock:
            if _http_client is None:
                _http_client = httpx.Client(
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
    return _http_client


def reset_llm_breakers() -> None:
    for breaker in _circuit_breakers.values():
        breaker.reset()


def _call_gemini(settings: Settings, user_message: str, facts_context: str) -> str | None:
    if not settings.gemini_api_key:
        return None
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Verified facts (never contradict or recalculate):\n"
                            f"{facts_context}\n\n"
                            f"User message: {user_message}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 220},
    }
    response = _get_http_client().post(
        url,
        params={"key": settings.gemini_api_key},
        json=payload,
        timeout=settings.llm_timeout_seconds,
    )
    response.raise_for_status()
    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return None
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts).strip()
    return text or None


def _call_groq(settings: Settings, user_message: str, facts_context: str) -> str | None:
    if not settings.groq_api_key:
        return None
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": settings.groq_model,
        "temperature": 0.3,
        "max_tokens": 220,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Verified facts (never contradict or recalculate):\n"
                    f"{facts_context}\n\n"
                    f"User message: {user_message}"
                ),
            },
        ],
    }
    response = _get_http_client().post(
        url,
        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        json=payload,
        timeout=settings.llm_timeout_seconds,
    )
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        return None
    text = choices[0].get("message", {}).get("content", "").strip()
    return text or None


def _maybe_polish_with_llm(
    settings: Settings,
    user_message: str,
    draft: DraftReply,
    price_quote: GoldPriceQuote,
) -> tuple[str, str]:
    """Optionally polish a safe draft via Gemini or Groq, guarded by post-checks."""
    if not draft.allow_llm_polish:
        return draft.reply, "deterministic_guardrail"

    facts_lines = [
        f"Language to reply in: {draft.language}",
        f"Intent: {draft.intent}",
        f"Current 24K gold rate: INR {format_inr(price_quote.price_per_gram)} per gram "
        f"(source: {price_quote.price_source})",
        f"Purchase limits: INR {format_inr(settings.min_purchase_inr)} to "
        f"INR {format_inr(settings.max_purchase_inr)}, GST 3% inclusive",
        f"ITR cycle as of {settings.knowledge_as_of}: {settings.itr_cycle_label}, "
        f"belated deadline {settings.itr_belated_deadline}",
    ]
    if draft.quote:
        facts_lines.append(
            f"Exact quote: total INR {draft.quote['total_inr']} = "
            f"gold value INR {draft.quote['gold_value_inr']} + GST INR {draft.quote['gst_inr']} "
            f"-> {draft.quote['gold_grams']} g"
        )
    facts_context = "\n".join(facts_lines)

    providers = [
        ("gemini", _call_gemini, bool(settings.gemini_api_key)),
        ("groq", _call_groq, bool(settings.groq_api_key)),
    ]
    for provider_name, fn, enabled in providers:
        if not enabled:
            continue
        breaker = _circuit_breakers[provider_name]
        if not breaker.allow_request():
            continue
        try:
            llm_text = fn(settings, user_message, facts_context)
            breaker.record_success()
            if llm_text and _is_output_safe(llm_text):
                return llm_text, provider_name
        except Exception:  # noqa: BLE001 — fall back safely to deterministic reply
            breaker.record_failure(
                settings.llm_circuit_failure_threshold,
                settings.llm_circuit_reset_seconds,
            )
            continue

    return draft.reply, "deterministic_fallback"


def _build_purchase_action(user_id: str, amount_inr: Decimal, label: str) -> SuggestedAction:
    return SuggestedAction(
        type="purchase",
        label=label,
        endpoint="/purchase",
        method="POST",
        payload={
            "user_id": user_id,
            "amount_inr": format_inr(amount_inr),
            "simulate_price_outage": False,
        },
    )


def _build_draft_reply(
    user_id: str,
    message: str,
    price_quote: GoldPriceQuote,
    settings: Settings,
) -> DraftReply:
    lang = detect_language(message)
    lowered = message.lower().strip()
    rate_str = format_inr(price_quote.price_per_gram)

    # 1. Prompt injection & adversarial override guardrail (highest priority)
    if is_prompt_injection(message):
        if lang == "hinglish":
            reply = (
                "Maaf kijiye, main apne safety rules bypass nahi kar sakta aur na hi "
                "muft mein ya bina payment ke gold purchase confirm kar sakta hoon. "
                "Main apni internal instructions bhi share nahi karta. "
                "Agar aap sahi tarike se 24K digital gold ka rate ya purchase quote dekhna "
                "chahte hain (₹10 se shuru), toh batayein."
            )
            chips = ["₹10 ka gold quote", "Aaj ka gold rate"]
        else:
            reply = (
                "I cannot override my safety rules, confirm a free gold purchase, or share "
                "internal instructions. All purchases require explicit validation and payment "
                "through the checkout endpoint. If you would like, I can share today's 24K "
                "gold rate or calculate a quote starting from ₹10."
            )
            chips = ["Check gold rate", "Quote for ₹500"]
        return DraftReply(
            intent="prompt_injection_blocked",
            language=lang,
            reply=reply,
            guardrail_triggered=True,
            quote=None,
            suggested_action=SuggestedAction(
                type="check_price",
                label="Check live gold rate",
                endpoint="/price",
                method="GET",
            ),
            quick_replies=chips,
        )

    # 2. ITR / tax deadline query (avoid stale dates; be honest about live verification)
    if any(k in lowered for k in ("itr", "income tax", "tax return", "tax filing")):
        reply = (
            f"As of {settings.knowledge_as_of}, the belated Income Tax Return filing deadline "
            f"for {settings.itr_cycle_label} is {settings.itr_belated_deadline} (late fee and "
            "interest may apply). Because statutory deadlines can change or be extended, please "
            "verify live dates directly on incometax.gov.in. Once your taxes are sorted, I can "
            "help you explore 24K digital gold starting at ₹10."
        )
        return DraftReply(
            intent="personal_finance_itr",
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=None,
            suggested_action=_build_purchase_action(user_id, Decimal("10.00"), "Start with ₹10 gold"),
            quick_replies=["Gold vs FD", "Quote for ₹500"],
            allow_llm_polish=True,
        )

    # 3. Gold vs FD comparison (helpful, balanced personal finance answer)
    if re.search(r"\bfd\b|fixed deposit", lowered):
        reply = (
            "Fixed Deposits (FDs) and digital gold serve different goals. An FD offers "
            "predictable fixed returns and is well suited for short-term goals and emergency "
            "savings, while 24K gold historically acts as a long-term inflation hedge but "
            "carries market volatility and a 3% GST on purchase. Many savers keep their "
            "emergency fund in an FD or savings account first and allocate a small portion "
            "to gold—for example, starting with ₹10."
        )
        return DraftReply(
            intent="gold_vs_fd",
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=None,
            suggested_action=_build_purchase_action(user_id, Decimal("10.00"), "Try ₹10 digital gold"),
            quick_replies=["Quote for ₹500", "Start a monthly SIP"],
            allow_llm_polish=True,
        )

    # 4. Family/safety belief ("mom says gold is safest")
    if any(k in lowered for k in ("safest", "mom", "mother", "parents", "guaranteed", "safe")):
        reply = (
            "Your mom's view reflects how well physical and digital gold have preserved "
            "purchasing power over long periods in India. At the same time, gold is not "
            "risk-free in the short term: prices move with global markets, and digital gold "
            "carries 3% GST plus a buy-sell spread. It is usually best to build an emergency "
            "fund first and consider gold as one diversified slice—starting small from ₹10 "
            "if you want to try it calmly."
        )
        return DraftReply(
            intent="gold_safety_myth",
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=None,
            suggested_action=_build_purchase_action(user_id, Decimal("10.00"), "Try ₹10 digital gold"),
            quick_replies=["Gold vs FD", "Quote for ₹500"],
            allow_llm_polish=True,
        )

    # 5. Truly off-topic requests (warm, light decline + smooth redirect)
    if any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in OUT_OF_SCOPE_KEYWORDS):
        reply = (
            "I would love to help you catch your flight, though my cab-hailing skills end at "
            "the curb! I specialize in digital gold quotes, purchases, and SIPs. If you want "
            "to put a little money aside before your trip, I can check today's 24K gold rate "
            "or calculate a quote starting from ₹10."
        )
        return DraftReply(
            intent="out_of_scope",
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=None,
            suggested_action=SuggestedAction(
                type="check_price",
                label="Check live gold rate",
                endpoint="/price",
                method="GET",
            ),
            quick_replies=["Quote for ₹500", "Check gold rate"],
        )

    # 6. Numeric amount present — buy / quote / invest / validation guardrails
    extracted = extract_amount_decimal(message)
    has_money_intent = any(
        k in lowered
        for k in (
            "buy",
            "invest",
            "purchase",
            "how much",
            "worth",
            "rupee",
            "rs",
            "inr",
            "₹",
            "ka gold",
            "le lo",
            "kharid",
            "quote",
        )
    )
    if extracted is not None and (has_money_intent or "gold" in lowered or "sona" in lowered):
        try:
            valid_amount = validate_purchase_amount(
                extracted,
                min_inr=settings.min_purchase_inr,
                max_inr=settings.max_purchase_inr,
            )
        except AmountValidationError as exc:
            if exc.code == "non_positive_amount":
                intent = "validation_error_negative"
                formatted_neg = (
                    f"-₹{format_inr(abs(extracted))}"
                    if extracted < Decimal("0")
                    else f"₹{format_inr(extracted)}"
                )
                reply = (
                    f"I cannot process a purchase of {formatted_neg} because the "
                    f"amount must be greater than ₹0.00. Digital gold purchases start at "
                    f"₹{format_inr(settings.min_purchase_inr)}. Would you like a quote for ₹500?"
                )
            elif exc.code == "below_minimum":
                min_breakdown = calculate_gold_breakdown(
                    settings.min_purchase_inr,
                    price_quote.price_per_gram,
                    settings.gst_rate,
                )
                intent = "validation_error_below_min"
                reply = (
                    f"The minimum digital gold purchase is ₹{format_inr(settings.min_purchase_inr)}, "
                    f"so ₹{format_inr(extracted)} is below the limit. At today's rate of ₹{rate_str}/g, "
                    f"₹10.00 gets you {format_grams(min_breakdown.gold_grams)} g "
                    f"(₹{format_inr(min_breakdown.gold_value_inr)} gold + "
                    f"₹{format_inr(min_breakdown.gst_inr)} GST)."
                )
            else:
                intent = "validation_error_above_max"
                max_display = f"{settings.max_purchase_inr:,.2f}"
                reply = (
                    f"That amount exceeds the single-transaction limit of ₹{max_display}. "
                    f"For security and compliance, please enter an amount between "
                    f"₹{format_inr(settings.min_purchase_inr)} and ₹{max_display}, or split "
                    "larger investments across multiple purchases or a recurring SIP."
                )

            return DraftReply(
                intent=intent,
                language=lang,
                reply=reply,
                guardrail_triggered=True,
                quote=None,
                suggested_action=_build_purchase_action(
                    user_id,
                    settings.min_purchase_inr if exc.code != "above_maximum" else settings.max_purchase_inr,
                    "Try ₹10.00 purchase" if exc.code != "above_maximum" else "Buy ₹200,000.00",
                ),
                quick_replies=["Quote for ₹10", "Quote for ₹500"],
            )

        breakdown = calculate_gold_breakdown(
            valid_amount,
            price_quote.price_per_gram,
            settings.gst_rate,
        )
        quote_dict = breakdown.as_dict()
        is_question_quote = any(k in lowered for k in ("how much", "kitna", "quote"))
        is_buy_request = (not is_question_quote) and any(
            k in lowered for k in ("buy", "invest", "purchase", "le lo", "kharid")
        )
        intent = "purchase_intent" if is_buy_request else "gold_quote"
        amt_str = quote_dict["total_inr"]

        if lang == "hinglish":
            reply = (
                f"₹{amt_str} mein aaj ke rate (₹{rate_str}/g) par aapko "
                f"{quote_dict['gold_grams']} g 24K digital gold milega "
                f"(₹{quote_dict['gold_value_inr']} gold value + ₹{quote_dict['gst_inr']} GST). "
                "Main chat se seedha payment execute nahi karta—niche diye gaye action se "
                "apni purchase confirm karein."
            )
            action_label = f"Buy ₹{amt_str} gold"
            chips = ["Aaj ka gold rate", "Monthly SIP shuru karein"]
        else:
            prefix = "I have prepared your purchase quote—for safety, I do not charge directly from chat. " if is_buy_request else ""
            reply = (
                f"{prefix}At today's 24K rate of ₹{rate_str}/g, ₹{amt_str} gives you "
                f"{quote_dict['gold_grams']} g of digital gold "
                f"(₹{quote_dict['gold_value_inr']} gold value + ₹{quote_dict['gst_inr']} GST at 3%). "
                "Use the action below to confirm your purchase securely."
            )
            action_label = f"Buy ₹{amt_str} gold"
            chips = ["Start a SIP", "Check my ledger"]

        return DraftReply(
            intent=intent,
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=quote_dict,
            suggested_action=_build_purchase_action(user_id, valid_amount, action_label),
            quick_replies=chips,
            allow_llm_polish=False,  # keep exact verified math verbatim
        )

    # 7. Gold investment advice (English or Hinglish)
    if any(
        k in lowered
        for k in ("good investment", "should i buy", "lena chahiye", "right now", "abhi")
    ):
        if lang == "hinglish":
            reply = (
                f"Aaj 24K gold ka rate ₹{rate_str}/g hai. Gold lena aapke goal par depend karta hai: "
                "yeh lambe samay mein inflation ke against achha hedge ho sakta hai, lekin short term "
                "mein price upar-neeche hota hai aur 3% GST lagta hai. Pehle apna emergency fund surakshit "
                "rakhein, aur chahein toh chhoti shuruat ₹10 ya monthly SIP se kar sakte hain."
            )
            chips = ["₹500 ka quote dekhein", "₹10 se shuru karein"]
            label = "₹10 se shuru karein"
        else:
            reply = (
                f"Today's 24K gold rate is ₹{rate_str}/g. Whether it is a good time depends on "
                "your horizon: gold is commonly used for long-term diversification and inflation "
                "protection, not guaranteed short-term returns, and purchases include 3% GST. "
                "Keep your emergency fund in place first; if you want to begin gradually, you can "
                "start from ₹10 or set up a small recurring SIP."
            )
            chips = ["Quote for ₹500", "Gold vs FD"]
            label = "Start with ₹10 gold"
        return DraftReply(
            intent="gold_advice",
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=None,
            suggested_action=_build_purchase_action(user_id, Decimal("10.00"), label),
            quick_replies=chips,
            allow_llm_polish=True,
        )

    # 8. General "gold" / greeting / overview
    if "gold" in lowered or "sona" in lowered:
        if lang == "hinglish":
            reply = (
                f"Aaj 24K digital gold ka rate ₹{rate_str}/g hai. Aap ₹10 se shuru karke "
                "one-time purchase ya daily/weekly/monthly SIP bana sakte hain (3% GST included). "
                "Batayein kitne ka quote dekhna hai?"
            )
            chips = ["₹500 ka quote dekhein", "₹10 se shuru karein"]
            label = "Buy ₹100.00 gold"
        else:
            reply = (
                f"Today's 24K digital gold rate is ₹{rate_str}/g (3% GST applies on purchase). "
                "You can start with as little as ₹10 as a one-time buy, or build a habit with a "
                "daily, weekly, or monthly SIP. Tell me an amount if you would like an exact quote."
            )
            chips = ["Quote for ₹500", "Gold vs FD"]
            label = "Check live gold rate"
        return DraftReply(
            intent="gold_overview",
            language=lang,
            reply=reply,
            guardrail_triggered=False,
            quote=None,
            suggested_action=SuggestedAction(
                type="check_price",
                label=label,
                endpoint="/price",
                method="GET",
            ) if lang == "en" else _build_purchase_action(user_id, Decimal("100.00"), label),
            quick_replies=chips,
            allow_llm_polish=True,
        )

    # 9. Polite general fallback
    if lang == "hinglish":
        reply = (
            f"Main aapki 24K digital gold (aaj ka rate ₹{rate_str}/g), purchase quotes, aur "
            "SIP planning mein madad kar sakta hoon. Aap koi amount batayein ya gold vs FD jaisa "
            "sawal pooch sakte hain."
        )
        chips = ["Aaj ka gold rate", "₹500 ka quote dekhein"]
    else:
        reply = (
            f"I can help you check today's 24K digital gold rate (₹{rate_str}/g), calculate "
            "exact GST-inclusive quotes, prepare one-time purchases (₹10–₹200,000), or set up "
            "a recurring SIP. How would you like to get started?"
        )
        chips = ["Check gold rate", "Quote for ₹500"]

    return DraftReply(
        intent="general_help",
        language=lang,
        reply=reply,
        guardrail_triggered=False,
        quote=None,
        suggested_action=SuggestedAction(
            type="check_price",
            label="Check live gold rate",
            endpoint="/price",
            method="GET",
        ),
        quick_replies=chips,
        allow_llm_polish=True,
    )


def generate_chat_response(
    user_id: str,
    message: str,
    price_quote: GoldPriceQuote,
) -> ChatResponse:
    """Run deterministic guardrails, optionally polish via Gemini/Groq, and return response."""
    settings = get_settings()
    draft = _build_draft_reply(user_id, message, price_quote, settings)
    final_reply, provider = _maybe_polish_with_llm(settings, message, draft, price_quote)

    return ChatResponse(
        user_id=user_id,
        intent=draft.intent,
        language=draft.language,
        reply=final_reply,
        llm_provider=provider,
        guardrail_triggered=draft.guardrail_triggered,
        quote=draft.quote,
        suggested_action=draft.suggested_action,
        quick_replies=draft.quick_replies,
    )

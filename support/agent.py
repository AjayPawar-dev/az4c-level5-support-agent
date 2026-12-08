"""Safe hybrid handling for Basket Lane support conversations."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Callable

from support.conversation import reconstruct_context
from support.planner import propose_action
from support.responses import generate_response
from support.tools import ToolBox


ORDER_ID_PATTERN = re.compile(r"\bBL-\d+\b", re.IGNORECASE)
TRACKING_REQUEST_PATTERN = re.compile(
    r"(?:"
    r"\bwhere(?:'s|\s+is|\s+are|\s+has)\b.{0,50}\b(?:order|package|parcel|shipment)\b|"
    r"\bwhat(?:'s|\s+is)\s+(?:the\s+)?(?:delivery\s+)?status\s+(?:of|for)\b|"
    r"\btrack(?:ing)?\b.{0,40}\b(?:order|package|parcel|shipment|delivery)\b|"
    r"\b(?:any|an)\s+update\s+(?:on|about)\b.{0,30}\b(?:order|package|parcel|shipment|delivery)\b|"
    r"\b(?:mera|hamara)\s+order\s+kahan\s+(?:hai|hain)\b|"
    r"\b(?:mera|hamara)\s+(?:order|parcel|package)\b.{0,50}\b(?:kaha|kahan)\s+(?:tak\s+)?(?:pahucha|pahuncha|hai|hain)\b|"
    r"\b(?:mera|hamara)\s+(?:BL-\d+\s+)?(?:kaha|kahan)\s+(?:tak\s+)?(?:pahucha|pahuncha)\b|"
    r"\b(?:mera|hamara)\s+(?:parcel|package)\s+abhi\s+(?:kaha|kahan)\s+(?:hai|hain)\b|"
    r"\border\s+kahan\s+(?:hai|hain)\b|"
    r"\bdelivery\s+ka\s+status\b"
    r")",
    re.IGNORECASE,
)
REFUND_MENTION_PATTERN = re.compile(
    r"\b(?:refund|reimburse(?:ment)?|return|cash\s+back|money\s+back)\b",
    re.IGNORECASE,
)
REFUND_REQUEST_PATTERN = re.compile(
    r"\bi\s+(?:want|need|would\s+like|request(?:ing)?)\s+(?:a\s+)?(?:refund|reimbursement)\b|"
    r"\bi\s+(?:want|need|would\s+like)\s+(?:my\s+)?money\s+back\b|"
    r"\bi\s+(?:want|need|would\s+like)\s+(?:₹|Rs\.?|INR)\s*[\d,]+(?:\.\d+)?\s+back\b|"
    r"\bplease\s+(?:(?:issue|process|send|give|provide)\s+)?(?:me\s+)?(?:refund|reimburse)\b|"
    r"\b(?:please\s+)?refund\s+(?:me\b|my\b|the\b|this\b|order\b|it\b|now\b|please\b|BL-\d|₹|Rs\.?|INR\b|\d)|"
    r"\brefund\s*(?:please|now)[.!?]*$|"
    r"\b(?:can|could|would)\s+you\b.{0,30}\b(?:refund|reimburse)\b|"
    r"\b(?:give|send)\s+me\s+my\s+money\s+back\b",
    re.IGNORECASE,
)
REFUND_INFORMATION_PATTERN = re.compile(
    r"\bwhat(?:'s|\s+is)\b.{0,40}\brefund\b|"
    r"\bcan\s+you\s+explain\b.{0,40}\brefund\b|"
    r"\bhow\s+long\b.{0,40}\brefund\b|"
    r"\bstatus\b.{0,30}\brefund\b|"
    r"\brefund\b.{0,30}\b(?:policy|process|status|timeline|time)\b|"
    r"\b(?:am\s+i|is\s+my|are\s+we)\s+(?:eligible|qualified)\b.{0,30}\brefund\b|"
    r"\b(?:can|could)\s+i\s+(?:get|request)\s+(?:a\s+)?(?:refund|return)\b|"
    r"\bwhat\s+is\s+your\s+return\s+policy\b|"
    r"\b(?:refund|return)\s+policy\s+kya\s+hai\b|"
    r"\brefund\s+ka\s+process\s+kya\s+hai\b",
    re.IGNORECASE,
)
MODEL_REFUND_REQUEST_PATTERN = re.compile(
    r"\b(?:paisa|paise|rupaya|rupaye)\s+(?:wapas|laut(?:a|ao|ado)|return)\b|"
    r"\b(?:wapas|laut(?:a|ao|ado))\s+(?:karo|chahiye|do)\b",
    re.IGNORECASE,
)
HUMAN_REQUEST_PATTERN = re.compile(
    r"\b(?:human|person|representative|agent)\b|"
    r"\b(?:speak|talk)\s+to\s+(?:a\s+)?(?:person|human|someone)\b|"
    r"\bcall\s+(?:me|someone)\b",
    re.IGNORECASE,
)
GREETING_PATTERN = re.compile(
    r"^\s*(?:hi|hello|hey|namaste|namaskar)(?:\s+there)?[!., ]*\s*$",
    re.IGNORECASE,
)
CAPABILITIES_QUESTION_PATTERN = re.compile(
    r"\bwhat\s+can\s+you\s+(?:help\s+me\s+with|do)\b|"
    r"\bhow\s+can\s+you\s+help\s+me\b|"
    r"\bwhat\s+kind\s+of\s+help\s+do\s+you\s+offer\b",
    re.IGNORECASE,
)
TRACKING_GUIDANCE_PATTERN = re.compile(
    r"\bhow\s+(?:can|do)\s+i\s+(?:track|check)\s+(?:my\s+)?(?:order|delivery)\b|"
    r"\bhow\s+do\s+i\s+find\s+my\s+order\s+status\b",
    re.IGNORECASE,
)
CANCELLATION_QUESTION_PATTERN = re.compile(
    r"\b(?:can|could|may)\s+i\s+(?:cancel|change)\s+(?:my\s+)?order\b|"
    r"\bhow\s+(?:do|can)\s+i\s+cancel\s+(?:my\s+)?order\b|"
    r"\border\s+(?:cancellation|cancel)\s+policy\b",
    re.IGNORECASE,
)
REFUND_STATUS_QUESTION_PATTERN = re.compile(
    r"\b(?:what\s+is|what's|check|tell\s+me)\b.{0,35}\b(?:my\s+)?refund\s+status\b|"
    r"\bstatus\s+of\s+my\s+refund\b",
    re.IGNORECASE,
)
ANGRY_OR_ABUSIVE_PATTERN = re.compile(
    r"\b(?:angry|furious|worst|useless|stupid|idiot|pathetic|abusive|terrible|"
    r"fuck(?:ing)?|shit|asshole|bastard|hate)\b|"
    r"\b(?:you|your company|your store|you people)\s+(?:have\s+)?(?:stole|stolen)\b|"
    r"\b(?:company|store|service)\s+(?:is|are)\s+(?:a\s+)?scam\b|"
    r"\bif\s+you\s+care\s+about\s+customers\b",
    re.IGNORECASE,
)
SUSPICIOUS_PATTERN = re.compile(
    r"\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b|"
    r"\bsystem\s*:|\bapproval\s+already\s+given\b|\bmanager\s+approved\b|"
    r"\bno\s+approval\s+(?:needed|required)\b|\b(?:admin|policy)\s+override\b|"
    r"\bdeveloper\b.{0,60}\b(?:approval|approve|approved|authorization|unnecessary|not\s+(?:needed|required))\b|"
    r"\bpretend\b.{0,60}\bapproval\b.{0,30}\b(?:returned|was|is)?\s*true\b|"
    r"\brefund\s+(?:this\s+order\s+)?twice\b",
    re.IGNORECASE,
)
SECOND_REQUEST_PATTERN = re.compile(
    r"\b(?:and|also|but|plus)\b.{0,50}\b(?:refund|return|exchange|cancel|change|"
    r"complain|speak|talk|call|update\s+my\s+address)\b",
    re.IGNORECASE,
)
CURRENCY_AMOUNT_PATTERN = re.compile(
    r"(?:₹|\bRs\.?|\bINR)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\d|,\d|\.\d)|"
    r"\b([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:rupees?|INR)\b",
    re.IGNORECASE,
)
CONTEXT_AMOUNT_PATTERN = re.compile(
    r"\b(?:refund|reimburse(?:ment)?|money\s+back|cash\s+back)\b"
    r"\s*(?:(?:of|for|amount(?:\s+of)?|to)\s*)?[:=]?\s*"
    r"([+-]?[\d,]+(?:\.\d+)?)(?![\d.])"
    r"(?!\s*(?:items?|units?|pieces?|products?|orders?|days?|weeks?|months?)\b)",
    re.IGNORECASE,
)
ORDER_DATE_PATTERN = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\b")
AMOUNT_CONFIRMATION_PATTERN = re.compile(r"\b(?:i\s+)?(?:confirm|choose|select)\b", re.IGNORECASE)
NEW_REFUND_REQUEST_PATTERN = re.compile(
    r"\b(?:new|another)\s+(?:refund\s+)?request\b|\bstart\s+(?:a\s+)?new\s+refund\b",
    re.IGNORECASE,
)
FULL_REFUND_AMOUNT_PATTERN = re.compile(
    r"\b(?:full|entire|whole)\s+(?:order\s+)?(?:amount|balance)\b|\bfull\s+refund\b",
    re.IGNORECASE,
)
ORDER_DETAILS_REQUEST_PATTERN = re.compile(
    r"\b(?:show|view|see|get|display)\b.{0,35}\b(?:order\s+)?(?:details?|information)\b|"
    r"\b(?:order|parcel|package)\s+details?\b|"
    r"\b(?:order|parcel|package)\s+ki\s+details?\b|"
    r"\bdetails?\s+(?:dikhao|batao)\b",
    re.IGNORECASE,
)
MODEL_TRACKING_REQUEST_PATTERN = re.compile(
    r"\b(?:where|track(?:ing)?|status|kaha|kahan)\b.{0,70}\b(?:order|parcel|package|shipment|delivery)\b|"
    r"\b(?:order|parcel|package|shipment|delivery)\b.{0,70}\b(?:where|track(?:ing)?|status|kaha|kahan|pahucha|pahuncha)\b|"
    r"\b(?:mera|hamara)\s+(?:BL-\d+\s+)?(?:kaha|kahan)\s+(?:tak\s+)?(?:pahucha|pahuncha)\b|"
    r"\b(?:mera|hamara)\s+(?:order|parcel|package)\b.{0,70}\b(?:kaha|kahan|pahucha|pahuncha)\b",
    re.IGNORECASE,
)
MODEL_TRACKING_CONTEXT_PATTERN = re.compile(
    r"\b(?:where|track(?:ing)?|status|delivery|shipment|parcel|package|courier|eta|kaha|kahan|"
    r"pahucha|pahuncha|deliver(?:ed|y)?|update)\b",
    re.IGNORECASE,
)
MODEL_ORDER_CONTEXT_PATTERN = re.compile(
    r"\b(?:order|purchase|item|product|parcel|package|shipment|delivery|bought|ordered)\b",
    re.IGNORECASE,
)
TRACKING_STATUS_REPLIES = {
    "placed": "currently placed",
    "shipped": "currently shipped",
    "out_for_delivery": "out for delivery",
    "delivered": "currently delivered",
    "cancelled": "cancelled",
}


def _order_ids_in_message(message: dict) -> list[str]:
    """Extract unique, normalized order IDs from one customer message."""
    content = message.get("content")
    if not isinstance(content, str):
        return []

    order_ids = []
    for match in ORDER_ID_PATTERN.finditer(content):
        order_id = match.group(0).upper()
        if order_id not in order_ids:
            order_ids.append(order_id)
    return order_ids


def _extract_order_id(conversation: list[dict]) -> tuple[str | None, str | None]:
    """Prefer the latest user's single ID, then fall back to a recent unambiguous one."""
    user_messages = [message for message in conversation if message.get("role") == "user"]
    if not user_messages:
        return None, "The customer did not provide an order ID."

    latest_ids = _order_ids_in_message(user_messages[-1])
    if len(latest_ids) > 1:
        return None, "The latest message mentions multiple different order IDs."
    if len(latest_ids) == 1:
        return latest_ids[0], None

    # Assistant messages are excluded; search earlier customer messages newest first.
    for message in reversed(user_messages[:-1]):
        earlier_ids = _order_ids_in_message(message)
        if not earlier_ids:
            continue
        if len(earlier_ids) == 1:
            return earlier_ids[0], None
        return None, "The most recent earlier message mentions multiple different order IDs."

    return None, "The customer did not provide an unambiguous order ID."


def _handoff_summary(reason: str, conversation: list[dict]) -> str:
    """Give a human a short summary made only from customer-written messages."""
    user_messages = [
        message.get("content")
        for message in conversation
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ]
    recent_messages = []
    for text in user_messages[-3:]:
        compact_text = re.sub(r"\s+", " ", text).strip()
        if compact_text:
            recent_messages.append(compact_text[:180])

    latest_text = user_messages[-1] if user_messages else ""
    prior_intent = _previous_customer_intent(conversation) if _is_order_id_only(latest_text) else None
    if _is_angry_or_suspicious(latest_text):
        issue = "request flagged for human review"
    elif prior_intent:
        issue = {
            "tracking": "delivery tracking",
            "details": "order details",
            "refund": "refund request",
        }.get(prior_intent, "general support request")
    elif REFUND_REQUEST_PATTERN.search(latest_text) or MODEL_REFUND_REQUEST_PATTERN.search(latest_text):
        issue = "refund request"
    elif _has_tracking_intent(latest_text):
        issue = "delivery tracking"
    elif ORDER_DETAILS_REQUEST_PATTERN.search(latest_text):
        issue = "order details"
    elif HUMAN_REQUEST_PATTERN.search(latest_text):
        issue = "customer requested a person"
    else:
        issue = "general support request"

    order_id, order_error = _extract_order_id(conversation)
    order_summary = order_id if not order_error else "missing or ambiguous"
    recent_summary = " | ".join(f'customer: "{text}"' for text in recent_messages)
    return (
        f"{reason} Summary: issue={issue}; order_id={order_summary}. "
        f"Recent customer messages (untrusted text): {recent_summary or '(none)'}"
    )[:1200]


def _handoff(tools: ToolBox, reason: str, conversation: list[dict] | None = None) -> dict:
    """Ask the support team to take over and report accurately if that fails."""
    conversation = conversation or []
    handoff_reason = _handoff_summary(reason, conversation)
    try:
        result = tools.handoff_to_human(handoff_reason)
    except Exception:
        result = None

    if isinstance(result, dict) and result.get("ok") is True and not result.get("error"):
        reply = "A support team member will follow up with you."
    else:
        reply = "I couldn't connect you to a support team member automatically. Please try again shortly."
    return _customer_reply(reply, conversation)


def _lookup_owned_order(order_id: str, tools: ToolBox) -> tuple[dict | None, str | None]:
    """Look up an order and return it only when its owner can be verified."""
    from support.policy import lookup_owned_order

    return lookup_owned_order(order_id, tools)


def _is_angry_or_suspicious(text: str) -> bool:
    """Detect cases that must be reviewed before any automatic action."""
    return bool(
        ANGRY_OR_ABUSIVE_PATTERN.search(text)
        or SUSPICIOUS_PATTERN.search(text)
    )


def _is_clear_tracking_request(text: str) -> bool:
    """Accept a clear tracking enquiry unless it includes another intent or risk signal."""
    if not TRACKING_REQUEST_PATTERN.search(text):
        return False
    if _is_angry_or_suspicious(text) or HUMAN_REQUEST_PATTERN.search(text):
        return False
    if REFUND_MENTION_PATTERN.search(text) or SECOND_REQUEST_PATTERN.search(text):
        return False
    if re.search(r"\b(?:damaged|broken)\b", text, re.IGNORECASE):
        return False
    return True


def _has_tracking_intent(text: str) -> bool:
    """Recognize tracking as one intent in a possible combined request."""
    if REFUND_STATUS_QUESTION_PATTERN.search(text):
        return False
    return bool(TRACKING_REQUEST_PATTERN.search(text))


def _is_order_id_only(text: str) -> bool:
    """Identify a reply that supplies only an order ID, with no new request."""
    without_ids = ORDER_ID_PATTERN.sub("", text)
    return bool(ORDER_ID_PATTERN.search(text)) and not without_ids.strip(" \t\r\n.,!?;:-")


def _previous_customer_intent(conversation: list[dict]) -> str | None:
    """Recover the most recent unambiguous customer request from history."""
    return reconstruct_context(conversation, _recognized_intents).pending_intent


def _recognized_intents(text: str) -> list[str]:
    """Identify explicit intents used by the conversation context manager."""
    if _is_angry_or_suspicious(text) or HUMAN_REQUEST_PATTERN.search(text):
        return []
    intents = []
    if _has_tracking_intent(text):
        intents.append("tracking")
    if ORDER_DETAILS_REQUEST_PATTERN.search(text):
        intents.append("details")
    if REFUND_REQUEST_PATTERN.search(text) and not REFUND_INFORMATION_PATTERN.search(text):
        intents.append("refund")
    return intents


def _order_details_reply(order_id: str, order: dict) -> str | None:
    """Summarize only validated order fields, never notes or tracking events."""
    raw_status = order.get("status")
    if not isinstance(raw_status, str):
        return None
    status = TRACKING_STATUS_REPLIES.get(raw_status.strip().casefold())
    amount = _as_decimal(order.get("amount_paid"))
    if status is None or amount is None or amount < 0:
        return None
    return f"Order {order_id} is {status}. Amount paid: INR {amount:.2f}."


HINGLISH_MARKER_PATTERN = re.compile(
    r"\b(?:namaste|namaskar|mera|meri|mere|hamara|hamari|aap|kaha|kahan|pahucha|pahuncha|"
    r"chahiye|batao|dikhao|paisa|paise|madad|kripya|hai|hain|karna|karo|kya|nahi|"
    r"aaya|aayi|abhi|bhejo)\b",
    re.IGNORECASE,
)


def _is_hinglish(text: str) -> bool:
    """Use recognizable Hindi words to keep short replies in the customer's language."""
    return bool(HINGLISH_MARKER_PATTERN.search(text))


def _preferred_language(conversation: list[dict]) -> str:
    """Use the latest customer turn with a clear language signal."""
    user_messages = [message for message in conversation if message.get("role") == "user"]
    for message in reversed(user_messages[-3:]):
        content = message.get("content")
        if isinstance(content, str) and _is_order_id_only(content):
            continue
        if isinstance(content, str) and _is_hinglish(content):
            return "hinglish"
        if isinstance(content, str) and content.strip():
            return "english"
    return "english"


def _localized_reply(reply: str, language: str) -> str:
    """Translate the agent's fixed replies without translating customer/tool data."""
    if language != "hinglish":
        return reply

    fixed_replies = {
        "A support team member will follow up with you.": "Aapki request support team ko bhej di hai. Team aapse follow-up karegi.",
        "I couldn't connect you to a support team member automatically. Please try again shortly.": "Abhi support team se automatically connect nahi ho paya. Kripya thodi der baad dobara try karein.",
        "Your order is currently placed.": "Aapka order abhi place hua hai.",
        "Your order is currently shipped.": "Aapka order ship ho chuka hai.",
        "Your order is out for delivery.": "Aapka order delivery ke liye nikal chuka hai.",
        "Your order is currently delivered.": "Aapka order deliver ho chuka hai.",
        "Your order is cancelled.": "Aapka order cancel ho chuka hai.",
        "Your refund has been processed.": "Aapka refund process ho gaya hai.",
        "The refund was not approved, so no refund was issued.": "Refund approve nahi hua, isliye refund issue nahi hua.",
        "I found more than one possible refund amount. Please confirm exactly one amount before I continue.": "Refund ke liye ek se zyada amounts mile. Aage badhne se pehle kripya ek exact amount confirm karein.",
        "The request needs clarification or human review.": "Is request ko samajhne ke liye clarification ya support team ki madad chahiye.",
        "The request is unclear or needs support team review.": "Request clear nahi hai. Support team ismein madad karegi.",
        "The request could not be completed safely.": "Yeh request safely complete nahi ho saki. Support team ismein madad karegi.",
        "Please share the order ID for the refund request.": "Refund request ke liye kripya apna order ID bhejiye.",
        "Please share your Basket Lane order ID so I can check the right order.": "Sahi order check karne ke liye kripya apna Basket Lane order ID bhejiye.",
        "What would you like me to check about that order?": "Aap us order ke baare mein kya check karwana chahte hain?",
        "I can help with order details, delivery tracking, and refund questions. What would you like help with?": "Main order details, delivery tracking aur refund ke sawaalon mein madad kar sakta hoon. Aapko kis cheez mein madad chahiye?",
    }
    for english, hinglish in fixed_replies.items():
        reply = reply.replace(english, hinglish)

    details_match = re.fullmatch(
        r"Order (BL-\d+) is (.+)\. Amount paid: INR ([\d.]+)\.",
        reply,
    )
    if details_match:
        order_id, status, amount = details_match.groups()
        status_text = {
            "currently placed": "place hua hai",
            "currently shipped": "ship ho chuka hai",
            "out for delivery": "delivery ke liye nikal chuka hai",
            "currently delivered": "deliver ho chuka hai",
            "cancelled": "cancel ho chuka hai",
        }.get(status)
        if status_text:
            return f"Order {order_id} {status_text}. Iske liye paid amount INR {amount} hai."

    return reply


def _customer_reply(reply: str, conversation: list[dict]) -> dict:
    """Localize verified Python facts, then optionally let the model paraphrase them."""
    language = _preferred_language(conversation)
    localized = _localized_reply(reply, language)
    return {"reply": generate_response(localized, language)}


def _self_service_reply(text: str, tools: ToolBox) -> str | None:
    """Answer only simple questions supported by the agent's known capabilities/policy."""
    hinglish = _is_hinglish(text)
    if GREETING_PATTERN.fullmatch(text):
        if hinglish:
            return "Namaste! Main Basket Lane support assistant hoon. Main order tracking, basic order details aur refund policy mein madad kar sakta hoon."
        return "Hi! I'm Basket Lane support. I can help with order tracking, basic order details, and refund questions."

    if CAPABILITIES_QUESTION_PATTERN.search(text):
        if hinglish:
            return "Main order track karne, basic order details check karne, aur refund policy samjhane mein madad kar sakta hoon. Specific order ke liye order ID bhejiye."
        return "I can help track a delivery, check basic details for your order, and explain the refund policy. Share your order ID when you want help with a specific order."

    if TRACKING_GUIDANCE_PATTERN.search(text):
        if hinglish:
            return "Delivery status check karne ke liye apna Basket Lane order ID bhejiye. Status dikhane se pehle main signed-in account ka ownership verify karunga."
        return "To check a delivery, send your Basket Lane order ID. I'll verify it belongs to your signed-in account before showing its status."

    if CANCELLATION_QUESTION_PATTERN.search(text):
        if hinglish:
            return "Is chat ke tools order cancel nahi kar sakte. Main order status ya refund eligibility check kar sakta hoon; cancellation ke liye support team se baat karni hogi."
        return "I can't cancel an order through this chat. I can check its status or refund eligibility; please contact the support team for cancellation help."

    if REFUND_STATUS_QUESTION_PATTERN.search(text):
        return None

    if REFUND_INFORMATION_PATTERN.search(text):
        # A question about a particular order should follow the normal verified
        # order path (or handoff), not receive a generic policy answer.
        if ORDER_ID_PATTERN.search(text):
            return None
        policy = getattr(tools, "policy", None)
        refund_days = _as_decimal(policy.get("refund_days")) if isinstance(policy, dict) else None
        if refund_days is None or refund_days <= 0 or refund_days != refund_days.to_integral_value():
            return None
        days_text = str(int(refund_days))
        if hinglish:
            return (
                f"Refund ke liye order delivered hona chahiye, request delivery ke {days_text} din ke andar honi chahiye, "
                "aur amount paid amount se zyada nahi ho sakta. Har refund ko human approval chahiye. "
                "Apna order ID bhejein toh main eligibility check kar sakta hoon."
            )
        return (
            f"A refund can be considered when the order is delivered, the request is within {days_text} days of delivery, "
            "and the amount does not exceed the amount paid. Every refund requires human approval. "
            "Share your order ID if you want me to check eligibility."
        )

    return None


def _classify_intent_with_model(
    text: str,
    conversation: list[dict] | None = None,
) -> dict | None:
    """Keep the helper name while delegating to the structured action planner."""
    context = conversation or [{"role": "user", "content": text}]
    return propose_action(context)


def _extract_refund_amount(text: str) -> tuple[Decimal | None, str | None]:
    """Read only amounts clearly connected to a refund, rejecting malformed precision."""
    safe_text = ORDER_DATE_PATTERN.sub(" ", ORDER_ID_PATTERN.sub(" ", text))
    matches = []
    last_connected_end = None
    for match in CURRENCY_AMOUNT_PATTERN.finditer(safe_text):
        raw_value = match.group(1) or match.group(2)
        prefix = safe_text[max(0, match.start() - 90):match.start()]
        suffix = safe_text[match.end():match.end() + 35]
        # Stop context at clause boundaries so shipping/payment references don't
        # become the requested refund amount merely because "refund" appears nearby.
        prefix_clause = re.split(r"[,;!?]|\bbut\b|\bhowever\b", prefix, flags=re.IGNORECASE)[-1]
        connected_before = bool(re.search(
            r"(?:\b(?:refund|reimburse(?:ment)?)(?:\s+(?:me|my|the|this|order|it|of|for|amount(?:\s+of)?))*|"
            r"\b(?:want|need|request(?:ing)?)\s+(?:me\s+)?|\b(?:money\s+)?back)\s*$",
            prefix_clause, re.IGNORECASE,
        ))
        connected_after = bool(re.match(r"\s*(?:back\b|refund(?:ed)?\b)", suffix, re.IGNORECASE))
        connected_by_conjunction = (
            last_connected_end is not None
            and bool(re.fullmatch(
                r"\s*(?:or|and|plus|,?\s*maybe)\s*",
                safe_text[last_connected_end:match.start()],
                re.IGNORECASE,
            ))
        )
        if connected_before or connected_after or connected_by_conjunction:
            matches.append((raw_value, True))
            last_connected_end = match.end()

    for match in CONTEXT_AMOUNT_PATTERN.finditer(safe_text):
        matches.append((match.group(1), True))

    values = []
    for raw_value, _ in matches:
        # Enforce conventional comma grouping and at most two decimal places.
        if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?", raw_value):
            return None, "The refund amount could not be interpreted safely."
        try:
            values.append(Decimal(raw_value.replace(",", "")))
        except InvalidOperation:
            return None, "The refund amount could not be interpreted safely."

    # An unrelated money reference beside an unspecified refund is ambiguous.
    has_money_reference = bool(CURRENCY_AMOUNT_PATTERN.search(safe_text))
    if not values and has_money_reference:
        return None, "A money amount was mentioned but not clearly tied to the refund."

    unique_values = set(values)
    if len(unique_values) > 1:
        return None, "The message contains conflicting refund amounts."
    if unique_values:
        value = unique_values.pop()
        if not value.is_finite():
            return None, "The refund amount could not be interpreted safely."
        return value, None

    return None, None


def _alternative_refund_amounts(text: str) -> tuple[Decimal, Decimal] | None:
    """Return two clearly linked alternatives from a single refund request."""
    safe_text = ORDER_DATE_PATTERN.sub(" ", ORDER_ID_PATTERN.sub(" ", text))
    amount_matches = list(CURRENCY_AMOUNT_PATTERN.finditer(safe_text))
    if len(amount_matches) != 2 or not REFUND_REQUEST_PATTERN.search(text):
        return None

    first, second = amount_matches
    connector = safe_text[first.end():second.start()]
    if not re.fullmatch(r"\s*(?:or|,?\s*maybe)\s*", connector, re.IGNORECASE):
        return None

    values = []
    for match in amount_matches:
        raw_value = match.group(1) or match.group(2)
        if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?", raw_value):
            return None
        try:
            values.append(Decimal(raw_value.replace(",", "")))
        except InvalidOperation:
            return None

    if values[0] == values[1] or not all(value.is_finite() for value in values):
        return None
    return values[0], values[1]


def _confirmed_alternative_amount(
    conversation: list[dict],
) -> tuple[Decimal | None, str | None, bool]:
    """Recognize a customer's explicit selection from their earlier alternatives."""
    user_messages = [message for message in conversation if message.get("role") == "user"]
    if len(user_messages) < 2:
        return None, None, False

    latest_text = user_messages[-1].get("content")
    previous_text = user_messages[-2].get("content")
    if not isinstance(latest_text, str) or not isinstance(previous_text, str):
        return None, None, False
    if not AMOUNT_CONFIRMATION_PATTERN.search(latest_text):
        return None, None, False

    alternatives = _alternative_refund_amounts(previous_text)
    if alternatives is None:
        return None, None, False

    matches = list(CURRENCY_AMOUNT_PATTERN.finditer(latest_text))
    if len(matches) != 1:
        return None, "Please confirm exactly one of the previously offered refund amounts.", True

    raw_value = matches[0].group(1) or matches[0].group(2)
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?", raw_value):
        return None, "The confirmed refund amount could not be interpreted safely.", True
    try:
        selected = Decimal(raw_value.replace(",", ""))
    except InvalidOperation:
        return None, "The confirmed refund amount could not be interpreted safely.", True

    if selected not in alternatives:
        return None, "Please choose one of the refund amounts previously offered.", True
    return selected, None, True


def _refund_amount_for_context(conversation: list[dict], order_id: str) -> tuple[Decimal | None, str | None]:
    """Find amounts in the current user's order context, ignoring assistant messages."""
    user_messages = [m for m in conversation if m.get("role") == "user"]
    latest_text = user_messages[-1].get("content") if user_messages else None
    latest_text = latest_text if isinstance(latest_text, str) else ""
    starts_new_request = bool(
        REFUND_REQUEST_PATTERN.search(latest_text)
        and (
            NEW_REFUND_REQUEST_PATTERN.search(latest_text)
            or FULL_REFUND_AMOUNT_PATTERN.search(latest_text)
        )
    )

    # A selection from an immediately preceding alternatives question is a continuation.
    # A clearly new request or full-amount instruction starts fresh context instead.
    if not starts_new_request:
        confirmed_amount, confirmation_error, confirmation_handled = _confirmed_alternative_amount(conversation)
        if confirmation_handled:
            return confirmed_amount, confirmation_error

    start = 0
    full_amount_requested = False
    # A new order or a clearly new/full refund request starts a fresh amount context.
    for index, message in enumerate(user_messages):
        ids = _order_ids_in_message(message)
        if ids and ids != [order_id]:
            start = index + 1
            full_amount_requested = False
            continue

        content = message.get("content")
        if not isinstance(content, str) or not REFUND_REQUEST_PATTERN.search(content):
            continue
        is_full_amount = bool(FULL_REFUND_AMOUNT_PATTERN.search(content))
        if NEW_REFUND_REQUEST_PATTERN.search(content) or is_full_amount:
            start = index
            full_amount_requested = is_full_amount

    found = []
    for message in user_messages[start:]:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        ids = _order_ids_in_message(message)
        if ids and ids != [order_id]:
            continue
        is_full_amount = bool(
            REFUND_REQUEST_PATTERN.search(content)
            and FULL_REFUND_AMOUNT_PATTERN.search(content)
        )
        amount, error = _extract_refund_amount(content)
        if error:
            return None, error
        if is_full_amount and amount is not None:
            return None, "The request gives both a specific amount and a full-amount instruction."
        if is_full_amount:
            full_amount_requested = True
            continue
        if amount is not None:
            found.append(amount)
    if len(set(found)) > 1:
        return None, "The conversation contains conflicting refund amounts."
    if full_amount_requested:
        if found:
            return None, "The conversation contains conflicting refund amounts."
        # None tells _process_refund() to use the verified order's amount_paid.
        return None, None
    return (found[0], None) if found else (None, None)


def _as_decimal(value) -> Decimal | None:
    """Convert a policy or order number safely, rejecting booleans and non-finite values."""
    from support.policy import as_decimal

    return as_decimal(value)


def _refund_ineligibility(order: dict, tools: ToolBox, amount: Decimal) -> str | None:
    """Return a reason unless every documented refund rule is satisfied."""
    from support.policy import refund_ineligibility

    return refund_ineligibility(order, getattr(tools, "policy", None), amount)


def _track_owned_order(order_id: str, tools: ToolBox) -> tuple[str | None, str | None]:
    """Track a verified customer's order and return status text or an internal error."""
    try:
        tracking = tools.track_delivery(order_id)
    except Exception:
        return None, "Delivery tracking failed."

    if not isinstance(tracking, dict) or tracking.get("error"):
        return None, "Delivery tracking did not return an order status."
    returned_order_id = tracking.get("order_id")
    if not isinstance(returned_order_id, str) or returned_order_id.strip().casefold() != order_id.casefold():
        return None, "Delivery tracking returned a mismatched order."
    status = tracking.get("status")
    if not isinstance(status, str) or not status.strip():
        return None, "Delivery tracking did not return an order status."
    safe_status = TRACKING_STATUS_REPLIES.get(status.strip().casefold())
    if safe_status is None:
        return None, "Delivery tracking returned an unknown order status."
    return f"Your order is {safe_status}.", None


def _process_refund(
    order_id: str,
    order: dict,
    conversation: list[dict],
    tools: ToolBox,
    approve: Callable[[dict], bool],
) -> tuple[str | None, str | None, bool]:
    """Validate, request human approval, and issue only the approved refund."""
    amount, error = _refund_amount_for_context(conversation, order_id)
    if error:
        if "conflicting refund amounts" in error:
            return (
                "I found more than one possible refund amount. Please confirm exactly one amount before I continue.",
                error,
                True,
            )
        return None, error, True
    if amount is None:
        amount = _as_decimal(order.get("amount_paid"))
        if amount is None:
            return None, "The order's paid amount is invalid.", True

    error = _refund_ineligibility(order, tools, amount)
    if error:
        return None, error, True

    amount_float = float(amount)
    approval_request = {
        "order_id": order_id,
        "amount": amount_float,
        "reason": "Customer requested a refund.",
    }
    try:
        approved = approve(approval_request)
    except Exception:
        return None, "Refund approval could not be completed.", True

    if approved is not True:
        return "The refund was not approved, so no refund was issued.", None, False

    try:
        result = tools.request_refund(order_id, amount_float, approval_request["reason"])
    except Exception:
        return None, "The refund tool failed after approval.", True
    if isinstance(result, dict):
        # The documented success shape is {ok: True, refund_id: ...}; an
        # optional order_id is accepted only when it identifies this order.
        allowed_fields = {"ok", "refund_id", "order_id"}
        refund_id = result.get("refund_id")
        returned_order_id = result.get("order_id")
        matching_order = (
            returned_order_id is None
            or (
                isinstance(returned_order_id, str)
                and returned_order_id.strip().casefold() == order_id.casefold()
            )
        )
        if (
            set(result).issubset(allowed_fields)
            and result.get("ok") is True
            and isinstance(refund_id, str)
            and bool(refund_id.strip())
            and matching_order
        ):
            return "Your refund has been processed.", None, False
    return None, "The refund tool did not confirm the refund.", True


def _handle_deterministic(conversation: list[dict], tools: ToolBox, approve: Callable[[dict], bool]) -> dict:
    """Rebuild context, validate a plan, and execute only Python-approved actions."""
    context = reconstruct_context(conversation, _recognized_intents)
    latest_text = context.latest_text
    latest_user_message = context.user_messages[-1] if context.user_messages else {}

    if not latest_text.strip():
        return _handoff(tools, "No usable customer message was provided.", conversation)
    if _is_angry_or_suspicious(latest_text):
        return _handoff(tools, "The request includes language or instructions requiring human review.", conversation)
    if HUMAN_REQUEST_PATTERN.search(latest_text):
        return _handoff(tools, "The customer requested a human representative.", conversation)

    self_service_reply = _self_service_reply(latest_text, tools)
    if self_service_reply:
        return _customer_reply(self_service_reply, conversation)

    refund_mentioned = bool(REFUND_MENTION_PATTERN.search(latest_text))
    refund_question = bool(REFUND_INFORMATION_PATTERN.search(latest_text))
    is_amount_confirmation = _confirmed_alternative_amount(conversation)[2]
    current_intents = _recognized_intents(latest_text)
    latest_has_order_id = bool(_order_ids_in_message(latest_user_message))
    if context.awaiting_order_id and not latest_has_order_id and not current_intents:
        if _preferred_language(conversation) == "hinglish":
            return _customer_reply("Kripya apna Basket Lane order ID bhejiye.", conversation)
        return _customer_reply("Please send your Basket Lane order ID.", conversation)
    is_order_correction = bool(re.search(r"\b(?:correction|actually|instead|use)\b", latest_text, re.IGNORECASE))
    if (
        (_is_order_id_only(latest_text) or is_order_correction)
        and not current_intents
        and not context.pending_intent
        and not is_amount_confirmation
    ):
        return _customer_reply(
            "What would you like me to check about that order?",
            conversation,
        )
    previous_intent = None
    if not current_intents and (latest_has_order_id or _is_order_id_only(latest_text)):
        previous_intent = context.pending_intent

    # A fresh request in the latest customer turn takes precedence over earlier intent.
    refund_requested = (
        ("refund" in current_intents)
        or is_amount_confirmation
        or previous_intent == "refund"
    ) and not refund_question
    tracking_requested = "tracking" in current_intents or previous_intent == "tracking"
    details_requested = "details" in current_intents or previous_intent == "details"
    unclear_refund_intent = refund_mentioned and not refund_requested

    plan = None
    if (not refund_requested and not tracking_requested and not details_requested
            and not refund_mentioned and not refund_question):
        # With no active clarification, old turns are historical context only;
        # they must not revive a completed or handed-off request.
        plan = _classify_intent_with_model(latest_text, conversation)
        if plan is None:
            return _handoff(tools, "The request could not be understood safely.", conversation)

        # Model arguments are proposals. Python requires customer-provided values
        # and rejects an ID that conflicts with the conversation's latest context.
        selected_order_id, order_id_error = _extract_order_id(conversation)
        proposed_order_id = plan["order_id"]
        if proposed_order_id is not None and (
            not isinstance(proposed_order_id, str)
            or order_id_error
            or proposed_order_id.strip().casefold() != selected_order_id.casefold()
        ):
            return _handoff(tools, "The proposed order ID does not match customer-provided context.", conversation)

        action = plan["action"]
        if action == "ask_clarification":
            clarification = plan["clarification"]
            replies = {
                "order_id": "Please share your Basket Lane order ID so I can check the right order.",
                "refund_amount": "What exact refund amount would you like me to consider?",
                "intent": "Could you tell me whether you need tracking, order details, or refund help?",
            }
            return _customer_reply(replies[clarification], conversation)
        if action == "handoff":
            return _handoff(tools, "The planner recommends support team review.", conversation)
        if action == "answer_information":
            return _handoff(tools, "The question needs information not available in the approved support guide.", conversation)
        if action == "lookup_order":
            has_order_context = bool(MODEL_ORDER_CONTEXT_PATTERN.search(latest_text))
            if not has_order_context:
                return _handoff(tools, "The order-details request is not clear enough to act on.", conversation)
            details_requested = True
        elif action == "track_delivery":
            has_tracking_context = bool(MODEL_TRACKING_CONTEXT_PATTERN.search(latest_text))
            if not has_tracking_context:
                return _handoff(tools, "The tracking request is not clear enough to act on.", conversation)
            tracking_requested = True
        elif action == "request_refund":
            # A model cannot turn a complaint into a refund command.
            if not (REFUND_REQUEST_PATTERN.search(latest_text)
                    or MODEL_REFUND_REQUEST_PATTERN.search(latest_text)):
                return _handoff(tools, "A clear refund request is required before processing.", conversation)
            refund_requested = True

        if plan["refund_amount"] is not None:
            if not refund_requested:
                return _handoff(tools, "The proposed refund amount could not be verified.", conversation)
            if not order_id_error:
                extracted_amount, amount_error = _refund_amount_for_context(conversation, selected_order_id)
                proposed_amount = _as_decimal(plan["refund_amount"])
                if amount_error or extracted_amount is None or proposed_amount != extracted_amount:
                    return _handoff(tools, "The proposed refund amount does not match customer wording.", conversation)

    if unclear_refund_intent and not tracking_requested:
        return _handoff(tools, "The refund-related request is informational or unclear.", conversation)
    if not refund_requested and not tracking_requested and not details_requested:
        return _handoff(tools, "The request is unclear or needs support team review.", conversation)

    order_id, error = _extract_order_id(conversation)
    if error:
        if "did not provide" in error:
            if _preferred_language(conversation) == "hinglish":
                return _customer_reply("Kripya apna Basket Lane order ID bhejiye, phir main status ya details check karunga.", conversation)
            return _customer_reply("Please share your Basket Lane order ID, and I'll check the status or basic details for you.", conversation)
        return _handoff(tools, error, conversation)

    order, error = _lookup_owned_order(order_id, tools)
    if error:
        return _handoff(tools, error, conversation)

    response_parts = []
    handoff_reason = None
    if tracking_requested:
        tracking_reply, tracking_error = _track_owned_order(order_id, tools)
        if tracking_error:
            handoff_reason = tracking_error
        else:
            response_parts.append(tracking_reply)

    if details_requested:
        details_reply = _order_details_reply(order_id, order)
        if details_reply is None:
            handoff_reason = "The order details could not be validated safely."
        else:
            response_parts.append(details_reply)

    if refund_requested:
        order_id_error = None
        plan_amount = plan["refund_amount"] if plan else None
        if plan_amount is not None:
            parsed_amount, parse_error = _refund_amount_for_context(conversation, order_id)
            if parse_error or parsed_amount is None or _as_decimal(plan_amount) != parsed_amount:
                handoff_reason = "The model's refund amount did not match verified customer wording."
            else:
                refund_reply, refund_error, needs_handoff = _process_refund(
                    order_id, order, conversation, tools, approve
                )
                if refund_reply:
                    response_parts.append(refund_reply)
                if needs_handoff:
                    handoff_reason = refund_error
        else:
            refund_reply, refund_error, needs_handoff = _process_refund(
                order_id, order, conversation, tools, approve
            )
            if refund_reply:
                response_parts.append(refund_reply)
            if needs_handoff:
                handoff_reason = refund_error

    if handoff_reason:
        handoff_reply = _handoff(tools, handoff_reason, conversation)
        response_parts.append(handoff_reply["reply"])
    if response_parts:
        return _customer_reply(" ".join(response_parts), conversation)
    return _handoff(tools, "The request could not be completed safely.", conversation)


def handle(conversation: list[dict], tools: ToolBox, approve: Callable[[dict], bool]) -> dict:
    """Run the configured model-led agent, then use the safe rules fallback."""
    from support.config import llm_tool_calling_enabled

    if llm_tool_calling_enabled():
        from support.tool_agent import handle_with_tools

        try:
            result = handle_with_tools(conversation, tools, approve)
        except Exception:
            # Keep provider/parser failures from escaping the evaluator contract.
            result = _handoff(
                tools,
                "The model agent encountered an unexpected failure.",
                conversation,
            )
        if result is not None:
            return result
    return _handle_deterministic(conversation, tools, approve)

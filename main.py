import os
import re
from typing import TypedDict, Literal, Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
import uvicorn
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AuraEngine")

# ─── Response Models ───────────────────────────────────────────────
CATEGORY_COLORS = {
    "food": "#FF6584",
    "tech": "#6C63FF",
    "travel": "#118AB2",
    "shopping": "#FFD166",
    "entertainment": "#E056A0",
    "health": "#06D6A0",
    "education": "#7B68EE",
    "bills": "#FF8C42",
    "transport": "#00CEC9",
    "subscriptions": "#A29BFE",
    "groceries": "#FDCB6E",
    "fitness": "#55E6C1",
    "default": "#6C63FF",
}

class GenerativeUIResponse(BaseModel):
    ui_type: Literal["expense_orb", "financial_alert", "smart_summary", "budget_warning"] = Field(...)
    amount: float | None = Field(None, description="Monetary amount in Indian Rupees. Parse 'rs', 'rupees', '₹', 'k' (=1000), raw numbers.")
    merchant: str | None = Field(None, description="The shop, brand, person, app, or service paid. Never return null if any name/place is mentioned.")
    category: str | None = Field(None, description="One of: Food, Tech, Travel, Shopping, Entertainment, Health, Education, Bills, Transport, Subscriptions, Groceries, Fitness, or Other.")
    message: str | None = Field(None, description="A short, witty, Gen-Z-style financial insight mixing Hinglish and English. Max 2 sentences.")
    color_hex: str = Field(default="#6C63FF", description="Neon hex color matching the category.")
    emoji: str | None = Field(None, description="A single emoji that best represents this expense or advice. E.g. 🍕, 💻, ✈️, 💡")
    confidence: float = Field(default=1.0, description="Confidence score 0-1 for the extraction accuracy.")
    tags: list[str] = Field(default_factory=list, description="2-3 short tag words for this expense like ['online', 'delivery', 'late-night']")

class SummaryRequest(BaseModel):
    expenses: list[dict]

class SummaryResponse(BaseModel):
    total_spent: float
    top_category: str
    top_merchant: str
    insight: str
    saving_tip: str
    mood: str  # e.g. "🔥 Splurging", "💚 Balanced", "⚠️ Overspending"
    daily_average: float
    biggest_expense: float

# ─── State & LLM Setup ────────────────────────────────────────────
class GraphState(TypedDict):
    user_input: str
    route: str | None
    final_payload: GenerativeUIResponse | None

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, api_key=GROQ_API_KEY)

# ─── Pre-processor: deterministic regex extraction ─────────────────
def extract_amount_regex(text: str) -> float | None:
    """Robustly extract a monetary amount from natural language."""
    text = text.strip()

    # ₹1,500 / Rs. 1,500 / INR 1500
    m = re.search(r'(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*k?', text, re.IGNORECASE)
    if m:
        raw = m.group(1).replace(",", "")
        val = float(raw)
        if text[m.end()-1:m.end()].lower() == 'k':
            val *= 1000
        return val

    # 1.5k / 2k / 500k patterns (standalone)
    m = re.search(r'\b(\d+(?:\.\d+)?)\s*k\b', text, re.IGNORECASE)
    if m:
        return float(m.group(1)) * 1000

    # X lakh
    m = re.search(r'\b(\d+(?:\.\d+)?)\s*lakh\b', text, re.IGNORECASE)
    if m:
        return float(m.group(1)) * 100000

    # Plain number at end: "spent on gas, 40" / "coffee 60"
    m = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:rupees?|bucks?|/-|$)', text, re.IGNORECASE)
    if m:
        return float(m.group(1))

    # Trailing / leading number
    m = re.search(r'\b(\d{2,6}(?:\.\d{1,2})?)\b', text)
    if m:
        return float(m.group(1))

    return None


def extract_merchant_hint(text: str) -> str | None:
    """Pull out the most likely merchant/subject noun from the input."""
    # Patterns: "on X", "at X", "from X", "for X", "to X"
    m = re.search(
        r'\b(?:on|at|from|for|to|in)\s+([A-Za-z][A-Za-z0-9\s]{1,25}?)(?:\s*,|\s+\d|\s*$)',
        text, re.IGNORECASE
    )
    if m:
        candidate = m.group(1).strip()
        # Don't return stop-words
        if candidate.lower() not in {"the", "a", "an", "my", "some", "it", "this", "that"}:
            return candidate.title()
    return None


def infer_category_from_text(text: str) -> str | None:
    """Keyword-based category fallback."""
    text_l = text.lower()
    mapping = {
        "Food": ["food", "eat", "lunch", "dinner", "breakfast", "snack", "chai", "tea", "coffee",
                 "zomato", "swiggy", "restaurant", "hotel", "cafe", "pizza", "burger", "biryani",
                 "samosa", "dhaba", "canteen", "khana", "khaana"],
        "Transport": ["gas", "petrol", "diesel", "fuel", "cab", "auto", "uber", "ola", "metro",
                      "bus", "train", "rapido", "parking", "toll", "gadi", "travel"],
        "Groceries": ["grocery", "groceries", "vegetables", "fruits", "milk", "dmart", "bigbasket",
                      "blinkit", "zepto", "instamart", "market", "sabzi"],
        "Shopping": ["amazon", "flipkart", "myntra", "ajio", "meesho", "clothes", "shirt",
                     "shoes", "bag", "watch", "shopping", "buy", "bought", "purchase"],
        "Tech": ["phone", "laptop", "headphone", "charger", "gadget", "device", "electronics",
                 "croma", "vijay sales", "reliance digital", "software", "app"],
        "Health": ["medicine", "doctor", "hospital", "clinic", "pharmacy", "chemist", "health",
                   "gym", "medical", "pills", "tablet", "injection"],
        "Entertainment": ["netflix", "prime", "hotstar", "movie", "cinema", "pvr", "inox",
                          "concert", "game", "spotify", "youtube", "entertainment"],
        "Bills": ["electricity", "water", "bill", "recharge", "wifi", "internet", "jio", "airtel",
                  "bsnl", "vi", "vodafone", "utility", "rent"],
        "Education": ["book", "course", "udemy", "coaching", "tuition", "school", "college",
                      "fees", "stationery", "pen", "notebook"],
        "Fitness": ["gym", "fitness", "yoga", "workout", "protein", "supplement", "cult"],
        "Subscriptions": ["subscription", "netflix", "spotify", "prime", "adobe", "monthly",
                          "annual", "plan"],
    }
    for category, keywords in mapping.items():
        if any(kw in text_l for kw in keywords):
            return category
    return None


# ─── Graph Nodes ──────────────────────────────────────────────────
def supervisor_node(state: GraphState):
    """Smart router that classifies user intent."""
    prompt = f"""Classify this message into EXACTLY one word — 'log' or 'advise'.

'log' = any purchase, payment, spending, transaction (even casual/slang/mixed language)
'advise' = questions about money, savings, budgeting, financial decisions

Examples:
"spent 200 on zomato" → log
"paid 1.5k for uber" → log
"spent on gas, 40" → log
"bought coffee" → log
"canteen mein 50 rs" → log
"how do I save more?" → advise
"am I spending too much?" → advise

Message: '{state["user_input"]}'

Reply with ONLY 'log' or 'advise'."""
    decision = llm.invoke(prompt).content.strip().lower()
    route = "log" if "log" in decision else "advise"
    logger.info(f"🧠 Routed '{state['user_input'][:40]}' → {route}")
    return {"route": route}


def logger_agent(state: GraphState):
    """Extracts structured expense data. Regex pre-extracts amount as safety net."""
    raw = state["user_input"]

    # ── Pre-extract with regex so LLM has a hint ──
    regex_amount = extract_amount_regex(raw)
    regex_merchant = extract_merchant_hint(raw)
    regex_category = infer_category_from_text(raw)

    hint_lines = []
    if regex_amount:
        hint_lines.append(f"- Regex detected amount: ₹{regex_amount} — use this if you cannot find another.")
    if regex_merchant:
        hint_lines.append(f"- Regex detected merchant hint: '{regex_merchant}' — use if nothing better found.")
    if regex_category:
        hint_lines.append(f"- Keyword matched category: '{regex_category}' — use if unsure.")
    hints = "\n".join(hint_lines)

    structured_llm = llm.with_structured_output(GenerativeUIResponse)
    prompt = f"""You are Aura, an expert Indian expense extraction AI. Parse the following input into structured data.

INPUT: "{raw}"

{hints}

EXTRACTION RULES — follow strictly:
1. AMOUNT: Look for any number — "spent on gas, 40" → amount=40.0. Formats: "rs 200", "₹200", "2k"=2000, "1.5k"=1500. NEVER return null if a number exists anywhere.
2. MERCHANT: Extract the subject/place/service from the input. "gas" → "Gas Station", "coffee" → "Coffee Shop", "zomato" → "Zomato", "canteen" → "Canteen". If no name mentioned, infer from category ("Transport" → "Fuel Station", "Food" → "Restaurant"). NEVER return null — always infer something reasonable.
3. CATEGORY: Must be one of [Food, Tech, Travel, Shopping, Entertainment, Health, Education, Bills, Transport, Subscriptions, Groceries, Fitness, Other]. "gas"/"petrol"/"fuel" → Transport.
4. MESSAGE: 1-line witty Hinglish/Gen-Z comment about this spend. Playful, relatable, max 15 words.
5. EMOJI: Single most fitting emoji.
6. TAGS: 2-3 short contextual tags.
7. CONFIDENCE: 1.0 if all 3 found clearly, 0.85 if merchant inferred, 0.6 if category guessed.
8. ui_type: always "expense_orb".

Common patterns to handle:
- "spent on [item], [amount]" → merchant=[item], amount=[amount]  
- "[item] [amount]" → merchant=[item], amount=[amount]
- "ate at [place] for [amount]" → merchant=[place], amount=[amount]
- "paid [amount] for [item]" → merchant=[item], amount=[amount]
- "recharge kiya [amount]" → merchant="Recharge", category=Bills, amount=[amount]"""

    result = structured_llm.invoke(prompt)

    # ── Post-process: patch any nulls with regex fallbacks ──
    updates = {}
    if result.amount is None and regex_amount is not None:
        updates["amount"] = regex_amount
        logger.warning(f"⚡ Patched amount via regex: ₹{regex_amount}")

    if result.merchant is None:
        fallback_merchant = regex_merchant or (f"{result.category} Expense" if result.category else "Unknown")
        updates["merchant"] = fallback_merchant
        logger.warning(f"⚡ Patched merchant: '{fallback_merchant}'")

    if result.category is None and regex_category:
        updates["category"] = regex_category
        logger.warning(f"⚡ Patched category: '{regex_category}'")

    if updates:
        result = result.model_copy(update=updates)

    # ── Assign category color ──
    if result.category:
        cat_key = result.category.lower()
        if cat_key in CATEGORY_COLORS:
            result = result.model_copy(update={"color_hex": CATEGORY_COLORS[cat_key]})

    logger.info(f"📦 Logged: {result.merchant} | ₹{result.amount} | {result.category} | conf={result.confidence}")
    return {"final_payload": result}


def advisor_agent(state: GraphState):
    """Gives sharp, personalized financial advice."""
    structured_llm = llm.with_structured_output(GenerativeUIResponse)
    prompt = f"""You are Aura, a witty AI financial advisor for Gen-Z Indians.

User asked: "{state["user_input"]}"

Respond with:
1. Real, actionable financial wisdom — actually answer the question
2. Short (2 sentences max), Hinglish/Gen-Z tone — like a financially-savvy best friend
3. ui_type = "financial_alert"
4. Bold color (#FF6584 for warnings, #06D6A0 for positive tips, #6C63FF for neutral)
5. Fitting emoji, relevant tags like "saving-tip", "budgeting", "reality-check"
6. message = your actual advice
7. No amount or merchant needed"""
    result = structured_llm.invoke(prompt)
    logger.info(f"💡 Advice for: '{state['user_input'][:40]}...'")
    return {"final_payload": result}


# ─── Build the LangGraph ──────────────────────────────────────────
builder = StateGraph(GraphState)
builder.add_node("supervisor", supervisor_node)
builder.add_node("logger", logger_agent)
builder.add_node("advisor", advisor_agent)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", lambda x: x["route"], {"log": "logger", "advise": "advisor"})
builder.add_edge("logger", END)
builder.add_edge("advisor", END)
graph = builder.compile()

# ─── FastAPI App ──────────────────────────────────────────────────
app = FastAPI(
    title="Aura Engine",
    description="AI-powered expense intelligence backend using LangGraph + Groq",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "alive", "engine": "Aura v2", "timestamp": datetime.now().isoformat()}


@app.post("/api/process_intent")
async def process_intent(user_input: str):
    """Main endpoint: routes user input through LangGraph and returns structured UI payload."""
    if not user_input or not user_input.strip():
        raise HTTPException(status_code=400, detail="Empty input")
    try:
        result = graph.invoke({"user_input": user_input.strip()})
        payload = result["final_payload"]
        if payload is None:
            raise HTTPException(status_code=500, detail="LangGraph returned no payload")
        return payload
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Aura engine error: {str(e)}")


@app.post("/api/smart_summary", response_model=SummaryResponse)
async def smart_summary(req: SummaryRequest):
    """Analyzes a batch of expenses and returns AI-generated spending insights."""
    if not req.expenses:
        raise HTTPException(status_code=400, detail="No expenses provided")

    total = sum(e.get("amount", 0) or 0 for e in req.expenses)
    categories = {}
    merchants = {}
    biggest = 0.0

    for e in req.expenses:
        amt = e.get("amount", 0) or 0
        cat = e.get("category", "Other") or "Other"
        mer = e.get("merchant", "Unknown") or "Unknown"
        categories[cat] = categories.get(cat, 0) + amt
        merchants[mer] = merchants.get(mer, 0) + amt
        if amt > biggest:
            biggest = amt

    top_cat = max(categories, key=categories.get) if categories else "None"
    top_mer = max(merchants, key=merchants.get) if merchants else "None"
    daily_avg = total / max(len(req.expenses), 1)

    # Get AI-generated insight
    prompt = f"""You are Aura, a witty financial AI. Analyze this spending:
    Total: ₹{total:.0f}, Top category: {top_cat} (₹{categories.get(top_cat, 0):.0f}), 
    Top merchant: {top_mer}, {len(req.expenses)} transactions, daily avg: ₹{daily_avg:.0f}.
    
    Give: 1) A sharp 1-line insight about their spending pattern
    2) One concrete saving tip
    3) A mood label: "🔥 Splurging", "💚 Balanced", "⚠️ Overspending", or "🧊 Frugal"
    
    Format: insight|tip|mood"""

    try:
        ai_resp = llm.invoke(prompt).content.strip()
        parts = ai_resp.split("|")
        insight = parts[0].strip() if len(parts) > 0 else "Keep tracking!"
        tip = parts[1].strip() if len(parts) > 1 else "Try the 50-30-20 rule."
        mood = parts[2].strip() if len(parts) > 2 else "💚 Balanced"
    except Exception:
        insight = "Your spending data looks interesting!"
        tip = "Track every rupee — awareness is the first step."
        mood = "💚 Balanced"

    return SummaryResponse(
        total_spent=total,
        top_category=top_cat,
        top_merchant=top_mer,
        insight=insight,
        saving_tip=tip,
        mood=mood,
        daily_average=daily_avg,
        biggest_expense=biggest,
    )


if __name__ == "__main__":
    logger.info("🚀 Aura Engine v2 starting...")
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

"""
Daily economic calendar analysis via Google Gemini API.
Returns structured risk assessment that the orchestrator uses to gate trading.

Uses the `google.genai` SDK (not the deprecated `google.generativeai`) specifically
because it supports Google Search grounding — without it, Gemini has no way to know
what actually happened today/this week and will confidently fabricate plausible-
sounding but fictitious events. Every call here passes the `google_search` tool so
answers are backed by a real web search.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pytz as _pytz

_ISRAEL_TZ = _pytz.timezone("Asia/Jerusalem")

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config import Config
from src.utils.logger import get_logger
from src.utils.paths import data_path

logger = get_logger("news_analyzer")

# 2026-07-28: the digest was routinely coming back with ~20 items despite the
# prompt already saying "prefer 3 verified items over 8" — that's guidance, not
# a guarantee, and Gemini doesn't reliably self-limit. The user wants a short,
# genuinely-important-only briefing (3-5 items), so this is enforced in code,
# not just requested in the prompt: keep only the highest-confidence items, cap
# at MAX_DIGEST_ITEMS, and drop anything below MIN_DIGEST_CONFIDENCE entirely
# rather than padding a short day out to the cap.
MAX_DIGEST_ITEMS = 5
MIN_DIGEST_CONFIDENCE = 5

DIGEST_FILE = data_path("news_digest.json")

_PROMPT_TEMPLATE = """\
Today's real date is {date} ({weekday}), UTC. You have a Google Search tool — use it to look \
up the actual economic calendar for this real date before answering. Do not guess or recall \
a typical/generic calendar from training memory; search for "economic calendar {date}" and \
similar queries and only report events you actually found. If search turns up nothing \
significant, high_impact_events should be false and events_summary empty — that is a correct,
expected answer, not a failure.

You are a professional financial risk analyst. Analyze the economic calendar for the next 24 \
hours and identify all high-impact macroeconomic events that could affect the assets below.

FOREX:
- USD: Federal Reserve decisions, CPI, NFP, GDP, interest rate guidance
- EUR (EURUSD): ECB meetings, Eurozone CPI/GDP, German data
- GBP (GBPUSD): Bank of England decisions, UK CPI, Brexit-related developments
- JPY (USDJPY): Bank of Japan policy, Japanese CPI/GDP

METALS & COMMODITIES:
- Gold (XAUUSD): Fed policy, USD strength, inflation expectations, risk-off flows
- Silver (XAGUSD): Industrial demand signals, precious-metals sentiment
- Crude Oil (CL): OPEC+ decisions, EIA/API inventory reports, geopolitical risk
- Natural Gas (NG): Weather forecasts, EIA storage reports, seasonal demand

CRYPTO:
- Bitcoin (BTC) / Ethereum (ETH): Regulatory news, ETF flows, major exchange events

EQUITIES:
- Tech / growth stocks (NVDA, TSLA, AAPL, MSFT): Earnings, Fed rate expectations
- Broad market (SPY, QQQ): Macro catalysts, sector rotation

Risk level definitions:
- low:    No major scheduled events; normal trading conditions
- medium: Important data releases (CPI, NFP, central bank speeches, inventory reports)
- high:   Central bank rate decisions, FOMC, major geopolitical events, OPEC decisions

Respond ONLY with a valid JSON object (no markdown, no extra text) in exactly this format:
{{
  "high_impact_events": <true|false>,
  "event_times_utc": ["HH:MM", ...],
  "affected_assets": ["XAUUSD"|"XAGUSD"|"EURUSD"|"GBPUSD"|"USDJPY"|"CL"|"NG"|"BTC"|"ETH"|"SPY", ...],
  "events_summary": ["brief description of each event", ...],
  "risk_level": "low"|"medium"|"high",
  "trading_recommendation": "<one sentence>",
  "reasoning": "<1-2 sentence explanation of the risk assessment>",
  "avoid_trading_windows": ["HH:MM-HH:MM", ...]
}}
"""

_MORNING_DIGEST_PROMPT_TEMPLATE = """\
Today's real date is {date} ({weekday}). Treat this as ground truth for how you phrase \
search queries — do not reason about what date you "think" it is from training memory.

You have a Google Search tool. You MUST use it — search multiple times — before writing \
any item below. This is a real-world news briefing, not a creative-writing exercise:
every single item must come from an actual search result you retrieved just now for \
{date} or the surrounding days. Do not invent, extrapolate, combine unrelated facts, or \
guess plausible-sounding product names/version numbers/executives. If your searches don't \
turn up a clear, real, checkable item for a category, LEAVE IT OUT — an empty or short list \
is correct and expected; a fabricated item is a failure. Prefer 3 verified items over 8 where \
half are guesses.

Run searches for at least these angles before answering:
- "AI news {date}" / "OpenAI Google Microsoft Meta Nvidia news {date}"
- "geopolitical news today {date}" / whatever active conflicts are currently in the news
- "market news {date}" / "stock market today {date}"

Return AT MOST 5 items total across all three categories combined, not 5 per category —
this is a short daily briefing for a trader, not an exhaustive news roundup. If you find
more than 5 real candidates, keep only the 5 with the highest `confidence` (the
market-direction-certainty field defined below), and cut the rest. Fewer than 5 is fine
and expected on a quiet day — never pad the list to reach 5.

For an active trader, cover the next 3 days (today, tomorrow, day after) across:
1. AI / TECH INDUSTRY — real announcements from Google, OpenAI, Microsoft, Meta, NVIDIA, \
Apple, Amazon, or other major tech/AI companies (model releases, product launches, earnings, \
partnerships, regulatory action) that you found via search.
2. GEOPOLITICAL / WAR RISK — real, currently-reported developments in active conflicts, \
sanctions, elections, or other geopolitical events with market relevance, found via search.
3. OTHER MARKET-MOVING NEWS — anything else real and search-verified likely to move markets \
(corporate events, central bank surprises, commodity supply shocks, etc.)

For each item, note which of these watched assets it could affect: XAUUSD, XPTUSD, EURUSD, \
GBPUSD, USDJPY, BTC, ETH, SOL, XRP, INTC, GOOGL, SPY, QQQ, NVDA, TSLA, AAPL, MSFT, AMZN, \
META, CL. Also give a short `source_hint` — the publisher/domain name your search result for \
that item came from (e.g. "reuters.com", "bloomberg.com") — leave it "" only if you truly \
cannot recall which result it came from.

For each item also fill:
- `brief_arabic`: a short, natural 1-2 sentence Arabic summary of the item (not a stiff \
literal translation — write it the way a financial news brief would actually be written \
in Arabic). This is for a trader who reads Arabic faster than English — keep it clear \
and concrete, not vague.
- `expected`: what the market/analysts/consensus was expecting for this item, ONLY if you \
actually found a stated forecast, estimate, or consensus figure via search (economic data \
releases usually have one, e.g. "analysts expected CPI +0.3% MoM, prior +0.2%"; product \
launches or breaking geopolitical events usually don't). If you found no explicit \
expectation, leave it "" — do not invent a plausible-sounding number.
- `confidence`: integer 1-10 — this is NOT "how sure am I this event is real" (search \
already confirms that, it's a separate question). It is "how sure am I about the market \
DIRECTION this causes for the specific assets listed" — and that is almost always LESS \
certain than the event itself, because markets are forward-looking, reactions can already \
be priced in, and most news has an ambiguous or mixed market effect even when the event is \
100% confirmed. Calibrate against the RELIABILITY OF THE CAUSAL LINK, not the reliability \
of the news:
    * 8-10: reserved for cases with a well-established, direct, historically reliable \
      transmission mechanism to the named assets AND a clear surprise/magnitude (e.g. a \
      confirmed outsized inflation miss vs. consensus moving rate-sensitive assets; a \
      confirmed major physical supply disruption moving oil directly). This should be rare.
    * 4-7: the event is real and plausibly moves the named assets in the stated direction, \
      but the reaction could reasonably go either way, be muted, or already be priced in —
      this is where MOST items belong, including most geopolitical and general corporate news.
    * 1-3: the connection between the news and the asset direction is speculative or indirect.
    * A well-confirmed event does NOT by itself justify a high confidence — confirming the
      event happened and being sure of its market direction are different questions. If in
      doubt, prefer the lower number.

Respond ONLY with a valid JSON object (no markdown, no extra text) in exactly this format:
{{
  "items": [
    {{
      "category": "ai_tech"|"geopolitical"|"market",
      "headline": "<short headline, from a real search result>",
      "when": "today"|"tomorrow"|"day_after_tomorrow",
      "summary": "<1-2 sentence summary of what the search result actually said>",
      "brief_arabic": "<1-2 sentence Arabic summary>",
      "expected": "<consensus/forecast you actually found via search, or \\"\\" if none>",
      "affected_assets": ["GOOGL", ...],
      "impact": "bullish"|"bearish"|"neutral"|"uncertain",
      "confidence": <integer 1-10, calibrated per the rules above>,
      "source_hint": "<publisher/domain, or \\"\\" if unsure>"
    }}
  ],
  "overall_market_mood": "risk-on"|"risk-off"|"mixed"|"uncertain",
  "top_watch_item": "<one sentence: the single most important VERIFIED thing to watch>"
}}
"""


@dataclass
class NewsContext:
    """Structured output from the daily news analysis."""
    date: str
    high_impact_events: bool = False
    event_times_utc: list[str] = field(default_factory=list)
    event_times_israel: list[str] = field(default_factory=list)
    affected_assets: list[str] = field(default_factory=list)
    events_summary: list[str] = field(default_factory=list)
    risk_level: str = "low"           # 'low' | 'medium' | 'high'
    trading_recommendation: str = ""
    reasoning: str = ""
    avoid_trading_windows: list[str] = field(default_factory=list)
    raw_response: str = ""
    error: Optional[str] = None

    def is_asset_affected(self, symbol: str) -> bool:
        return symbol in self.affected_assets

    def is_window_active(self, utc_now: datetime) -> bool:
        """Return True if current UTC time falls inside any avoid-trading window."""
        current = utc_now.hour * 60 + utc_now.minute
        for window in self.avoid_trading_windows:
            try:
                start_str, end_str = window.split("-")
                sh, sm = map(int, start_str.split(":"))
                eh, em = map(int, end_str.split(":"))
                start = sh * 60 + sm
                end = eh * 60 + em
                # Add 30-minute buffer on each side
                if start - 30 <= current <= end + 30:
                    return True
            except (ValueError, AttributeError):
                continue
        return False


_TRADE_VERDICT_PROMPT_TEMPLATE = """\
Today's real date is {date}. You have a Google Search tool — use it now to check for any \
real, recent news (last 24-48 hours) specifically about {symbol} that could affect a \
{direction_upper} trade. Search things like "{symbol} news today", "{symbol} price news \
{date}", and anything relevant to its asset class (macro data, earnings, regulatory action, \
exchange/protocol incidents, geopolitical developments).

A technical trading system already generated this {direction_upper} setup on {symbol} using \
{n_methods} independent method(s): {methods_list}.
Its stated technical reason: "{reason}"
Entry: {entry}, Stop: {stop}, Target: {target}, R:R: {rr:.2f}

Your job is NOT to re-judge the technicals — trust the system's technical read completely. \
Your job is ONLY to check: does anything in REAL, CURRENT news you can actually find \
contradict or support taking this {direction_upper} trade right now? E.g. a surprise rate \
decision, a major hack/exploit, a regulatory action, an earnings miss, a geopolitical shock \
— something a technical-only system has no way to see coming.

If you find nothing notable, that is the normal, expected result on most checks — most setups \
have no relevant breaking news, and "supports_trade": true with risk_flag "none" and a short \
reasoning ("no notable news found") is the correct, common answer. Reserve "avoid" for a \
genuine, current, search-verified event that directly and materially contradicts this specific \
direction — not general uncertainty or a plausible-sounding worry you have not actually \
verified via search.

Respond ONLY with a valid JSON object (no markdown, no extra text) in exactly this format:
{{
  "supports_trade": <true|false>,
  "confidence": <integer 1-10 — how sure are you in this news read, not in the technical setup>,
  "risk_flag": "none"|"caution"|"avoid",
  "reasoning": "<1-2 sentences — cite what you actually found, or state you found nothing notable>"
}}
"""


@dataclass
class TradeVerdict:
    """Result of NewsAnalyzer.analyze_trade() — a per-candidate, real-time news
    sanity check layered on top of (never a replacement for) the technical
    score. `checked=False` means the API call itself failed; callers must treat
    that as "no opinion" and proceed on technicals alone, never as a veto."""
    checked: bool = True
    supports_trade: bool = True
    confidence: int = 0            # 1-10, 0 if unset/unchecked
    risk_flag: str = "none"        # "none" | "caution" | "avoid"
    reasoning: str = ""
    raw_response: str = ""
    error: Optional[str] = None


@dataclass
class DigestItem:
    """One news item inside a MorningDigest."""
    category: str          # 'ai_tech' | 'geopolitical' | 'market'
    headline: str
    when: str              # 'today' | 'tomorrow' | 'day_after_tomorrow'
    summary: str
    affected_assets: list[str] = field(default_factory=list)
    impact: str = "uncertain"   # 'bullish' | 'bearish' | 'neutral' | 'uncertain'
    source_hint: str = ""       # publisher/domain the model says it came from (model-reported)
    brief_arabic: str = ""      # short Arabic summary
    expected: str = ""          # consensus/forecast actually found via search, if any
    confidence: int = 0         # 1-10, calibrated against evidence strength (0 = unset)


@dataclass
class MorningDigest:
    """Structured output from NewsAnalyzer.morning_digest()."""
    date: str
    items: list[DigestItem] = field(default_factory=list)
    overall_market_mood: str = "uncertain"   # 'risk-on' | 'risk-off' | 'mixed' | 'uncertain'
    top_watch_item: str = ""
    # Real, API-verified search results the model actually used this call (title + url) —
    # unlike source_hint above (self-reported by the model), this list comes straight from
    # Gemini's grounding metadata, so it's the trustworthy proof that a real search happened.
    sources: list[dict] = field(default_factory=list)
    raw_response: str = ""
    error: Optional[str] = None


def _select_top_items(items: list["DigestItem"]) -> list["DigestItem"]:
    """Enforced in code, not just requested in the prompt (see MAX_DIGEST_ITEMS
    comment near the top of this file) — Gemini doesn't reliably self-limit.
    Drops anything below MIN_DIGEST_CONFIDENCE entirely rather than padding a
    quiet day out to the cap, then keeps only the highest-confidence remainder
    up to MAX_DIGEST_ITEMS."""
    kept = [it for it in items if it.confidence >= MIN_DIGEST_CONFIDENCE]
    kept.sort(key=lambda it: it.confidence, reverse=True)
    if len(kept) > MAX_DIGEST_ITEMS:
        logger.info(f"Morning digest: kept top {MAX_DIGEST_ITEMS} of {len(kept)} qualifying items")
    return kept[:MAX_DIGEST_ITEMS]


# Fallback returned when API is unavailable
_SAFE_DEFAULT = NewsContext(
    date="",
    high_impact_events=False,
    risk_level="medium",
    trading_recommendation="API unavailable — trade with reduced risk",
    error="Gemini API unavailable",
)


class NewsAnalyzer:
    """
    Wraps Google Gemini to provide daily economic risk assessments.

    Usage:
        analyzer = NewsAnalyzer(config)
        context = await analyzer.analyze_today()
        if context.risk_level == "high":
            # Skip trading
    """

    def __init__(self, config: Config, model_name: str = "gemini-2.5-flash") -> None:
        self._config = config
        self._model_name = model_name
        self._client: Optional[genai.Client] = None
        self._last_context: Optional[NewsContext] = None
        self._last_date: Optional[str] = None
        self._last_digest: Optional[MorningDigest] = None
        self._last_digest_date: Optional[str] = None

    def _init_model(self) -> None:
        if self._client is None:
            # 2026-08-25: no timeout meant a hung connection (e.g. a stale socket
            # left over from a system sleep/resume) could block this call — and
            # this whole process, since it's called synchronously from the main
            # loop — forever. Traced live: the bot froze for 5+ hours after a
            # Windows sleep/wake cycle with zero further activity. A 45s cap
            # means a bad connection fails fast and the next 15-min cycle just
            # retries, instead of the process silently going dark indefinitely.
            self._client = genai.Client(
                api_key=self._config.GEMINI_API_KEY,
                http_options=types.HttpOptions(timeout=45_000),
            )
            logger.info(f"Gemini client initialised: {self._model_name}")

    def _generate(self, prompt: str):
        """Call Gemini with Google Search grounding enabled — without this the model
        has no way to know what actually happened today and will fabricate plausible
        but fictitious events instead of reporting real news. Low temperature so it
        sticks to what the search results actually said instead of embellishing."""
        return self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.15,
            ),
        )

    @staticmethod
    def _extract_sources(response) -> list[dict]:
        """Pull the real, API-verified search results Gemini grounded on this call —
        proof a search actually happened, independent of anything the model self-reports
        in the JSON body."""
        sources: list[dict] = []
        try:
            gm = response.candidates[0].grounding_metadata
            if not gm or not gm.grounding_chunks:
                return sources
            seen = set()
            for chunk in gm.grounding_chunks:
                web = getattr(chunk, "web", None)
                if not web or not web.uri:
                    continue
                if web.uri in seen:
                    continue
                seen.add(web.uri)
                sources.append({"title": web.title or web.uri, "uri": web.uri})
        except Exception as exc:
            logger.debug(f"Could not extract grounding sources: {exc}")
        return sources

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def analyze_today(self, force_refresh: bool = False) -> NewsContext:
        """
        Fetch and parse today's economic risk context.

        Results are cached for the day — subsequent calls return the cached
        value unless force_refresh=True.

        Args:
            force_refresh: Ignore cache and re-query the API.

        Returns:
            NewsContext dataclass.
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        if not force_refresh and self._last_date == today and self._last_context:
            logger.debug("Returning cached news context")
            return self._last_context

        try:
            context = await self._fetch_and_parse(today)
        except Exception as exc:
            logger.error(f"NewsAnalyzer failed: {exc}")
            context = NewsContext(
                date=today,
                high_impact_events=False,
                risk_level="medium",
                trading_recommendation="Analysis failed — trade with caution",
                error=str(exc),
            )

        self._last_context = context
        self._last_date = today
        return context

    async def morning_digest(self, force_refresh: bool = False) -> MorningDigest:
        """
        Fetch and parse the 3-day AI/tech + geopolitical + market news briefing.

        Cached for the day like analyze_today(); pass force_refresh=True to re-query
        immediately (useful for manually testing before the scheduled morning send).

        Args:
            force_refresh: Ignore cache and re-query the API.

        Returns:
            MorningDigest dataclass.
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        if not force_refresh and self._last_digest_date == today and self._last_digest:
            logger.debug("Returning cached morning digest")
            return self._last_digest

        try:
            digest = await self._fetch_and_parse_digest(today)
        except Exception as exc:
            logger.error(f"Morning digest failed: {exc}")
            digest = MorningDigest(date=today, error=str(exc))

        self._last_digest = digest
        self._last_digest_date = today
        return digest

    async def analyze_trade(
        self,
        symbol: str,
        direction: str,
        methods: list[str],
        reason: str,
        entry: float,
        stop: float,
        target: float,
        rr: float,
    ) -> TradeVerdict:
        """
        Real-time news sanity check for one specific trade candidate that already
        cleared the technical score bar — never cached (each candidate is unique),
        never blocking on failure (returns checked=False so the caller proceeds on
        technicals alone, same fail-open philosophy as analyze_today()/morning_digest()).
        """
        try:
            return await self._fetch_trade_verdict(symbol, direction, methods, reason, entry, stop, target, rr)
        except Exception as exc:
            logger.warning(f"Trade-verdict check failed for {symbol} {direction}: {exc}")
            return TradeVerdict(checked=False, error=str(exc))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        retry=retry_if_exception_type(Exception),
    )
    async def _fetch_and_parse(self, date: str) -> NewsContext:
        self._init_model()
        weekday = datetime.strptime(date, "%Y-%m-%d").strftime("%A")
        prompt = _PROMPT_TEMPLATE.format(date=date, weekday=weekday)

        logger.info(f"Querying Gemini for economic calendar: {date} ({weekday})")
        response = self._generate(prompt)
        raw = response.text.strip()

        logger.debug(f"Gemini raw response ({len(raw)} chars)")
        data = _parse_json_response(raw)

        event_times_utc = data.get("event_times_utc", [])

        # Convert UTC event times to Israel local time for display
        event_times_israel: list[str] = []
        for utc_str in event_times_utc:
            try:
                hh, mm = map(int, utc_str.strip().split(":"))
                utc_dt = datetime.now(timezone.utc).replace(
                    hour=hh, minute=mm, second=0, microsecond=0
                )
                il_dt = utc_dt.astimezone(_ISRAEL_TZ)
                event_times_israel.append(f"{il_dt.strftime('%H:%M')} IL ({utc_str} UTC)")
            except Exception:
                event_times_israel.append(utc_str)

        context = NewsContext(
            date=date,
            high_impact_events=bool(data.get("high_impact_events", False)),
            event_times_utc=event_times_utc,
            event_times_israel=event_times_israel,
            affected_assets=data.get("affected_assets", []),
            events_summary=data.get("events_summary", []),
            risk_level=str(data.get("risk_level", "low")).lower(),
            trading_recommendation=str(data.get("trading_recommendation", "")),
            reasoning=str(data.get("reasoning", "")),
            avoid_trading_windows=data.get("avoid_trading_windows", []),
            raw_response=raw,
        )

        logger.info(
            f"News analysis complete: risk_level={context.risk_level}, "
            f"high_impact={context.high_impact_events}, "
            f"affected={context.affected_assets}"
        )
        return context

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        retry=retry_if_exception_type(Exception),
    )
    async def _fetch_and_parse_digest(self, date: str) -> MorningDigest:
        self._init_model()
        weekday = datetime.strptime(date, "%Y-%m-%d").strftime("%A")
        prompt = _MORNING_DIGEST_PROMPT_TEMPLATE.format(date=date, weekday=weekday)

        logger.info(f"Querying Gemini for morning digest: {date} ({weekday})")
        response = self._generate(prompt)
        raw = response.text.strip()
        sources = self._extract_sources(response)

        logger.debug(f"Gemini digest raw response ({len(raw)} chars), {len(sources)} sources")
        data = _parse_json_response(raw)

        items = [
            DigestItem(
                category=str(it.get("category", "market")),
                headline=str(it.get("headline", "")),
                when=str(it.get("when", "today")),
                summary=str(it.get("summary", "")),
                affected_assets=it.get("affected_assets", []),
                impact=str(it.get("impact", "uncertain")),
                source_hint=str(it.get("source_hint", "")),
                brief_arabic=str(it.get("brief_arabic", "")),
                expected=str(it.get("expected", "")),
                confidence=_safe_confidence(it.get("confidence")),
            )
            for it in data.get("items", [])
        ]
        items = _select_top_items(items)

        digest = MorningDigest(
            date=date,
            items=items,
            overall_market_mood=str(data.get("overall_market_mood", "uncertain")),
            top_watch_item=str(data.get("top_watch_item", "")),
            sources=sources,
            raw_response=raw,
        )
        logger.info(
            f"Morning digest complete: {len(items)} items, {len(sources)} verified sources, "
            f"mood={digest.overall_market_mood}"
        )
        return digest

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, min=3, max=15),
        retry=retry_if_exception_type(Exception),
    )
    async def _fetch_trade_verdict(
        self,
        symbol: str,
        direction: str,
        methods: list[str],
        reason: str,
        entry: float,
        stop: float,
        target: float,
        rr: float,
    ) -> TradeVerdict:
        self._init_model()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        prompt = _TRADE_VERDICT_PROMPT_TEMPLATE.format(
            date=today,
            symbol=symbol,
            direction_upper=direction.upper(),
            n_methods=len(methods),
            methods_list=", ".join(methods) or "n/a",
            reason=reason,
            entry=entry, stop=stop, target=target, rr=rr,
        )

        logger.info(f"Querying Gemini trade verdict: {symbol} {direction.upper()}")
        response = self._generate(prompt)
        raw = response.text.strip()
        data = _parse_json_response(raw)

        verdict = TradeVerdict(
            checked=True,
            supports_trade=bool(data.get("supports_trade", True)),
            confidence=_safe_confidence(data.get("confidence")),
            risk_flag=str(data.get("risk_flag", "none")).lower(),
            reasoning=str(data.get("reasoning", "")),
            raw_response=raw,
        )
        logger.info(
            f"Trade verdict {symbol} {direction.upper()}: supports={verdict.supports_trade} "
            f"risk={verdict.risk_flag} confidence={verdict.confidence}/10 — {verdict.reasoning}"
        )
        return verdict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_confidence(value) -> int:
    """Clamp Gemini's self-reported confidence to a sane 0-10 int; 0 if missing/invalid."""
    try:
        return max(0, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return 0


def _parse_json_response(text: str) -> dict:
    """
    Extract and parse JSON from Gemini's response.
    Handles markdown code fences that the model sometimes adds.
    """
    # Strip markdown fences if present
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()

    # Find first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error(f"Failed to parse Gemini JSON: {exc}\nRaw: {text[:500]}")
        raise ValueError(f"Gemini response is not valid JSON: {exc}") from exc


_CATEGORY_EMOJI = {"ai_tech": "\U0001f916", "geopolitical": "\U0001f30d", "market": "\U0001f4ca"}
_IMPACT_EMOJI = {
    "bullish": "\U0001f7e2", "bearish": "\U0001f534",
    "neutral": "⚪", "uncertain": "\U0001f7e1",
}
_MOOD_EMOJI = {
    "risk-on": "\U0001f7e2", "risk-off": "\U0001f534",
    "mixed": "\U0001f7e1", "uncertain": "⚪",
}
_WHEN_LABEL = {
    "today": "Today", "tomorrow": "Tomorrow", "day_after_tomorrow": "Day after tomorrow",
}


# Telegram's sendMessage hard-limits text to 4096 UTF-16 code units. A digest with
# several items (English + Arabic + expected + confidence + sources per item)
# routinely exceeds that — confirmed live at 10,957 chars for a 13-item digest.
# Real bug this found: the oversized message was silently rejected by Telegram
# and the caller logged "sent" anyway without checking tg.send()'s return value.
# format_morning_digest_telegram now returns a LIST of message chunks (never
# splitting a single item's block across two messages) so the caller can send
# each one and actually verify delivery. 3500 leaves a safety margin under the
# 4096 hard limit for HTML entity expansion and multi-unit emoji.
_TELEGRAM_CHUNK_LIMIT = 3500


def format_morning_digest_telegram(digest: MorningDigest) -> list[str]:
    """Format a MorningDigest as one or more HTML Telegram messages (see module
    note on _TELEGRAM_CHUNK_LIMIT for why this can be more than one)."""
    try:
        from src.utils.telegram_notifier import _esc
    except ImportError:
        def _esc(t: str) -> str:
            return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    if digest.error:
        return [
            f"<b>\U0001f305 Morning Briefing — {_esc(digest.date)}</b>\n\n"
            f"⚠️ Digest unavailable: {_esc(digest.error)}"
        ]

    mood_emoji = _MOOD_EMOJI.get(digest.overall_market_mood, "⚪")
    header = (
        f"<b>\U0001f305 Morning Briefing — {_esc(digest.date)}</b>\n"
        f"Market mood: {mood_emoji} {_esc(digest.overall_market_mood)}"
    )
    blocks = [header]

    if not digest.items:
        blocks.append(
            "No search-verified items for the next 3 days — that's the model "
            "finding nothing notable, not an error."
        )
    else:
        for it in digest.items:
            cat_e = _CATEGORY_EMOJI.get(it.category, "\U0001f4cc")
            imp_e = _IMPACT_EMOJI.get(it.impact, "\U0001f7e1")
            when = _WHEN_LABEL.get(it.when, it.when)
            assets = ", ".join(it.affected_assets) if it.affected_assets else "—"
            src_note = f" ({_esc(it.source_hint)})" if it.source_hint else ""
            conf_note = f"  |  Confidence: {it.confidence}/10" if it.confidence else ""

            block = (
                f"{cat_e} <b>{_esc(it.headline)}</b> ({_esc(when)}) {imp_e}{conf_note}\n"
                f"{_esc(it.summary)}{src_note}\n"
            )
            if it.brief_arabic:
                block += f"\U0001f1f8\U0001f1e6 {_esc(it.brief_arabic)}\n"
            if it.expected:
                block += f"Expected: {_esc(it.expected)}\n"
            block += f"Affects: {_esc(assets)}"
            if len(block) > _TELEGRAM_CHUNK_LIMIT:
                block = block[: _TELEGRAM_CHUNK_LIMIT - 1] + "…"
            blocks.append(block)

    if digest.top_watch_item:
        blocks.append(f"\U0001f440 <b>Top watch:</b> {_esc(digest.top_watch_item)}")

    if digest.sources:
        src_lines = ["<b>Sources searched this run:</b>"]
        for s in digest.sources[:8]:
            src_lines.append(f'• <a href="{_esc(s["uri"])}">{_esc(s["title"][:70])}</a>')
        blocks.append("\n".join(src_lines))

    blocks.append(
        "<i>⚠️ AI-generated briefing, grounded in the search results above — "
        "verify before trading on it.</i>"
    )

    # Greedily pack blocks into chunks under the limit — never split a block.
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for block in blocks:
        block_len = len(block) + 2  # +2 for the "\n\n" join separator
        if current and current_len + block_len > _TELEGRAM_CHUNK_LIMIT:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(block)
        current_len += block_len
    if current:
        chunks.append("\n\n".join(current))

    if len(chunks) > 1:
        chunks = [f"<i>({i + 1}/{len(chunks)})</i>\n{c}" for i, c in enumerate(chunks)]

    return chunks


def save_digest(digest: MorningDigest, generated_at_utc: Optional[str] = None) -> None:
    """Persist the latest digest to DIGEST_FILE so a separate process (the dashboard)
    can display it without needing its own Gemini client/API key round trip."""
    payload = asdict(digest)
    payload["generated_at_utc"] = generated_at_utc or datetime.now(timezone.utc).isoformat()
    try:
        DIGEST_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"Could not save digest to {DIGEST_FILE}: {exc}")


def load_digest() -> Optional[dict]:
    """Load the last persisted digest as a plain dict, or None if none exists yet."""
    if not DIGEST_FILE.exists():
        return None
    try:
        return json.loads(DIGEST_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read digest file: {exc}")
        return None

"""Configuration management — loads from project root .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).parent.parent
load_dotenv(_ROOT / ".env")


class Config:
    """Flat configuration — all attributes match .env variable names exactly."""

    # Telegram
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

    # Trading
    PAPER_TRADING          = os.getenv("PAPER_TRADING", "True").lower() == "true"
    INITIAL_CAPITAL        = float(os.getenv("INITIAL_CAPITAL", "1000000"))
    MAX_POSITION_SIZE_PCT  = float(os.getenv("MAX_POSITION_SIZE_PCT", "0.10"))
    RISK_PER_TRADE         = float(os.getenv("RISK_PER_TRADE", "0.02"))
    MAX_DRAWDOWN_PCT       = float(os.getenv("MAX_DRAWDOWN_PCT", "0.15"))
    MAX_CONSECUTIVE_LOSSES = int(os.getenv("MAX_CONSECUTIVE_LOSSES", "5"))

    # Strategies
    TREND_FOLLOWING_ENABLED = os.getenv("TREND_FOLLOWING_ENABLED", "True").lower() == "true"
    MEAN_REVERSION_ENABLED  = os.getenv("MEAN_REVERSION_ENABLED", "True").lower() == "true"
    BREAKOUT_ENABLED        = os.getenv("BREAKOUT_ENABLED", "True").lower() == "true"

    # Timeframes
    EXECUTION_TIMEFRAME = os.getenv("EXECUTION_TIMEFRAME", "15m")
    MACRO_TIMEFRAME     = os.getenv("MACRO_TIMEFRAME", "4h")

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE  = os.getenv("LOG_FILE", "logs/trading.log")

    # Legacy IBKR (optional — only used if running src.main)
    IBKR_HOST      = os.getenv("IBKR_HOST", "127.0.0.1")
    IBKR_PORT      = int(os.getenv("IBKR_PORT", "7497"))
    IBKR_CLIENT_ID = int(os.getenv("IBKR_CLIENT_ID", "1"))
    IBKR_ACCOUNT   = os.getenv("IBKR_ACCOUNT", "")

    # Legacy Supabase (optional)
    SUPABASE_URL = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

    # Legacy AI
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


config = Config()

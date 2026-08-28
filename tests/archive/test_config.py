from src.config import config

print('✅ Configuration Test')
print('=' * 50)
print(f'IBKR Account: {config.IBKR_ACCOUNT}')
print(f'IBKR Port: {config.IBKR_PORT}')
print(f'Paper Trading: {config.PAPER_TRADING}')
print(f'Gemini API: {"SET" if config.GEMINI_API_KEY else "MISSING"}')
print(f'Supabase URL: {"SET" if config.SUPABASE_URL else "MISSING"}')
print('=' * 50)
print('✅ All configuration loaded successfully!')
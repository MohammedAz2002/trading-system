from src.data.database import Database
from src.config import config

db = Database(config)
db.connect()  # Add this line to connect first

trades = db._client.table('trades').select('*').execute()

print(f'Total trades in database: {len(trades.data)}')
if trades.data:
    total_pnl = sum(float(t.get('pnl', 0) or 0) for t in trades.data)
    print(f'Total P&L from all trades: ${total_pnl:.2f}')
    
    # Show last 5 trades
    print('\nLast 5 trades:')
    for t in trades.data[-5:]:
        print(f"  {t.get('symbol')} {t.get('strategy')}: ${t.get('pnl', 0)}")
else:
    print('No trades in database yet.')
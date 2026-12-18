# Running the bot 24/7 (even with your PC off)

Your PC can't run anything while it's off, so for round-the-clock signals the bot
has to live on an **always-on machine**. The code is ready for that: the
**supervisor** (`python -m src.supervisor`) launches the signal engine *and* the
dashboard, restarts either one if it crashes or hangs, and messages you on
Telegram when something breaks or recovers.

You run **one** command — the supervisor — and it runs the rest. (Don't also
start `src.main_signals` / `src.dashboard_server` by hand on the same host: each
takes a single-instance lock and the duplicates would refuse to start.)

## What you need wherever it runs

Three environment variables (never commit them, never bake them into an image):

```
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
GEMINI_API_KEY=...
```

A health check is available at `GET /api/health` on port 5050 — it returns HTTP
**503** (not 200) when the engine's heartbeat is stale, so any uptime monitor can
watch it.

## Persistence — DO THIS or the bot forgets everything ⚠️

The bot's whole intelligence lives in `signals.db` (trade history, the proven-edge
gate, the agents' learning). On most hosts the container filesystem is **ephemeral**
— wiped on every redeploy/restart. Two consequences if you skip this:

1. the DB resets to empty on each restart, and
2. an empty DB **deadlocks sending** (the proven-edge gate needs closed trades, and
   with none nothing sends, so nothing ever closes).

The fix is built in:

- All data files live under one folder, set by the **`DATA_DIR`** env var
  (default: project root, for local runs).
- A **persistent volume** mounted at that folder keeps them across restarts.
- On first boot the supervisor **seeds** `signals.db` from `seed/signals.db` in the
  repo, so a fresh volume starts with your real history (the bot sends from day one).

**On Railway:** add a **Volume** to the service, mount path **`/data`**, then set
env var **`DATA_DIR=/data`**. That's it — first deploy seeds it, and it persists
forever after.

---

## Option A — A cheap cloud VM (most control, ~$4–6/mo)

A small VPS (Hetzner CX22, DigitalOcean, Oracle Cloud Free Tier, etc.) running
Linux. Run it under `systemd` so it starts on boot and restarts on reboot:

```ini
# /etc/systemd/system/signalbot.service
[Unit]
Description=Signal Bot Supervisor
After=network-online.target

[Service]
WorkingDirectory=/opt/trading-system
EnvironmentFile=/opt/trading-system/.env
ExecStart=/opt/trading-system/venv/bin/python -m src.supervisor
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now signalbot
journalctl -u signalbot -f        # live logs
```

(`systemd` restarts the supervisor itself if the whole thing ever dies; the
supervisor restarts the engine/dashboard inside it.)

## Option B — Docker anywhere (VM, Fly.io, Railway, Render, a NAS)

A `Dockerfile` is included. Build and run with your env file:

```bash
docker build -t signalbot .
docker run -d --name signalbot --restart unless-stopped \
  --env-file .env -p 5050:5050 signalbot
docker logs -f signalbot
```

`--restart unless-stopped` brings it back after a host reboot.

## Option C — A PaaS (Railway / Render / Fly.io) — easiest, no server admin

The included `Procfile` (`worker: python -m src.supervisor`) and `runtime.txt`
are what these platforms read.

- **Railway / Render:** new project from this repo → it detects the Procfile →
  add the three env vars in the dashboard → deploy. Expose port 5050 if you want
  the web dashboard public (optional).
- **Fly.io:** `fly launch` (uses the Dockerfile) → `fly secrets set TELEGRAM_BOT_TOKEN=… TELEGRAM_CHAT_ID=… GEMINI_API_KEY=…` → `fly deploy`.

> Note: free tiers that **sleep** idle apps are not suitable — a worker that
> sends signals must stay awake. Use a plan that keeps a worker running (these
> are usually a few dollars a month).

## Option D — A device at home that stays on (Raspberry Pi / old laptop / NAS)

Same as Option A (systemd) or B (Docker). Cheapest long-term, but it's only as
reliable as your home power and internet.

---

## Optional extra watchdog: an external ping

The supervisor watches the processes from *inside* the host. For a belt-and-braces
check from *outside* (so you're told even if the whole host dies), point a free
uptime monitor (e.g. UptimeRobot) at `http://<your-host>:5050/api/health` every
few minutes — it alerts you if the box goes dark entirely.

## Which to pick?

- **Want it handled with the least fuss** → Option C (Railway/Render).
- **Comfortable with a Linux box / want lowest cost & full control** → Option A.
- **Already have a Pi/NAS on 24/7** → Option D.

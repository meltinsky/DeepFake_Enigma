"""
Optional notifications of the overnight pipeline (phone / chat), configured in configs/pipeline.yaml (`notifications:`).

Nothing is sent unless a provider is configured and its secret is present in an environment variable; the secrets are
never written to the config, the logs or the status page. A failed notification never stops the pipeline.

    ntfy      POST to a topic URL (https://ntfy.sh/<your-private-topic>), the app is free
    slack     incoming-webhook URL
    discord   webhook URL
    telegram  bot token + chat id

Events: step_failed (a step used all its attempts), training_done (a model finished training), finished, stopped, interrupted.
"""

import json
import os
import urllib.request


def _post(url, data, headers):
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=10):
        pass


def send(cfg, event, title, message):
    """Send a notification if the provider is configured and `event` is enabled. Returns True if sent."""
    cfg = cfg or {}
    provider = str(cfg.get("provider") or "none").lower()
    if provider == "none" or event not in (cfg.get("events") or []):
        return False
    text = f"{title}\n{message}"
    try:
        if provider == "telegram":
            token, chat = os.environ.get(cfg.get("telegram_token_env", "")), os.environ.get(cfg.get("telegram_chat_env", ""))
            if not token or not chat:
                return False
            _post(f"https://api.telegram.org/bot{token}/sendMessage",
                  json.dumps({"chat_id": chat, "text": text}).encode(), {"Content-Type": "application/json"})
            return True

        url = os.environ.get(cfg.get("url_env", ""))
        if not url:
            return False
        if provider == "ntfy":
            _post(url, message.encode("utf-8"), {"Title": title.encode("ascii", "replace").decode()})
        elif provider == "slack":
            _post(url, json.dumps({"text": text}).encode(), {"Content-Type": "application/json"})
        elif provider == "discord":
            _post(url, json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
        else:
            return False
        return True
    except Exception as exc:                      # a broken notification must never break the pipeline
        print(f"[WARNING] notification failed ({type(exc).__name__})")
        return False

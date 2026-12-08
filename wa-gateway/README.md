# yourbot WhatsApp Web gateway

Local bridge that links a business's WhatsApp (WhatsApp Web → Linked devices)
to a yourbot app. One Baileys socket per app; each inbound message is forwarded
to that app's normal RAG webhook and the answer is sent back on WhatsApp.

The console never talks to this process directly. The FastAPI app proxies
`/apps/{id}/whatsapp/*` here with `WA_GATEWAY_TOKEN`, and this process listens
on loopback only (`127.0.0.1:8010` by default).

## How it works

```
WhatsApp phone ──scan QR──▶ Baileys socket (this service)
                                │  message text + sender
                                ▼
              http://127.0.0.1:8000/webhooks/{app_id}/{token}
                                │  same RAG pipeline as the API/webhook
                                ▼
                        reply sent back on WhatsApp
```

- The RAG reply uses the app's documents, prompt, cache, memory and limits.
- Conversation threads are isolated per sender (`wa:<sender>`).
- Only direct chats are answered by default. Set `WA_GATEWAY_GROUPS=true` to
  answer group chats too.
- Opening the console's WhatsApp tab starts the session and renders the QR
  immediately; there is no separate connect button. Each code stays valid for
  `WA_GATEWAY_QR_TIMEOUT_MS`, and an expired code is refreshed only while the
  dialog is open.
- A linked session survives gateway restarts (credentials are stored under
  `data/sessions/<app-id>/`). Unscanned QR attempts are not persisted.
- The console's "Disconnect" unlinks the device and deletes its credentials.
- `npm install` runs `scripts/patch-baileys.mjs`. It backports a one-line
  upstream fix that lets an unpaired companion ACK pairing notifications;
  without it WhatsApp can reject the scan with "check your internet connection".

## Setup

```bash
cd /home/ubuntu/RAG/wa-gateway
npm install
cp .env.example .env        # then set a long random WA_GATEWAY_TOKEN
sudo systemctl enable --now rag-wa-gateway.service
```

`.env` variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `WA_GATEWAY_PORT` | `8010` | Loopback port |
| `WA_GATEWAY_HOST` | `127.0.0.1` | Never expose this publicly |
| `WA_GATEWAY_TOKEN` | required | Shared secret checked on every request |
| `WA_GATEWAY_DATA_DIR` | `./data` | Session credentials + `sessions.json` |
| `WA_GATEWAY_GROUPS` | `false` | Answer group chats too |
| `WA_GATEWAY_QR_TIMEOUT_MS` | `60000` | How long one pairing QR stays valid |
| `WA_GATEWAY_WEBHOOK_TIMEOUT_MS` | `90000` | Max wait for a RAG answer |

The RAG API needs the same token in its `.env`:

```
WA_GATEWAY_URL=http://127.0.0.1:8010
WA_GATEWAY_TOKEN=<same token>
WA_WEBHOOK_BASE_URL=http://127.0.0.1:8000
```

## Notes

- This is an unofficial WhatsApp Web client (Baileys). It links as a device to
  the customer's WhatsApp/Business account, so the account can still be used on
  the phone. Use it only for numbers the business controls.
- WhatsApp may unlink a device at any time; the console then shows
  "Device unlinked" and the business can scan a new QR.
- Never expose port 8010 through nginx or the firewall.

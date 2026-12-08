/**
 * WhatsApp Web gateway for yourbot.
 *
 * One Baileys socket per app. The console asks the RAG API to start a session;
 * the RAG API proxies here with a shared secret. When a customer scans the QR
 * with WhatsApp (Linked devices), every inbound text message is forwarded to
 * that app's RAG webhook and the answer is sent back on WhatsApp.
 *
 * This process only listens on loopback and is never exposed by nginx.
 */

import http from "node:http";
import path from "node:path";
import fs from "node:fs";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

import makeWASocket, {
  Browsers,
  DisconnectReason,
  fetchLatestBaileysVersion,
  isJidGroup,
  useMultiFileAuthState,
} from "@whiskeysockets/baileys";
import pino from "pino";
import QRCode from "qrcode";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PORT = Number(process.env.WA_GATEWAY_PORT || 8010);
const HOST = process.env.WA_GATEWAY_HOST || "127.0.0.1";
const TOKEN = process.env.WA_GATEWAY_TOKEN || "";
const DATA_DIR = process.env.WA_GATEWAY_DATA_DIR || path.join(__dirname, "data");
const SESSIONS_DIR = path.join(DATA_DIR, "sessions");
const STATE_FILE = path.join(DATA_DIR, "sessions.json");
const ANSWER_GROUPS = process.env.WA_GATEWAY_GROUPS === "true";
const WEBHOOK_TIMEOUT_MS = Number(process.env.WA_GATEWAY_WEBHOOK_TIMEOUT_MS || 90000);
// How long one QR stays on screen. Baileys defaults to 60s for the first code
// and only 20s after that, which can rotate the code while WhatsApp is still
// linking the device. Keep every code valid for the longer window.
const QR_TIMEOUT_MS = Number(process.env.WA_GATEWAY_QR_TIMEOUT_MS || 60000);
const MAX_SEEN = 2000;

if (!TOKEN) {
  console.error("WA_GATEWAY_TOKEN is required — refusing to start without it.");
  process.exit(1);
}

// WhatsApp credentials are secrets: keep every file/dir created by this
// process owner-only (0600 files / 0700 dirs).
process.umask(0o077);
fs.mkdirSync(DATA_DIR, { recursive: true, mode: 0o700 });
fs.mkdirSync(SESSIONS_DIR, { recursive: true, mode: 0o700 });
try {
  fs.chmodSync(DATA_DIR, 0o700);
  fs.chmodSync(SESSIONS_DIR, 0o700);
} catch {}

const log = (...args) => console.log(new Date().toISOString(), ...args);
const logger = pino({ level: process.env.WA_GATEWAY_LOG_LEVEL || "warn" });

/** appId -> session object */
const sessions = new Map();
/** appId -> { webhookUrl, connectedAt, phone } persisted across restarts */
let persisted = loadPersisted();
/** message ids we have already answered (guards reconnect duplicates) */
const seen = new Map();

function loadPersisted() {
  try {
    const raw = fs.readFileSync(STATE_FILE, "utf8");
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function savePersisted() {
  const tmp = STATE_FILE + ".tmp";
  try {
    fs.writeFileSync(tmp, JSON.stringify(persisted, null, 2), { mode: 0o600 });
    fs.renameSync(tmp, STATE_FILE);
  } catch (e) {
    log("Could not save sessions.json:", e.message);
  }
}

function rememberMessage(id) {
  if (!id) return false;
  if (seen.has(id)) return true;
  seen.set(id, Date.now());
  if (seen.size > MAX_SEEN) {
    const cutoff = Date.now() - 10 * 60 * 1000;
    for (const [k, t] of seen) {
      if (t < cutoff) seen.delete(k);
      if (seen.size <= MAX_SEEN / 2) break;
    }
  }
  return false;
}

function publicStatus(session) {
  if (!session) return { status: "not_connected", qr: null, phone: null };
  return {
    status: session.status,
    qr: session.status === "qr" ? session.qr : null,
    phone: session.phone || null,
    connected_at: session.connectedAt || null,
    error: session.error || null,
  };
}

function extractText(message) {
  if (!message || typeof message !== "object") return "";
  // Unwrap disappearing / view-once wrappers.
  const wrapped =
    message.ephemeralMessage?.message ||
    message.viewOnceMessage?.message ||
    message.viewOnceMessageV2?.message ||
    message.documentWithCaptionMessage?.message;
  if (wrapped) return extractText(wrapped);

  const text =
    message.conversation ||
    message.extendedTextMessage?.text ||
    message.imageMessage?.caption ||
    message.videoMessage?.caption ||
    message.documentMessage?.caption ||
    message.buttonsResponseMessage?.selectedDisplayText ||
    message.templateButtonReplyMessage?.selectedDisplayText ||
    message.listResponseMessage?.title ||
    message.listResponseMessage?.singleSelectReply?.selectedRowId ||
    message.pollCreationMessage?.name ||
    "";
  return typeof text === "string" ? text.trim() : "";
}

function normalizeWebhookUrl(raw) {
  if (typeof raw !== "string") return "";
  try {
    const u = new URL(raw);
    if (u.protocol !== "http:" && u.protocol !== "https:") return "";
    return u.toString();
  } catch {
    return "";
  }
}

async function askRag(session, text, sender) {
  const url = session.webhookUrl;
  if (!url) throw new Error("No webhook URL configured for this session");
  const body = JSON.stringify({
    message: text,
    session_id: "wa:" + sender.replace(/[^A-Za-z0-9._:\-+]/g, "").slice(0, 120),
  });
  let lastErr;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        signal: AbortSignal.timeout(WEBHOOK_TIMEOUT_MS),
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => "");
        throw new Error(`RAG webhook ${res.status}: ${detail.slice(0, 200)}`);
      }
      const data = await res.json();
      const reply = typeof data?.reply === "string" ? data.reply.trim() : "";
      if (!reply) throw new Error("RAG webhook returned an empty reply");
      return reply;
    } catch (e) {
      lastErr = e;
      if (attempt === 0) await new Promise((r) => setTimeout(r, 700));
    }
  }
  throw lastErr;
}

class WhatsAppSession {
  constructor(appId, webhookUrl) {
    this.appId = appId;
    this.webhookUrl = webhookUrl;
    this.status = "starting";
    this.qr = null;
    this.phone = null;
    this.connectedAt = null;
    this.error = null;
    this.sock = null;
    this.closedByUs = false;
    this.reconnectTimer = null;
    this.reconnectDelay = 1000;
    this.starting = false;
    this.queues = new Map();
  }

  async start() {
    if (this.starting) return;
    if (this.sock && ["starting", "qr", "connecting", "connected"].includes(this.status)) return;
    this.starting = true;
    this.closedByUs = false;
    this.error = null;
    this.status = "starting";
    this.qr = null;
    this._clearReconnect();
    // Drop a half-dead socket (e.g. after an error) before creating a new one.
    if (this.sock) {
      try { this.sock.end(undefined); } catch {}
      this.sock = null;
    }

    try {
      const authDir = path.join(SESSIONS_DIR, this.appId);
      fs.mkdirSync(authDir, { recursive: true, mode: 0o700 });
      const { state, saveCreds } = await useMultiFileAuthState(authDir);
      let version;
      try {
        ({ version } = await fetchLatestBaileysVersion());
      } catch (e) {
        log(`[${this.appId}] could not fetch WA version, using default:`, e.message);
      }

      log(`[${this.appId}] using WhatsApp Web ${version.join(".")}`);
      const sock = makeWASocket({
        version,
        auth: state,
        logger,
        printQRInTerminal: false,
        // A plain Chrome-on-macOS fingerprint is what WhatsApp Web itself
        // presents. Unusual names like "YourBot" can trip pairing checks.
        browser: Browsers.macOS("Chrome"),
        qrTimeout: QR_TIMEOUT_MS,
        markOnlineOnConnect: false,
        syncFullHistory: false,
        generateHighQualityLinkPreview: false,
      });
      this.sock = sock;

      sock.ev.on("creds.update", saveCreds);

      sock.ev.on("connection.update", async (update) => {
        const { connection, lastDisconnect, qr } = update;

        if (qr) {
          try {
            this.qr = await QRCode.toDataURL(qr, {
              errorCorrectionLevel: "M",
              margin: 1,
              width: 320,
              color: { dark: "#111827", light: "#ffffff" },
            });
            this.status = "qr";
            this.error = null;
            log(`[${this.appId}] QR ready — waiting for scan`);
          } catch (e) {
            this.error = "Could not render QR: " + e.message;
            this.status = "error";
          }
        }

        if (connection === "open") {
          this.status = "connected";
          this.qr = null;
          this.error = null;
          this.connectedAt = new Date().toISOString();
          this.reconnectDelay = 1000;
          const id = sock.user?.id || "";
          this.phone = id ? id.split(":")[0].split("@")[0] : null;
          log(`[${this.appId}] connected as ${this.phone || "unknown"}`);
          persisted[this.appId] = {
            webhookUrl: this.webhookUrl,
            connectedAt: this.connectedAt,
            phone: this.phone,
          };
          savePersisted();
        }

        if (connection === "close") {
          const code = lastDisconnect?.error?.output?.statusCode;
          const reason = lastDisconnect?.error?.message || "Connection closed";
          const loggedOut = code === DisconnectReason.loggedOut;
          this.qr = null;
          this.connectedAt = null;
          this.phone = null;
          this.sock = null;

          log(`[${this.appId}] connection closed (${code || "?"}): ${reason}`);

          if (loggedOut) {
            this.status = "logged_out";
            this.error = "WhatsApp unlinked this device. Open WhatsApp again to scan a new QR.";
            this._wipeAuth();
          } else if (this.closedByUs) {
            this.status = "not_connected";
          } else if (code === DisconnectReason.connectionReplaced) {
            // Another WhatsApp Web session took over. Reconnecting would fight it.
            this.status = "error";
            this.error = "Another WhatsApp Web client replaced this session. Open WhatsApp again to reconnect.";
          } else if (code === DisconnectReason.restartRequired) {
            // Normal right after a successful scan: reconnect immediately.
            this.status = "connecting";
            this.error = null;
            this.reconnectDelay = 500;
            this._scheduleReconnect();
          } else if (code === DisconnectReason.timedOut) {
            // The server ran out of QR refs. Stop here: the open console asks
            // for a fresh code, so a closed dialog never generates QRs forever.
            this.status = "expired";
            this.error = "The QR expired. Reopen the WhatsApp tab for a fresh code.";
          } else {
            this.status = "disconnected";
            this.error = reason;
            this._scheduleReconnect();
          }
        }
      });

      sock.ev.on("messages.upsert", (event) => {
        this._onMessages(event).catch((e) =>
          log(`[${this.appId}] message handler error:`, e.message)
        );
      });
    } catch (e) {
      this.status = "error";
      this.error = e.message;
      log(`[${this.appId}] start failed:`, e.stack || e.message);
      this._scheduleReconnect();
    } finally {
      this.starting = false;
    }
  }

  async _onMessages({ messages, type }) {
    if (type !== "notify" || !Array.isArray(messages)) return;
    for (const msg of messages) {
      try {
        if (!msg?.message || msg.key?.fromMe) continue;
        const jid = msg.key?.remoteJid || "";
        if (!jid || jid === "status@broadcast") continue;
        if (!jid.endsWith("@s.whatsapp.net") && !jid.endsWith("@lid")) {
          if (!ANSWER_GROUPS || !isJidGroup(jid)) continue;
        }
        if (rememberMessage(msg.key?.id)) continue;

        const text = extractText(msg.message);
        if (!text) continue;

        const sender = msg.key?.participant || jid;
        log(`[${this.appId}] message from ${sender}: ${text.slice(0, 80)}`);

        // One question at a time per chat: if a customer sends three messages
        // quickly, answers come back in the same order.
        this._enqueue(jid, () =>
          this._answer(msg, jid, text, sender).catch((e) =>
            log(`[${this.appId}] answer error:`, e.message)
          )
        );
      } catch (e) {
        log(`[${this.appId}] message error:`, e.message);
      }
    }
  }

  _enqueue(jid, task) {
    const prev = this.queues.get(jid) || Promise.resolve();
    const next = prev.then(task, task);
    this.queues.set(jid, next);
    next.finally(() => {
      if (this.queues.get(jid) === next) this.queues.delete(jid);
    });
  }

  async _answer(msg, jid, text, sender) {
    // Best-effort read receipt + typing indicator. Failures never block.
    this.sock?.readMessages([msg.key]).catch(() => {});
    this.sock?.sendPresenceUpdate("composing", jid).catch(() => {});

    let reply;
    try {
      reply = await askRag(this, text, sender);
    } catch (e) {
      log(`[${this.appId}] RAG failed:`, e.message);
      reply =
        "Sorry — I couldn't reach the assistant just now. Please try again in a moment.";
    }

    try {
      await this.sock?.sendMessage(jid, { text: reply }, { quoted: msg });
    } catch (quotedErr) {
      // Quoting can fail for older messages — still deliver the answer.
      await this.sock
        ?.sendMessage(jid, { text: reply })
        .catch((e) => log(`[${this.appId}] send failed:`, e.message));
    }
    this.sock?.sendPresenceUpdate("paused", jid).catch(() => {});
  }

  _scheduleReconnect() {
    this._clearReconnect();
    const delay = Math.min(this.reconnectDelay, 30000);
    this.reconnectDelay = Math.min(this.reconnectDelay * 2, 30000);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.closedByUs) this.start().catch(() => {});
    }, delay);
  }

  _clearReconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  _wipeAuth() {
    const dir = path.join(SESSIONS_DIR, this.appId);
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch (e) {
      log(`[${this.appId}] could not remove auth dir:`, e.message);
    }
    delete persisted[this.appId];
    savePersisted();
  }

  async logout() {
    this.closedByUs = true;
    this._clearReconnect();
    const sock = this.sock;
    this.sock = null;
    this.status = "not_connected";
    this.qr = null;
    this.phone = null;
    this.connectedAt = null;
    try {
      await sock?.logout();
    } catch (e) {
      log(`[${this.appId}] logout call failed:`, e.message);
    }
    try {
      sock?.end(undefined);
    } catch {}
    this._wipeAuth();
    return publicStatus(this);
  }

  async stop() {
    this.closedByUs = true;
    this._clearReconnect();
    try {
      this.sock?.end(undefined);
    } catch {}
    this.sock = null;
    this.status = "not_connected";
    this.qr = null;
  }
}

function getSession(appId, webhookUrl) {
  let session = sessions.get(appId);
  if (!session) {
    session = new WhatsAppSession(appId, webhookUrl);
    sessions.set(appId, session);
  } else if (webhookUrl) {
    session.webhookUrl = webhookUrl;
  }
  return session;
}

/* ------------------------------- HTTP API ------------------------------- */

function json(res, code, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(code, {
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
  });
  res.end(body);
}

function tokenOk(req) {
  const supplied = req.headers["x-gateway-token"] || "";
  const a = Buffer.from(String(supplied));
  const b = Buffer.from(TOKEN);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.on("data", (chunk) => {
      raw += chunk;
      if (raw.length > 1024 * 1024) {
        reject(new Error("Body too large"));
        req.destroy();
      }
    });
    req.on("end", () => {
      if (!raw) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch {
        reject(new Error("Invalid JSON"));
      }
    });
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || "/", "http://localhost");
    const parts = url.pathname.split("/").filter(Boolean);

    if (req.method === "GET" && url.pathname === "/health") {
      return json(res, 200, { ok: true, uptime: process.uptime(), sessions: sessions.size });
    }

    if (!tokenOk(req)) return json(res, 401, { detail: "Unauthorized" });

    // /sessions/:appId/start|status|logout
    if (parts[0] === "sessions" && parts[1]) {
      const appId = decodeURIComponent(parts[1]);
      const action = parts[2] || "";

      if (req.method === "POST" && action === "start") {
        const body = await readJson(req);
        const webhookUrl = normalizeWebhookUrl(body.webhook_url);
        if (!webhookUrl) return json(res, 400, { detail: "A valid webhook_url is required" });
        const session = getSession(appId, webhookUrl);
        // Only a successfully linked device is persisted/resumed across
        // restarts. An unscanned pairing attempt stays in memory; if this
        // process restarts, the console can simply ask for a fresh QR.
        if (persisted[appId]) {
          persisted[appId].webhookUrl = webhookUrl;
          savePersisted();
        }
        session.start().catch(() => {});
        return json(res, 200, publicStatus(session));
      }

      if (req.method === "GET" && action === "status") {
        return json(res, 200, publicStatus(sessions.get(appId)));
      }

      if (req.method === "POST" && action === "webhook") {
        const body = await readJson(req);
        const webhookUrl = normalizeWebhookUrl(body.webhook_url);
        if (!webhookUrl) return json(res, 400, { detail: "A valid webhook_url is required" });
        const session = sessions.get(appId);
        if (session) session.webhookUrl = webhookUrl;
        if (persisted[appId]) {
          persisted[appId].webhookUrl = webhookUrl;
          savePersisted();
        }
        return json(res, 200, session ? publicStatus(session) : { status: "not_connected", qr: null, phone: null });
      }

      if (req.method === "POST" && action === "logout") {
        const session = sessions.get(appId);
        if (!session) {
          delete persisted[appId];
          savePersisted();
          return json(res, 200, { status: "not_connected", qr: null, phone: null });
        }
        const out = await session.logout();
        sessions.delete(appId);
        return json(res, 200, out);
      }

      return json(res, 404, { detail: "Unknown session action" });
    }

    return json(res, 404, { detail: "Not found" });
  } catch (e) {
    log("HTTP error:", e.stack || e.message);
    if (!res.headersSent) json(res, 500, { detail: e.message || "Gateway error" });
  }
});

server.listen(PORT, HOST, () => {
  log(`WhatsApp gateway listening on http://${HOST}:${PORT}`);
  // Resume sessions that were connected before a restart. If the credentials
  // are still valid the socket reconnects silently; if not, a fresh QR appears.
  for (const [appId, info] of Object.entries(persisted)) {
    if (!info?.webhookUrl) continue;
    if (!fs.existsSync(path.join(SESSIONS_DIR, appId, "creds.json"))) continue;
    const session = getSession(appId, info.webhookUrl);
    setTimeout(() => session.start().catch(() => {}), 500);
  }
});

async function shutdown(signal) {
  log(`Received ${signal}, shutting down`);
  server.close();
  await Promise.allSettled([...sessions.values()].map((s) => s.stop()));
  process.exit(0);
}
process.on("SIGTERM", () => shutdown("SIGTERM"));
process.on("SIGINT", () => shutdown("SIGINT"));
process.on("unhandledRejection", (e) => log("Unhandled rejection:", e?.stack || e));

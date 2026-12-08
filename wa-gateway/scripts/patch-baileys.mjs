/**
 * Baileys 7.1.1 builds every ACK with creds.me.id. During QR pairing the
 * companion has no creds.me yet, so WhatsApp's companion_reg_refresh
 * notification cannot be ACKed and the phone shows "check your internet
 * connection and try again".
 *
 * Upstream already ACKs unpaired companions with an optional id. This tiny
 * postinstall patch backports that one line until the fix is in a release.
 * It is idempotent and does nothing once the upstream build contains it.
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);

const entry = require.resolve("@whiskeysockets/baileys");
const file = path.join(path.dirname(entry), "Socket", "messages-recv.js");
const before = "const stanza = buildAckStanza(node, errorCode, authState.creds.me.id);";
const after = "const stanza = buildAckStanza(node, errorCode, authState.creds.me?.id);";

try {
  const source = fs.readFileSync(file, "utf8");
  if (source.includes(after)) {
    console.log("[patch-baileys] pairing ACK patch already present");
  } else if (source.includes(before)) {
    fs.writeFileSync(file, source.replace(before, after));
    console.log("[patch-baileys] applied pairing ACK patch");
  } else {
    console.warn("[patch-baileys] expected ACK line not found; skipping");
  }
} catch (error) {
  console.warn("[patch-baileys] could not patch Baileys:", error.message);
}

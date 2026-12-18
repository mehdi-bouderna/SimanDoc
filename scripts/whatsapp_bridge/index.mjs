/**
 * =============================================================================
 * SIMANDOC / MaintiDoc — Passerelle WhatsApp QR (Bridge Baileys Node.js ESM)
 * =============================================================================
 * Statut du fichier : Interface active (micro-service pont WhatsApp multi-device
 *                     connecté au bot Python `scripts/whatsapp_bot.py`).
 *
 * Rôle dans l'architecture globale (Étape 5 — Déploiement Multi-Canaux) :
 *   Ce micro-service Node.js implémente un client WhatsApp Web multi-device via
 *   la bibliothèque `@whiskeysockets/baileys`. Il permet de relier un numéro
 *   WhatsApp réel par simple scan d'un QR code (sans API Meta Business payante
 *   ni exposition HTTPS publique) et d'assurer un relais bidirectionnel HTTP :
 *   - Entrant (WhatsApp -> Python) : télécharge les images/vocaux avec retry,
 *     les encode en Base64 et les pousse sur `POST /bridge/inbound` de `whatsapp_bot.py`.
 *   - Sortant (Python -> WhatsApp) : expose `POST /send` pour transmettre textes,
 *     aperçus PNG de citations et notes vocales OGG Opus PTT (`ptt: true`).
 *   - Administration locale : sert une interface web d'appairage QR sur `GET /`,
 *     une sonde `GET /health` et une réinitialisation `POST /logout`.
 *
 * Points techniques critiques :
 *   - `dns.setDefaultResultOrder("ipv4first")` : contourne les timeouts IPv6
 *     fréquents dans les conteneurs Docker lors du téléchargement de médias CDN WhatsApp.
 *   - `downloadMediaWithRetry` : 3 tentatives avec backoff linéaire et demande de
 *     ré-upload (`reuploadRequest`) auprès des serveurs WhatsApp.
 *   - Protection anti-boucle : mémorise les 500 derniers IDs envoyés (`sentIds`)
 *     et autorise explicitement « Message à vous-même » (`isSelfChat`) sans
 *     retraiter les réponses générées par le bot.
 *
 * Dépendances principales :
 *   - `@whiskeysockets/baileys` : implémentation WebSocket du protocole WhatsApp.
 *   - `qrcode` : génération du Data URL PNG affiché sur la page web d'appairage.
 *   - `pino` : logger silencieux requis par l'API Baileys.
 *   - Modules natifs Node.js : `node:dns`, `node:fs`, `node:http`, `node:path`.
 * =============================================================================
 */

// Résolution DNS native : permet de forcer l'ordre IPv4 en premier (fiabilité CDN médias dans Docker).
import dns from "node:dns";
// Accès système de fichiers pour persister/purger les clés d'appairage multi-fichiers Baileys (`WA_AUTH_DIR`).
import fs from "node:fs";
// Serveur HTTP natif léger (page QR, /health, /send, /logout) sans framework Express.
import http from "node:http";
// Manipulation sûre des chemins lors de la purge du répertoire d'authentification.
import path from "node:path";

// Correctif réseau critique : privilégie IPv4 sur IPv6 pour éviter les échecs de téléchargement média WhatsApp.
dns.setDefaultResultOrder("ipv4first");
// Logger structuré passé en mode silencieux à Baileys pour garder les logs conteneur lisibles.
import pino from "pino";
// Génération du QR code d'appairage WhatsApp sous forme de Data URL embarquée dans la page HTML.
import QRCode from "qrcode";
// Client WhatsApp Web multi-device Baileys : socket, détection de déconnexion, téléchargement média et état d'auth.
import makeWASocket, {
  Browsers,
  DisconnectReason,
  downloadMediaMessage,
  fetchLatestBaileysVersion,
  useMultiFileAuthState,
} from "@whiskeysockets/baileys";

// Paramètres d'exécution configurables via variables d'environnement (Docker Compose / local).
const PORT = Number(process.env.BRIDGE_PORT || 3000);
const AUTH_DIR = process.env.WA_AUTH_DIR || "/auth";
const BOT_INBOUND_URL = process.env.BOT_INBOUND_URL || "http://whatsapp-bot:8001/bridge/inbound";
// Plafonds alignés avec `maintidoc.security.PHOTO_BYTES` (5 Mio) et `voice.MAX_AUDIO_BYTES` (10 Mio).
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
const MAX_AUDIO_BYTES = 10 * 1024 * 1024;

// État global de la connexion WhatsApp courante (exposé sur / et /health).
let sock = null;
let connected = false;
let linkedUser = "";
let latestQr = "";
let latestQrDataUrl = "";
let lastError = "";
let connecting = false;

// Cache FIFO borné (500 IDs) des messages émis par le bridge : empêche le bot de répondre à ses propres messages.
const sentIds = new Set();
/**
 * Mémorise l'identifiant d'un message envoyé par le bridge afin de l'ignorer à la réception.
 * @param {string | undefined} id Identifiant WhatsApp (`sent.key.id`).
 */
const rememberSent = (id) => {
  if (!id) return;
  sentIds.add(id);
  if (sentIds.size > 500) {
    const first = sentIds.values().next().value;
    if (first) sentIds.delete(first);
  }
};

/**
 * Vide le répertoire d'authentification Baileys (après déconnexion forcée ou `POST /logout`)
 * afin de déclencher la génération d'un nouveau QR code vierge.
 */
const clearAuthDir = () => {
  try {
    for (const entry of fs.readdirSync(AUTH_DIR)) {
      fs.rmSync(path.join(AUTH_DIR, entry), { recursive: true, force: true });
    }
  } catch (err) {
    console.error("Failed clearing auth dir:", err.message);
  }
};

/**
 * Désencapsule jusqu'à 4 niveaux d'enveloppes WhatsApp (messages éphémères, vue unique,
 * document avec légende) pour accéder au contenu réel (`conversation`, `imageMessage`, `audioMessage`).
 * @param {object | null | undefined} message Objet `msg.message` brut Baileys.
 * @returns {object | null | undefined} Contenu interne déballé.
 */
const unwrapMessage = (message) => {
  let m = message;
  for (let i = 0; i < 4 && m; i += 1) {
    if (m.ephemeralMessage?.message) m = m.ephemeralMessage.message;
    else if (m.viewOnceMessage?.message) m = m.viewOnceMessage.message;
    else if (m.viewOnceMessageV2?.message) m = m.viewOnceMessageV2.message;
    else if (m.documentWithCaptionMessage?.message) m = m.documentWithCaptionMessage.message;
    else break;
  }
  return m;
};

/**
 * Détermine si un JID correspond à la discussion « Message à vous-même » du compte lié
 * (comparaison sur le numéro MSISDN ou l'identifiant LID WhatsApp).
 * @param {string} remoteJid JID distant (`msg.key.remoteJid`).
 * @returns {boolean} `true` si l'utilisateur s'écrit à lui-même pour tester le bot.
 */
const isSelfChat = (remoteJid) => {
  if (!remoteJid || !sock?.user) return false;
  const userBase = (sock.user.id || "").split(":")[0].split("@")[0];
  const lidBase = (sock.user.lid || "").split(":")[0].split("@")[0];
  const remoteBase = remoteJid.split(":")[0].split("@")[0];
  return Boolean(remoteBase && (remoteBase === userBase || (lidBase && remoteBase === lidBase)));
};

/**
 * Transfère un événement normalisé (texte, image ou audio Base64) au serveur Python `whatsapp_bot.py`.
 * @param {object} payload Objet JSON attendu par `POST /bridge/inbound`.
 */
async function forwardInbound(payload) {
  try {
    const res = await fetch(BOT_INBOUND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      console.error(`Bot inbound HTTP ${res.status}`);
    }
  } catch (err) {
    console.error("Failed forwarding to whatsapp-bot:", err.message);
  }
}

/**
 * Télécharge et déchiffre un média WhatsApp (image ou audio) avec jusqu'à 3 tentatives
 * et backoff linéaire (1,5 s puis 3 s), en s'appuyant sur `reuploadRequest` si le CDN
 * a expiré la clé média.
 * @param {object} msg Message complet Baileys (contient `key`).
 * @param {object} content Contenu déballé (`imageMessage` ou `audioMessage`).
 * @returns {Promise<Buffer>} Octets binaires déchiffrés du média.
 */
async function downloadMediaWithRetry(msg, content) {
  const target = { key: msg.key, message: content };
  const ctx = {
    logger: pino({ level: "silent" }),
    reuploadRequest: (m) => sock?.updateMediaMessage(m),
  };
  let lastErr;
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    try {
      return await downloadMediaMessage(target, "buffer", {}, ctx);
    } catch (err) {
      lastErr = err;
      const cause = err?.cause ? ` (${err.cause.code || err.cause.message || err.cause})` : "";
      console.error(`Media download attempt ${attempt}/3 failed: ${err.message}${cause}`);
      if (attempt < 3) {
        await new Promise((r) => setTimeout(r, 1500 * attempt));
      }
    }
  }
  throw lastErr;
}

/**
 * Filtre et normalise un message WhatsApp entrant avant de le relayer au bot Python.
 * Ignore les statuts, groupes (`@g.us`), chaînes (`@newsletter`), échos (`sentIds`) et
 * messages sortants hors discussion personnelle (`isSelfChat`).
 * @param {object} msg Événement message issu de `messages.upsert`.
 */
async function handleIncomingMessage(msg) {
  const jid = msg.key?.remoteJid || "";
  const msgId = msg.key?.id || "";
  // Sécurité & confidentialité : uniquement les discussions privées 1-à-1 (pas de groupes ni newsletters).
  if (!jid || jid === "status@broadcast" || jid.endsWith("@g.us") || jid.endsWith("@newsletter")) {
    return;
  }
  // Ignore les messages envoyés par le bridge lui-même (anti-boucle infinie).
  if (sentIds.has(msgId)) return;
  if (msg.key?.fromMe && !isSelfChat(jid)) return;

  const content = unwrapMessage(msg.message);
  if (!content) return;

  const text = (
    content.conversation ||
    content.extendedTextMessage?.text ||
    content.buttonsResponseMessage?.selectedDisplayText ||
    content.listResponseMessage?.title ||
    ""
  ).trim();

  // Cas 1 : Photo terrain (avec légende optionnelle) -> téléchargement + contrôle 5 Mio + relais Base64.
  if (content.imageMessage) {
    try {
      await sock?.sendPresenceUpdate("composing", jid).catch(() => {});
      const buf = await downloadMediaWithRetry(msg, content);
      if (!buf || buf.length > MAX_IMAGE_BYTES) {
        await sendText(jid, "⚠️ Photo trop volumineuse (5 Mio max).");
        return;
      }
      await forwardInbound({
        sender: jid,
        id: msgId,
        type: "image",
        text: (content.imageMessage.caption || "").trim(),
        media_base64: buf.toString("base64"),
        mime_type: content.imageMessage.mimetype || "image/jpeg",
      });
    } catch (err) {
      const cause = err?.cause ? ` (${err.cause.code || err.cause.message || err.cause})` : "";
      console.error(`Image download failed: ${err.message}${cause}`);
      await sendText(jid, "⚠️ Impossible de télécharger la photo depuis WhatsApp. Réessayez.").catch(() => {});
    }
    return;
  }

  // Cas 2 : Note vocale / fichier audio -> téléchargement + contrôle 10 Mio + relais pour STT Groq/Azure.
  if (content.audioMessage) {
    try {
      await sock?.sendPresenceUpdate("composing", jid).catch(() => {});
      const buf = await downloadMediaWithRetry(msg, content);
      if (!buf || buf.length > MAX_AUDIO_BYTES) {
        await sendText(jid, "⚠️ Message vocal trop volumineux (10 Mio max).");
        return;
      }
      await forwardInbound({
        sender: jid,
        id: msgId,
        type: "audio",
        text: "",
        media_base64: buf.toString("base64"),
        mime_type: content.audioMessage.mimetype || "audio/ogg",
      });
    } catch (err) {
      const cause = err?.cause ? ` (${err.cause.code || err.cause.message || err.cause})` : "";
      console.error(`Audio download failed: ${err.message}${cause}`);
      await sendText(jid, "⚠️ Impossible de télécharger le message vocal depuis WhatsApp. Réessayez.").catch(() => {});
    }
    return;
  }

  if (text) {
    await sock?.sendPresenceUpdate("composing", jid).catch(() => {});
    await forwardInbound({
      sender: jid,
      id: msgId,
      type: "text",
      text,
    });
  }
}

/**
 * Envoie un message texte sur WhatsApp et réinitialise l'indicateur de saisie (`paused`).
 * @param {string} to JID destinataire WhatsApp.
 * @param {string} text Corps du message.
 */
async function sendText(to, text) {
  if (!sock || !connected) throw new Error("WhatsApp bridge not connected");
  const sent = await sock.sendMessage(to, { text });
  rememberSent(sent?.key?.id);
  await sock.sendPresenceUpdate("paused", to).catch(() => {});
}

/**
 * Envoie une image PNG (aperçu de citation) encodée en Base64 avec légende optionnelle.
 * @param {string} to JID destinataire WhatsApp.
 * @param {string} imageBase64 Octets PNG encodés en Base64.
 * @param {string} [caption=""] Légende de l'image.
 */
async function sendImage(to, imageBase64, caption = "") {
  if (!sock || !connected) throw new Error("WhatsApp bridge not connected");
  const buffer = Buffer.from(imageBase64, "base64");
  const sent = await sock.sendMessage(to, {
    image: buffer,
    mimetype: "image/png",
    caption,
  });
  rememberSent(sent?.key?.id);
  await sock.sendPresenceUpdate("paused", to).catch(() => {});
}

/**
 * Envoie une synthèse vocale Azure TTS (OGG Opus) comme note vocale native Push-To-Talk (`ptt: true`).
 * @param {string} to JID destinataire WhatsApp.
 * @param {string} audioBase64 Octets OGG Opus encodés en Base64.
 * @param {boolean} [ptt=true] Active le rendu bulle vocale WhatsApp avec forme d'onde.
 */
async function sendAudio(to, audioBase64, ptt = true) {
  if (!sock || !connected) throw new Error("WhatsApp bridge not connected");
  const buffer = Buffer.from(audioBase64, "base64");
  await sock.sendPresenceUpdate("recording", to).catch(() => {});
  const sent = await sock.sendMessage(to, {
    audio: buffer,
    mimetype: "audio/ogg; codecs=opus",
    ptt: Boolean(ptt),
  });
  rememberSent(sent?.key?.id);
  await sock.sendPresenceUpdate("paused", to).catch(() => {});
}

/**
 * Initialise et maintient la session WebSocket WhatsApp Baileys avec reconnexion automatique.
 * Persiste les clés cryptographiques Signal dans `AUTH_DIR` (`useMultiFileAuthState`) et
 * génère un nouveau QR code si le téléphone a révoqué l'appareil (`DisconnectReason.loggedOut`).
 */
async function startWhatsApp() {
  if (connecting) return;
  connecting = true;
  try {
    fs.mkdirSync(AUTH_DIR, { recursive: true });
    const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);
    let version;
    try {
      const latest = await fetchLatestBaileysVersion();
      version = latest.version;
    } catch {
      version = undefined;
    }

    sock = makeWASocket({
      auth: state,
      ...(version ? { version } : {}),
      browser: Browsers.ubuntu("SIMANDOC"),
      logger: pino({ level: "silent" }),
      syncFullHistory: false,
      markOnlineOnConnect: false,
    });

    sock.ev.on("creds.update", saveCreds);

    sock.ev.on("connection.update", async (update) => {
      const { connection, lastDisconnect, qr } = update;
      if (qr) {
        latestQr = qr;
        connected = false;
        lastError = "";
        latestQrDataUrl = await QRCode.toDataURL(qr, { width: 320, margin: 2 });
        console.log("SIMANDOC WhatsApp QR ready — open http://localhost:8002 to scan");
      }
      if (connection === "open") {
        connected = true;
        latestQr = "";
        latestQrDataUrl = "";
        lastError = "";
        linkedUser = (sock.user?.id || "").split(":")[0] || "connected";
        console.log(`SIMANDOC WhatsApp connected (${linkedUser})`);
      }
      if (connection === "close") {
        connected = false;
        const code = lastDisconnect?.error?.output?.statusCode;
        lastError = lastDisconnect?.error?.message || `code ${code || "unknown"}`;
        console.log(`WhatsApp connection closed (${lastError})`);
        connecting = false;
        if (code === DisconnectReason.loggedOut) {
          console.log("WhatsApp logged out — clearing session for fresh QR");
          clearAuthDir();
        }
        setTimeout(() => startWhatsApp(), 3000);
      }
    });

    sock.ev.on("messages.upsert", async ({ messages, type }) => {
      if (type !== "notify") return;
      for (const msg of messages || []) {
        handleIncomingMessage(msg).catch((err) => {
          console.error("Message handler error:", err.message);
        });
      }
    });
  } catch (err) {
    lastError = err.message;
    console.error("Failed starting WhatsApp bridge:", err.message);
    connecting = false;
    setTimeout(() => startWhatsApp(), 5000);
  }
}

/**
 * Lit et parse le corps JSON d'une requête HTTP entrante avec limite maximale (16 Mio par défaut).
 * @param {http.IncomingMessage} req Requête HTTP Node.js.
 * @param {number} [limit=16777216] Taille maximale autorisée en octets.
 * @returns {Promise<object>} Objet JSON parsé.
 */
function readJsonBody(req, limit = 16 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > limit) {
        reject(new Error("Payload too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf-8") || "{}"));
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

/**
 * Génère la page HTML d'administration locale affichant le QR code d'appairage
 * (auto-rafraîchi toutes les 4 s) ou l'état connecté avec bouton de déconnexion.
 * @returns {string} Document HTML complet UTF-8.
 */
function renderHtml() {
  const refresh = connected ? "" : '<meta http-equiv="refresh" content="4">';
  let body;
  if (connected) {
    body = `
      <div class="badge ok">✅ Connecté</div>
      <p>Compte WhatsApp lié : <strong>${linkedUser}</strong></p>
      <p>Envoyez <code>/help</code> ou <code>/login &lt;code&gt;</code> à ce numéro depuis un autre WhatsApp (ou dans "Message à vous-même").</p>
      <form method="POST" action="/logout"><button type="submit">Déconnecter / Nouveau QR</button></form>
    `;
  } else if (latestQrDataUrl) {
    body = `
      <div class="badge wait">📱 En attente du scan QR</div>
      <img src="${latestQrDataUrl}" alt="QR Code WhatsApp SIMANDOC" />
      <ol>
        <li>Ouvrez <strong>WhatsApp</strong> sur votre 2e téléphone</li>
        <li>Menu ⋮ → <strong>Appareils connectés</strong> → <strong>Connecter un appareil</strong></li>
        <li>Scannez ce QR code (actualisation auto toutes les 4 s)</li>
      </ol>
    `;
  } else {
    body = `
      <div class="badge wait">⏳ Connexion à WhatsApp...</div>
      <p>Génération du QR code en cours...${lastError ? `<br><small>${lastError}</small>` : ""}</p>
    `;
  }
  return `<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  ${refresh}
  <title>SIMANDOC · Connexion WhatsApp</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0b141a; color: #e9edef; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }
    .card { background: #111b21; border: 1px solid #222e35; border-radius: 16px; padding: 28px 32px; max-width: 420px; text-align: center; box-shadow: 0 12px 32px rgba(0,0,0,.4); }
    h1 { margin: 0 0 14px; font-size: 22px; color: #25d366; }
    .badge { display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 600; margin-bottom: 16px; }
    .ok { background: #103529; color: #25d366; }
    .wait { background: #2a2410; color: #f5c542; }
    img { background: #fff; padding: 10px; border-radius: 12px; margin: 8px 0 16px; width: 280px; height: 280px; }
    ol { text-align: left; line-height: 1.6; padding-left: 20px; color: #aebac1; }
    code { background: #202c33; padding: 2px 6px; border-radius: 4px; color: #25d366; }
    button { margin-top: 14px; background: #ef4444; color: #fff; border: 0; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; }
  </style>
</head>
<body>
  <div class="card">
    <h1>🤖 SIMANDOC · WhatsApp</h1>
    ${body}
  </div>
</body>
</html>`;
}

// Serveur HTTP interne du bridge : page QR (`GET /`), santé (`GET /health`),
// réinitialisation de session (`POST /logout`) et passerelle d'envoi (`POST /send`).
const server = http.createServer(async (req, res) => {
  const url = (req.url || "/").split("?")[0];
  if (req.method === "GET" && url === "/") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(renderHtml());
    return;
  }
  if (req.method === "GET" && url === "/health") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok", connected, qr_ready: Boolean(latestQr) }));
    return;
  }
  if (req.method === "POST" && url === "/logout") {
    try {
      await sock?.logout();
    } catch {
      // Ignore logout errors if already closed
    }
    connected = false;
    linkedUser = "";
    latestQr = "";
    latestQrDataUrl = "";
    clearAuthDir();
    connecting = false;
    setTimeout(() => startWhatsApp(), 1000);
    res.writeHead(303, { Location: "/" });
    res.end();
    return;
  }
  if (req.method === "POST" && url === "/send") {
    try {
      const data = await readJsonBody(req);
      if (!data.to) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "missing_to" }));
        return;
      }
      if (data.audio_base64) {
        await sendAudio(data.to, data.audio_base64, data.ptt !== false);
      } else if (data.image_base64) {
        await sendImage(data.to, data.image_base64, data.caption || "");
      } else if (data.text) {
        await sendText(data.to, String(data.text));
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "sent" }));
    } catch (err) {
      console.error("Bridge /send error:", err.message);
      res.writeHead(502, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: err.message }));
    }
    return;
  }
  res.writeHead(404, { "Content-Type": "application/json" });
  res.end(JSON.stringify({ error: "not_found" }));
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`SIMANDOC WhatsApp QR bridge listening on :${PORT}`);
  startWhatsApp();
});

/**
 * @file components/VideoCallModal.tsx
 * @description Modale d'appel audio/vidéo temps réel full-duplex connectée à `gemini-4-live` via WebSocket.
 *
 * Position dans l'architecture :
 * - Représente l'interface multimodale temps réel de SIMANDOC (Étape 7) : établit un tunnel WebSocket
 *   authentifié (`ws(s)://<host>/api/live?sid=...&voice=...`) vers `scripts/web_api.py`, qui relaie
 *   la session bidirectionnelle vers `scripts/live_call.py` (modèle Gemini 4 Live + outils RAG/MCP).
 * - Couple un pipeline audio Web Audio API temps réel, un flux caméra/partage d'écran 1 FPS, un avatar 3D
 *   Three.js synchronisé sur la voix (`Avatar3D`), une transcription en direct avec citations cliquables
 *   (`EvidenceModal`) et une validation humaine HITL pour les tickets créés à la voix.
 *
 * Composant parent : `App.tsx` (ouvert via le bouton « Appel vidéo » ou le paramètre URL `?call=1`).
 * Composant enfant : `Avatar3D` (`components/Avatar3D.tsx`).
 *
 * Dépendances :
 * - `lucide-react` : icônes de contrôle d'appel (micro, caméra avant/arrière, écran, raccrocher, upload GLB).
 * - `react` (`useEffect`, `useRef`, `useState`, `ChangeEvent`) : gestion du cycle de vie WebSocket/audio/vidéo.
 * - API Web natives : `WebSocket`, `AudioContext`, `AnalyserNode`, `ScriptProcessorNode`, `MediaDevices`
 *   (`getUserMedia`, `getDisplayMedia`), `HTMLCanvasElement.toDataURL`.
 *
 * Principales fonctionnalités techniques :
 * - Capture microphone rééchantillonnée en PCM 16-bit mono 16 kHz (`downsampleTo16kPcm`) avec encodage base64 par blocs.
 * - Réception et lecture fluide PCM 16-bit mono 24 kHz (`base64Pcm24kToFloat32`) avec file ordonnancée + jitter buffer
 *   adaptatif (120 ms mobile / 45 ms desktop) et annulation instantanée sur barge-in (`type === "interrupted"`).
 * - Anti-écho logiciel (echo gate) spécifique au haut-parleur mobile lorsque l'avatar parle (`rms < 0.065`).
 * - Mesure RMS temps réel sur `AnalyserNode` injectée dans `audioLevelRef` pour le lip-sync 3D sans re-render React.
 * - Capture vidéo caméra (avant/arrière) ou écran échantillonnée à 1 FPS en JPEG qualité 0.55 (`type: "video"`).
 * - Gestion vocale et visuelle HITL : lorsqu'un ticket est proposé (`ticket_draft`), une carte Approuver/Refuser
 *   s'affiche (flottante ou dans le tiroir) et envoie `{"type": "ticket_decision", "approved": ...}`.
 *
 * Moment d'intervention : dès que l'utilisateur clique sur « Appel vidéo » pour un diagnostic mains-libres sur le terrain.
 */

// Icônes de contrôle téléphonique, audio, vidéo, partage d'écran, sources et import d'avatar 3D
import {
  FileText,
  MessageSquare,
  Mic,
  MicOff,
  MonitorUp,
  PhoneOff,
  SwitchCamera,
  Upload,
  Video,
  VideoOff,
  X,
} from "lucide-react";
// Hooks React gérant le cycle de vie des ressources temps réel (WebSocket, AudioContext, MediaStream)
import { useEffect, useRef, useState, type ChangeEvent } from "react";
// Contrats de citations RAG et de brouillons de tickets HITL partagés avec le backend
import type { Citation, TicketDraft } from "../types";
// Scène WebGL Three.js de l'avatar 3D parlant synchronisé sur `audioLevelRef`
import { Avatar3D, type AvatarState } from "./Avatar3D";

/**
 * Props de la modale d'appel vidéo temps réel `VideoCallModal`.
 */
interface VideoCallModalProps {
  /** Jeton de session transmis dans la query string WebSocket (`?sid=...`) pour le RBAC Live. */
  sessionId: string;
  /** Callback fermant la modale et déclenchant le démontage/nettoyage complet des flux. */
  onClose: () => void;
  /** Ouvre `EvidenceModal` par-dessus l'appel vidéo lorsqu'une source consultée est cliquée. */
  onOpenCitation: (citation: Citation) => void;
}

/**
 * Entrée de la transcription temps réel affichée dans le panneau latéral / tiroir mobile.
 */
interface LiveTranscriptItem {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
}

/** Voix synthétiques pré-configurées supportées par l'API `gemini-4-live` (changées à la volée). */
const VOICES = ["Aoede", "Puck", "Charon", "Kore", "Fenrir"] as const;

/**
 * Rééchantillonne un bloc audio microphone `Float32Array` (généralement 44,1 kHz ou 48 kHz natifs du navigateur)
 * en PCM linéaire signé 16 bits mono à 16 kHz (format d'entrée attendu par Gemini Live API),
 * tout en calculant son niveau RMS pour détecter l'activité vocale (VAD) et l'anti-écho mobile.
 *
 * Étapes clés :
 * 1. Décimation par moyenne de fenêtre (`start..end`) jouant le rôle de filtre passe-bas anti-repliement simple.
 * 2. Quantification Float32 `[-1, 1]` -> Int16 little-endian (`-32768..32767`).
 * 3. Encodage base64 par tranches de 4096 octets pour éviter la concaténation quadratique O(n²) sur CPU mobile.
 *
 * @param input - Échantillons Float32 mono capturés par le microphone.
 * @param inputSampleRate - Fréquence d'échantillonnage native du `AudioContext` micro.
 * @returns Objet `{ base64, rms }` contenant la trame PCM 16 kHz encodée et son amplitude RMS.
 */
function downsampleTo16kPcm(input: Float32Array, inputSampleRate: number): { base64: string; rms: number } {
  const ratio = inputSampleRate / 16000;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const pcm = new Int16Array(outLength);
  let sumSq = 0;
  for (let i = 0; i < outLength; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j += 1) {
      sum += input[j];
      count += 1;
    }
    // Moyenne de la fenêtre + écrêtage dans [-1, 1] avant conversion 16 bits
    const sample = Math.max(-1, Math.min(1, count > 0 ? sum / count : input[start] || 0));
    sumSq += sample * sample;
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  const bytes = new Uint8Array(pcm.buffer);
  // Encodage base64 rapide par blocs de 4 Ko (évite le dépassement de pile et les copies O(n²) sur smartphone)
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += 4096) {
    parts.push(String.fromCharCode(...bytes.subarray(i, i + 4096)));
  }
  return { base64: btoa(parts.join("")), rms: Math.sqrt(sumSq / outLength) };
}

/**
 * Décode une trame audio PCM 16-bit mono 24 kHz encodée en base64 (renvoyée par `gemini-4-live`)
 * en tableau `Float32Array` normalisé `[-1, 1]` directement lisible par `AudioContext.createBuffer`.
 *
 * @param b64 - Chaîne base64 d'octets PCM Int16 little-endian à 24 kHz.
 * @returns Tableau d'échantillons Float32 prêt pour l'ordonnanceur Web Audio API.
 */
function base64Pcm24kToFloat32(b64: string): Float32Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const int16 = new Int16Array(bytes.buffer, 0, Math.floor(bytes.byteLength / 2));
  const float32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i += 1) {
    float32[i] = int16[i] / 0x8000;
  }
  return float32;
}

/**
 * Interface d'appel vidéo temps réel SIMANDOC Live (`gemini-4-live` + avatar 3D + outils RAG/MCP).
 *
 * @param props - Jeton de session, fermeture de l'appel et ouverture de preuve documentaire.
 * @returns Modale plein écran avec barre supérieure, scène 3D, incrustation caméra PiP, tiroir transcription/HITL et contrôles.
 */
export function VideoCallModal({ sessionId, onClose, onOpenCitation }: VideoCallModalProps) {
  const [voice, setVoice] = useState<string>("Aoede");
  const [avatarState, setAvatarState] = useState<AvatarState>("connecting");
  const [statusText, setStatusText] = useState("Connexion à Gemini 4 Live...");
  const [micMuted, setMicMuted] = useState(false);
  const [micSpeaking, setMicSpeaking] = useState(false);
  const [camEnabled, setCamEnabled] = useState(false);
  // Sur smartphone, privilégie la caméra arrière (`environment`) pour filmer l'armoire ou l'automate
  const [facingMode, setFacingMode] = useState<"user" | "environment">("environment");
  const [screenEnabled, setScreenEnabled] = useState(false);
  // Panneau de transcription ouvert par défaut sur bureau (>= 768px) et masqué sur mobile pour laisser la place à l'avatar
  const [showTranscript, setShowTranscript] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true,
  );
  const [transcript, setTranscript] = useState<LiveTranscriptItem[]>([]);
  const [citations, setCitations] = useState<Citation[]>([]);
  const [pendingTicket, setPendingTicket] = useState<TicketDraft | null>(null);
  const [ticketFeedback, setTicketFeedback] = useState<{ status: string; message: string } | null>(null);
  const [customGlbUrl, setCustomGlbUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Références mutables lues dans les callbacks haute fréquence (audio/WebSocket) sans recréer les closures
  const wsRef = useRef<WebSocket | null>(null);
  const micMutedRef = useRef(false);
  micMutedRef.current = micMuted;
  const avatarStateRef = useRef<AvatarState>("connecting");
  /** Met à jour l'état de l'avatar uniquement en cas de transition effective (évite les re-renders redondants). */
  const updateAvatarState = (next: AvatarState) => {
    if (avatarStateRef.current !== next) {
      avatarStateRef.current = next;
      setAvatarState(next);
    }
  };

  // Références du moteur de lecture PCM 24 kHz + analyseur RMS partagé avec Avatar3D
  const audioLevelRef = useRef(0);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  // Horloge de planification garantissant la lecture bout-à-bout sans clic ni coupure entre chunks PCM
  const nextPlayTimeRef = useRef(0);
  // Ensemble des sources Web Audio en cours ou programmées (utilisé pour l'interruption barge-in et l'anti-écho)
  const activeSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());

  // Références du pipeline vidéo sortant (caméra / écran) et du panneau de transcription
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const videoStreamRef = useRef<MediaStream | null>(null);
  const videoIntervalRef = useRef<number | null>(null);
  const glbInputRef = useRef<HTMLInputElement | null>(null);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);

  // Défilement automatique vers le dernier message transcrit
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcript]);

  /**
   * Interrompt immédiatement tous les buffers vocaux en attente ou en cours de lecture.
   * Appelé lors d'un événement `interrupted` (barge-in : l'utilisateur coupe la parole à l'assistant)
   * ou lors de la fermeture de l'appel.
   */
  const stopPlaybackQueue = () => {
    for (const src of activeSourcesRef.current) {
      try {
        src.stop();
      } catch {
        // Ignore une source déjà terminée naturellement
      }
    }
    activeSourcesRef.current.clear();
    if (playbackCtxRef.current) {
      nextPlayTimeRef.current = playbackCtxRef.current.currentTime;
    }
    audioLevelRef.current = 0;
  };

  /**
   * Coupe proprement la capture caméra ou le partage d'écran ainsi que le timer d'envoi JPEG 1 FPS.
   */
  const stopVideoStream = () => {
    if (videoIntervalRef.current !== null) {
      window.clearInterval(videoIntervalRef.current);
      videoIntervalRef.current = null;
    }
    if (videoStreamRef.current) {
      videoStreamRef.current.getTracks().forEach((t) => t.stop());
      videoStreamRef.current = null;
    }
    if (videoElRef.current) {
      videoElRef.current.srcObject = null;
    }
    setCamEnabled(false);
    setScreenEnabled(false);
  };

  /**
   * Démarre la capture caméra (480x270) ou partage d'écran (960x540), l'affiche en incrustation PiP
   * et échantillonne 1 image JPEG par seconde (qualité 0.55) envoyée sur le WebSocket (`type: "video"`).
   *
   * Justification technique :
   * - 1 FPS en 480x270 JPEG (~15-25 Ko/s) correspond à la cadence optimale recommandée par Gemini Live
   *   pour analyser un voyant, une plaque signalétique ou un schéma sans saturer la bande passante mobile.
   */
  const startVideoStream = async (mode: "camera" | "screen", nextFacing?: "user" | "environment") => {
    stopVideoStream();
    const targetFacing = nextFacing ?? facingMode;
    try {
      const stream =
        mode === "camera"
          ? await navigator.mediaDevices.getUserMedia({
              video: { width: 480, height: 270, facingMode: { ideal: targetFacing } },
            })
          : await navigator.mediaDevices.getDisplayMedia({ video: { width: 960, height: 540 } });
      videoStreamRef.current = stream;
      if (videoElRef.current) {
        videoElRef.current.srcObject = stream;
        await videoElRef.current.play().catch(() => {});
      }
      // Si l'utilisateur clique sur « Arrêter le partage » dans la barre système du navigateur
      stream.getVideoTracks()[0].onended = () => stopVideoStream();
      setCamEnabled(mode === "camera");
      setScreenEnabled(mode === "screen");

      // Canvas hors-DOM dédié à la capture et à la compression JPEG à 1 image/seconde
      const canvas = document.createElement("canvas");
      canvas.width = 480;
      canvas.height = 270;
      const ctx = canvas.getContext("2d");

      videoIntervalRef.current = window.setInterval(() => {
        const ws = wsRef.current;
        const vid = videoElRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN || !vid || !ctx || vid.readyState < 2) return;
        ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.55);
        const b64 = dataUrl.split(",")[1];
        if (b64) {
          ws.send(JSON.stringify({ type: "video", data: b64 }));
        }
      }, 1000);
    } catch {
      setError(mode === "camera" ? "Accès caméra refusé." : "Partage d'écran annulé.");
    }
  };

  // Cycle de vie principal de la session bidirectionnelle WebSocket (`scripts/live_call.py`) et du full-duplex audio.
  // Reconnecte proprement si la voix sélectionnée change.
  useEffect(() => {
    let closed = false;
    let micStream: MediaStream | null = null;
    let micCtx: AudioContext | null = null;
    let processor: ScriptProcessorNode | null = null;
    let levelRaf = 0;

    /** Fusionne les morceaux incrémentaux d'un même locuteur pour éviter de créer une bulle par mot. */
    const appendTranscript = (role: "user" | "assistant" | "system", chunk: string) => {
      if (!chunk) return;
      setTranscript((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.role === role && role !== "system") {
          return [...prev.slice(0, -1), { ...last, text: last.text + chunk }];
        }
        // Conserve les 30 derniers tours afin de limiter l'empreinte mémoire DOM pendant les appels longs
        return [...prev.slice(-30), { id: crypto.randomUUID(), role, text: chunk }];
      });
    };

    const start = async () => {
      setError(null);
      updateAvatarState("connecting");
      setStatusText("Connexion à Gemini 4 Live...");

      // 1. Initialisation immédiate des AudioContext (sortie 24 kHz + micro) dans le geste utilisateur d'ouverture
      //    pour satisfaire les politiques d'autoplay audio strictes sur Safari/iOS et Chrome mobile.
      const playCtx = new AudioContext({ sampleRate: 24000 });
      micCtx = new AudioContext();
      playCtx.resume().catch(() => {});
      micCtx.resume().catch(() => {});
      // AnalyserNode inséré en série avant les haut-parleurs pour extraire l'amplitude RMS du lip-sync 3D
      const analyser = playCtx.createAnalyser();
      analyser.fftSize = 256;
      analyser.connect(playCtx.destination);
      playbackCtxRef.current = playCtx;
      analyserRef.current = analyser;
      nextPlayTimeRef.current = playCtx.currentTime;

      // Boucle d'analyse RMS plafonnée à ~30 Hz (33 ms) alimentant `audioLevelRef` sans re-rendu React
      const timeData = new Uint8Array(analyser.fftSize);
      let lastLevelMs = 0;
      const trackLevel = (nowMs: number) => {
        if (closed) return;
        levelRaf = requestAnimationFrame(trackLevel);
        if (nowMs - lastLevelMs < 33) return;
        lastLevelMs = nowMs;
        analyser.getByteTimeDomainData(timeData);
        let sumSq = 0;
        for (let i = 0; i < timeData.length; i += 1) {
          // Centre les octets non signés [0..255] autour de 0 dans [-1..1]
          const v = (timeData[i] - 128) / 128;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / timeData.length);
        audioLevelRef.current = rms;
        // Bascule automatiquement l'état visuel de l'avatar entre `speaking` et `listening`
        if (rms > 0.02) {
          if (avatarStateRef.current !== "thinking") updateAvatarState("speaking");
        } else if (activeSourcesRef.current.size === 0 && avatarStateRef.current === "speaking") {
          updateAvatarState("listening");
        }
      };
      levelRaf = requestAnimationFrame(trackLevel);

      // 2. Acquisition du microphone avec traitements matériels navigateur (AEC, réduction de bruit, AGC)
      try {
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch {
        setError("Accès au microphone requis pour démarrer l'appel.");
        setStatusText("Microphone bloqué");
        return;
      }

      if (closed) return;

      // 3. Ouverture du WebSocket vers le backend SIMANDOC (`scripts/web_api.py` -> `scripts/live_call.py` -> `gemini-4-live`)
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const wsUrl = `${proto}://${window.location.host}/api/live?sid=${encodeURIComponent(sessionId)}&voice=${encodeURIComponent(voice)}`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      // Attend le signal `ready` du backend avant de streamer l'audio micro vers Gemini
      let readyForMic = false;
      let micHot = false;
      const isMobile = window.innerWidth < 768;

      ws.onopen = () => {
        if (closed || !micStream) return;
        if (!micCtx || micCtx.state === "closed") {
          micCtx = new AudioContext();
        }
        micCtx.resume().catch(() => {});
        const source = micCtx.createMediaStreamSource(micStream);
        // Tampon réduit de 2048 échantillons (~42 ms à 48 kHz) minimisant la latence vocale aller-retour
        processor = micCtx.createScriptProcessor(2048, 1, 1);
        // Gain à 0 indispensable pour relier le graphe Web Audio à `destination` sans créer de larsen local
        const silentGain = micCtx.createGain();
        silentGain.gain.value = 0;
        processor.onaudioprocess = (ev) => {
          if (!readyForMic || micMutedRef.current || ws.readyState !== WebSocket.OPEN) {
            if (micHot) {
              micHot = false;
              setMicSpeaking(false);
            }
            return;
          }
          const samples = ev.inputBuffer.getChannelData(0);
          const { base64, rms } = downsampleTo16kPcm(samples, micCtx!.sampleRate);
          // Indicateur visuel anneau blanc sur le bouton micro quand la voix dépasse le bruit ambiant
          const hotNow = rms > 0.015;
          if (hotNow !== micHot) {
            micHot = hotNow;
            setMicSpeaking(hotNow);
          }
          // Porte anti-écho haut-parleur sur mobile uniquement : évite que l'avatar ne s'auto-interrompe
          // tout en autorisant le barge-in volontaire si l'utilisateur parle fort (`rms >= 0.065`)
          if (isMobile && activeSourcesRef.current.size > 0 && rms < 0.065) {
            return;
          }
          ws.send(JSON.stringify({ type: "audio", data: base64 }));
        };
        source.connect(processor);
        processor.connect(silentGain);
        silentGain.connect(micCtx.destination);
      };

      // Routeur d'événements temps réel reçus du backend (`scripts/live_call.py`)
      ws.onmessage = (ev) => {
        if (closed) return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(String(ev.data));
        } catch {
          return;
        }
        const type = msg.type;
        if (type === "ready") {
          // Handshake Gemini Live terminé : déverrouille l'envoi audio micro et réveille les AudioContext
          readyForMic = true;
          updateAvatarState("listening");
          setStatusText("Connecté · Parlez à SIMANDOC");
          if (playCtx.state === "suspended") playCtx.resume().catch(() => {});
          if (micCtx && micCtx.state === "suspended") micCtx.resume().catch(() => {});
        } else if (type === "audio" && typeof msg.data === "string") {
          // Lecture planifiée sans saccade d'un chunk PCM 24 kHz synthétisé par Gemini 4 Live
          if (playCtx.state === "suspended") playCtx.resume().catch(() => {});
          const samples = base64Pcm24kToFloat32(msg.data);
          const buf = playCtx.createBuffer(1, samples.length, 24000);
          buf.getChannelData(0).set(samples);
          const src = playCtx.createBufferSource();
          src.buffer = buf;
          src.connect(analyser);
          const now = playCtx.currentTime;
          // Jitter buffer adaptatif (120 ms mobile / 45 ms desktop) absorbant la gigue réseau des tunnels HTTPS
          const jitter = isMobile ? 0.12 : 0.045;
          const startAt = nextPlayTimeRef.current < now + 0.02 ? now + jitter : nextPlayTimeRef.current;
          nextPlayTimeRef.current = startAt + buf.duration;
          activeSourcesRef.current.add(src);
          src.onended = () => {
            activeSourcesRef.current.delete(src);
          };
          src.start(startAt);
        } else if (type === "interrupted") {
          // Barge-in détecté côté Gemini : vide immédiatement la file audio en cours
          stopPlaybackQueue();
          updateAvatarState("listening");
          setStatusText("En écoute...");
        } else if (type === "transcript" && typeof msg.text === "string") {
          appendTranscript(msg.role === "user" ? "user" : "assistant", msg.text);
        } else if (type === "tool_start" && typeof msg.name === "string") {
          // Exécution d'un outil RAG ou MCP déclenchée par function-calling Gemini Live
          updateAvatarState("thinking");
          const label =
            msg.name === "search_manuals"
              ? "Recherche dans les manuels..."
              : msg.name === "get_equipment_history"
                ? "Consultation historique MCP..."
                : msg.name === "propose_ticket"
                  ? "Préparation du brouillon de ticket..."
                  : msg.name === "confirm_pending_ticket"
                    ? "Enregistrement du ticket MCP..."
                    : "Consultation tickets MCP...";
          setStatusText(label);
          appendTranscript("system", label);
        } else if (type === "tool_end") {
          updateAvatarState("listening");
          setStatusText("Synthèse vocale...");
        } else if (type === "ticket_draft" && msg.draft && typeof msg.draft === "object") {
          // Création de ticket demandée à la voix : affiche la carte HITL Approuver/Refuser (même garde-fou que le chat)
          setPendingTicket(msg.draft as TicketDraft);
          setTicketFeedback(null);
          if (window.innerWidth >= 768) setShowTranscript(true);
        } else if (type === "ticket_result" && typeof msg.message === "string") {
          setPendingTicket(null);
          setTicketFeedback({ status: String(msg.status || ""), message: msg.message });
          appendTranscript("system", msg.message);
        } else if (type === "citations" && Array.isArray(msg.citations)) {
          // Citations RAG vérifiées cliquables pendant l'appel pour inspecter la page PDF source
          setCitations(msg.citations as Citation[]);
        } else if (type === "turn_complete") {
          setStatusText("En écoute...");
        } else if (type === "error" && typeof msg.message === "string") {
          setError(msg.message);
        }
      };

      ws.onerror = () => {
        if (!closed) {
          setError((prev) => prev || "Connexion WebSocket interrompue (vérifiez votre session ou réessayez).");
        }
      };
      ws.onclose = (ev) => {
        if (!closed) {
          // Code applicatif 4401 renvoyé par le backend lorsque la session Bearer/sid n'est plus valide
          if (ev.code === 4401) {
            setError("Session expirée : rechargez la page et reconnectez-vous.");
          }
          setStatusText("Appel terminé");
          updateAvatarState("connecting");
        }
      };
    };

    start();

    // Nettoyage déterministe de toutes les ressources matérielles et réseau à la fermeture ou changement de voix
    return () => {
      closed = true;
      cancelAnimationFrame(levelRaf);
      stopPlaybackQueue();
      stopVideoStream();
      wsRef.current?.close();
      processor?.disconnect();
      micCtx?.close().catch(() => {});
      playbackCtxRef.current?.close().catch(() => {});
      micStream?.getTracks().forEach((t) => t.stop());
    };
  }, [sessionId, voice]);

  /**
   * Envoie la validation humaine HITL (bouton Approuver ou Refuser) sur le WebSocket Live
   * afin que `scripts/live_call.py` confirme ou annule la création du ticket dans le serveur MCP.
   */
  const sendTicketDecision = (approved: boolean) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: "ticket_decision", approved }));
    setPendingTicket(null);
  };

  /**
   * Permet de charger à chaud un avatar 3D `.glb`/`.gltf` personnalisé depuis le disque local
   * via un Object URL navigateur (en révoquant l'ancien URL pour éviter toute fuite mémoire).
   */
  const handleGlbUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (customGlbUrl) URL.revokeObjectURL(customGlbUrl);
    setCustomGlbUrl(URL.createObjectURL(file));
    e.target.value = "";
  };

  return (
    <div className="fixed inset-0 z-50 flex h-dvh flex-col bg-[#141414] text-[#ececec]">
      {/* Top call bar */}
      <div className="flex items-center justify-between gap-2 border-b border-[#2a2a2a] px-3 py-2.5 sm:px-5 sm:py-3">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <span className="shrink-0 text-sm font-semibold">SIMANDOC Live</span>
          <span className="hidden rounded-md bg-[#262626] px-2 py-0.5 font-mono text-[11px] text-[#9b9b9b] md:inline">
            gemini-4-live
          </span>
          <span className="truncate text-xs text-[#9b9b9b]">{statusText}</span>
        </div>

        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          <select
            value={voice}
            onChange={(e) => setVoice(e.target.value)}
            aria-label="Voix"
            className="rounded-lg border border-[#333333] bg-[#1f1f1f] px-2 py-1 text-xs text-[#ececec] outline-none sm:px-2.5"
          >
            {VOICES.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>

          <input
            ref={glbInputRef}
            type="file"
            accept=".glb,.gltf"
            onChange={handleGlbUpload}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => glbInputRef.current?.click()}
            title="Charger un avatar 3D personnalisé (.glb)"
            className="hidden items-center gap-1.5 rounded-lg border border-[#333333] bg-[#1f1f1f] px-2.5 py-1 text-xs text-[#c4c4c4] hover:border-[#4d6bfe] hover:text-white sm:inline-flex"
          >
            <Upload className="h-3.5 w-3.5" />
            Avatar .glb
          </button>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#9b9b9b] hover:bg-[#2a2a2a] hover:text-white"
            aria-label="Fermer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Main Call Stage + Responsive Transcript Drawer */}
      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <div className="relative flex flex-1 flex-col items-center justify-center bg-[#181818]">
          {/* 3D Lip-Sync Avatar Stage */}
          <Avatar3D
            audioLevelRef={audioLevelRef}
            state={avatarState}
            customGlbUrl={customGlbUrl}
          />

          {/* Error banner */}
          {error && (
            <div className="absolute top-3 left-4 right-4 sm:left-1/2 sm:right-auto sm:-translate-x-1/2 rounded-xl border border-red-500/30 bg-red-500/15 px-4 py-2 text-center text-xs text-red-200">
              {error}
            </div>
          )}

          {/* Floating minimal Ticket Draft card when transcript panel is closed */}
          {pendingTicket && !showTranscript && (
            <div className="absolute bottom-4 left-3 right-3 z-20 mx-auto max-w-md rounded-2xl border border-[#2a2a2a] bg-[#141414]/95 px-4 py-3 shadow-2xl backdrop-blur-sm">
              <div className="flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-white">
                    Créer le ticket {pendingTicket.equipment_id} ?
                  </div>
                  <div className="truncate text-[11px] text-[#a1a1aa]">{pendingTicket.title}</div>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => sendTicketDecision(false)}
                    className="rounded-full border border-[#333333] px-3 py-1 text-xs font-medium text-white hover:bg-[#222222]"
                  >
                    Refuser
                  </button>
                  <button
                    type="button"
                    onClick={() => sendTicketDecision(true)}
                    className="rounded-full bg-white px-3 py-1 text-xs font-medium text-black hover:bg-neutral-200"
                  >
                    Approuver
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Picture-in-Picture live user webcam / screen share */}
          <div
            className={`absolute top-3 right-3 sm:top-auto sm:bottom-5 sm:right-5 overflow-hidden rounded-2xl border border-[#333333] bg-[#111111] shadow-2xl transition ${
              camEnabled || screenEnabled ? "h-28 w-24 sm:h-36 sm:w-60 opacity-100" : "pointer-events-none h-0 w-0 opacity-0"
            }`}
          >
            <video ref={videoElRef} muted playsInline className="h-full w-full object-cover" />
            <div className="absolute bottom-1 left-1.5 rounded bg-black/60 px-1.5 py-0.5 text-[9px] sm:text-[10px] text-white">
              {screenEnabled ? "Écran · 1 fps" : "Caméra · 1 fps"}
            </div>
          </div>
        </div>

        {/* Live Transcript & Sources Panel (overlay drawer on mobile, side panel on desktop) */}
        {showTranscript && (
          <aside className="absolute inset-0 z-30 flex flex-col border-l border-[#2a2a2a] bg-[#171717] md:static md:w-88 lg:w-96">
            <div className="flex items-center justify-between border-b border-[#2a2a2a] px-4 py-3 text-xs font-medium text-[#9b9b9b]">
              <span>Transcription &amp; Sources en direct</span>
              <button
                type="button"
                onClick={() => setShowTranscript(false)}
                className="rounded-lg p-1 text-[#9b9b9b] hover:bg-[#2a2a2a] hover:text-white md:hidden"
                aria-label="Fermer la transcription"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 space-y-3 overflow-y-auto p-4 text-sm">
              {transcript.length === 0 ? (
                <p className="text-xs text-[#737373]">
                  Parlez naturellement ou activez votre caméra pour montrer un équipement, un voyant ou un schéma à SIMANDOC.
                </p>
              ) : (
                transcript.map((item) => (
                  <div
                    key={item.id}
                    className={
                      item.role === "system"
                        ? "text-center font-mono text-[11px] text-[#8e8e8e]"
                        : item.role === "user"
                          ? "ml-6 rounded-xl bg-[#2a2a2a] px-3 py-2 text-xs text-[#ececec]"
                          : "mr-4 text-xs leading-relaxed text-[#d4d4d4]"
                    }
                  >
                    {item.role !== "system" && (
                      <div className="mb-0.5 text-[10px] font-medium text-[#8e8e8e]">
                        {item.role === "user" ? "Vous" : "SIMANDOC"}
                      </div>
                    )}
                    {item.text}
                  </div>
                ))
              )}
              <div ref={transcriptEndRef} />
            </div>

            {pendingTicket && (
              <div className="border-t border-[#2a2a2a] bg-[#141414] p-3.5 space-y-2.5">
                <div className="space-y-0.5">
                  <div className="text-xs font-semibold text-white">
                    Créer le ticket {pendingTicket.equipment_id} ?
                  </div>
                  <div className="text-xs text-[#a1a1aa] leading-relaxed">{pendingTicket.title}</div>
                </div>
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => sendTicketDecision(false)}
                    className="rounded-full border border-[#333333] px-3.5 py-1 text-xs font-medium text-white hover:bg-[#222222]"
                  >
                    Refuser
                  </button>
                  <button
                    type="button"
                    onClick={() => sendTicketDecision(true)}
                    className="rounded-full bg-white px-3.5 py-1 text-xs font-medium text-black hover:bg-neutral-200"
                  >
                    Approuver
                  </button>
                </div>
              </div>
            )}

            {ticketFeedback && !pendingTicket && (
              <div className="border-t border-[#2a2a2a] bg-[#222222] px-3.5 py-2.5 text-xs text-[#e5e5e5]">
                {ticketFeedback.message}
              </div>
            )}

            {citations.length > 0 && (
              <div className="border-t border-[#2a2a2a] p-3.5 space-y-2">
                <div className="text-[11px] font-medium text-[#9b9b9b]">
                  Sources consultées ({citations.length})
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {citations.map((cit, idx) => (
                    <button
                      key={cit.id}
                      type="button"
                      onClick={() => onOpenCitation(cit)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#333333] bg-[#242424] px-2.5 py-1 font-mono text-[11px] text-[#d4d4d4] hover:border-[#4d6bfe] hover:text-white"
                    >
                      <FileText className="h-3 w-3 text-[#8e8e8e]" />
                      <span>[{idx + 1}]</span>
                      <span className="max-w-[130px] truncate">{cit.document_id}</span>
                      <span className="text-[#8e8e8e]">p.{cit.page}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </aside>
        )}
      </div>

      {/* Bottom Call Controls */}
      <div className="flex items-center justify-center gap-2.5 sm:gap-3 border-t border-[#2a2a2a] bg-[#141414] px-3 pt-3 pb-[max(1rem,env(safe-area-inset-bottom))] sm:px-4 sm:py-4">
        <button
          type="button"
          onClick={() => setMicMuted((m) => !m)}
          title={micMuted ? "Activer le micro" : "Couper le micro"}
          className={`flex h-11 w-11 items-center justify-center rounded-full border transition ${
            micMuted
              ? "border-[#404040] bg-[#1a1a1a] text-[#737373]"
              : micSpeaking
                ? "border-white bg-white text-black ring-2 ring-white/30"
                : "border-[#383838] bg-[#242424] text-white hover:bg-[#303030]"
          }`}
        >
          {micMuted ? <MicOff className="h-5 w-5" /> : <Mic className="h-5 w-5" />}
        </button>

        <button
          type="button"
          onClick={() => (camEnabled ? stopVideoStream() : startVideoStream("camera"))}
          title={camEnabled ? "Couper la caméra" : "Activer la caméra"}
          className={`flex h-11 w-11 items-center justify-center rounded-full border transition ${
            camEnabled
              ? "border-white bg-white text-black"
              : "border-[#383838] bg-[#242424] text-white hover:bg-[#303030]"
          }`}
        >
          {camEnabled ? <Video className="h-5 w-5" /> : <VideoOff className="h-5 w-5" />}
        </button>

        {camEnabled && (
          <button
            type="button"
            onClick={() => {
              const next = facingMode === "environment" ? "user" : "environment";
              setFacingMode(next);
              startVideoStream("camera", next);
            }}
            title="Changer de caméra (avant / arrière)"
            className="flex h-11 w-11 items-center justify-center rounded-full border border-[#383838] bg-[#242424] text-white transition hover:bg-[#303030]"
          >
            <SwitchCamera className="h-5 w-5" />
          </button>
        )}

        <button
          type="button"
          onClick={() => (screenEnabled ? stopVideoStream() : startVideoStream("screen"))}
          title={screenEnabled ? "Arrêter le partage d'écran" : "Partager l'écran"}
          className={`hidden sm:flex h-11 w-11 items-center justify-center rounded-full border transition ${
            screenEnabled
              ? "border-white bg-white text-black"
              : "border-[#383838] bg-[#242424] text-white hover:bg-[#303030]"
          }`}
        >
          <MonitorUp className="h-5 w-5" />
        </button>

        <button
          type="button"
          onClick={() => setShowTranscript((v) => !v)}
          title="Afficher / masquer la transcription"
          className={`flex h-11 w-11 items-center justify-center rounded-full border transition ${
            showTranscript
              ? "border-white bg-white text-black"
              : "border-[#383838] bg-[#242424] text-white hover:bg-[#303030]"
          }`}
        >
          <MessageSquare className="h-5 w-5" />
        </button>

        <button
          type="button"
          onClick={onClose}
          title="Raccrocher"
          className="ml-1 sm:ml-2 flex h-11 items-center gap-2 rounded-full bg-red-600 px-4 sm:px-5 text-sm font-medium text-white transition hover:bg-red-500"
        >
          <PhoneOff className="h-4 w-4" />
          <span className="hidden sm:inline">Raccrocher</span>
        </button>
      </div>
    </div>
  );
}

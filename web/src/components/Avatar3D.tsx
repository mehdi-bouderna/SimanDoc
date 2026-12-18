/**
 * @file components/Avatar3D.tsx
 * @description Moteur de rendu 3D temps réel WebGL (Three.js) animant l'avatar parlant SIMANDOC.
 *
 * Position dans l'architecture :
 * - Intégré au centre de la scène d'appel vidéo temps réel (`VideoCallModal.tsx`).
 * - Consomme exclusivement la référence mutable `audioLevelRef` (amplitude RMS du flux audio 24 kHz
 *   renvoyé par `gemini-4-live` via `scripts/live_call.py`) sans déclencher de re-rendu React à chaque frame,
 *   garantissant une synchronisation labiale (lip-sync) fluide même sur PC modestes et smartphones.
 *
 * Composants appelants :
 * - `VideoCallModal.tsx` (affichage de l'avatar 3D et passage de `audioLevelRef`, `state`, `customGlbUrl`).
 * - `App.tsx` (appel silencieux à `preloadDefaultAvatar()` après connexion pour mise en cache RAM).
 *
 * Dépendances :
 * - `react` (`useEffect`, `useRef`, `useState`, `MutableRefObject`) : cycle de vie du canvas WebGL.
 * - `three` : moteur WebGL (scène, caméra perspective, lumières portrait, squelette, morph targets).
 * - `three/examples/jsm/loaders/GLTFLoader.js` : chargeur binaire de modèles `.glb` / `.gltf` (Avaturn / Mixamo).
 *
 * Principales fonctionnalités :
 * - Cache RAM au niveau du module (`defaultAvatarPromise`) évitant de retélécharger `/avatar.glb`.
 * - Masquage des maillages hors-champ (jambes/chaussures) et relaxation procédurale des bras depuis la T-pose.
 * - Lip-sync basé sur les morph targets ARKit (`jawOpen`, `viseme_aa`, `viseme_O`, `viseme_E`, etc.) pilotés par le RMS.
 * - Clignement naturel aléatoire des yeux, respiration sur `Spine2` et micro-mouvements conversationnels de la tête.
 * - Limitation de cadence à 30 FPS (desktop) / 20 FPS (mobile) et ratio de pixels adapté pour préserver l'audio.
 *
 * Moment d'intervention : préchargé en arrière-plan après login, monté à l'ouverture de l'appel vidéo Live.
 */

// Hooks React pour monter/détruire proprement le moteur WebGL et lire les références sans re-render
import { useEffect, useRef, useState, type MutableRefObject } from "react";
// Moteur graphique 3D WebGL (scène, caméra, éclairage, géométries et animations squelettiques/morphs)
import * as THREE from "three";
// Chargeur officiel glTF/GLB permettant d'importer l'avatar 3D par défaut ou un fichier personnalisé
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";

/**
 * États comportementaux de l'avatar pilotant notamment l'inclinaison de tête (« thinking »)
 * et reflétant la machine à états de l'appel `gemini-4-live`.
 */
export type AvatarState = "connecting" | "listening" | "thinking" | "speaking";

/**
 * Props du composant de scène 3D `Avatar3D`.
 */
interface Avatar3DProps {
  /** Référence mutable contenant l'amplitude audio RMS instantanée (0..1) mesurée par `AnalyserNode`. */
  audioLevelRef: MutableRefObject<number>;
  /** État courant de l'assistant Live (connexion, écoute, outil en cours, parole). */
  state: AvatarState;
  /** URL Blob optionnelle si l'utilisateur importe un fichier `.glb` personnalisé. */
  customGlbUrl: string | null;
}

/**
 * Pointeur vers un morph target (blendshape ARKit) sur un maillage spécifique du modèle GLB.
 * Un même nom de blendshape (ex. `jawOpen`) peut exister sur plusieurs maillages (tête, dents, barbe).
 */
interface MorphRef {
  mesh: THREE.Mesh;
  index: number;
}

/**
 * Cache mémoire RAM au niveau du module ES : `/avatar.glb` n'est téléchargé qu'une seule fois
 * par session d'onglet, même si l'utilisateur ouvre et ferme l'appel vidéo plusieurs fois.
 */
let defaultAvatarPromise: Promise<ArrayBuffer | null> | null = null;

/**
 * Lance silencieusement le téléchargement en arrière-plan du fichier binaire `/avatar.glb`
 * dans le cache RAM afin que l'ouverture de `VideoCallModal` soit quasi instantanée.
 * Appelée par `App.tsx` 1,2 s après l'authentification.
 */
export function preloadDefaultAvatar(): void {
  if (!defaultAvatarPromise) {
    defaultAvatarPromise = fetch("/avatar.glb")
      .then((res) => (res.ok ? res.arrayBuffer() : null))
      .catch(() => null);
  }
}

/**
 * Indexe tous les morph targets (blendshapes) d'un maillage dans un dictionnaire `nom -> MorphRef[]`
 * pour permettre des mises à jour en O(1) dans la boucle d'animation 30/20 FPS.
 *
 * @param map - Table d'indexation partagée de tous les morph targets de l'avatar.
 * @param mesh - Maillage Three.js porteur des blendshapes.
 * @param dict - Dictionnaire natif `mesh.morphTargetDictionary` associant nom ARKit et index numérique.
 */
function addMorphMap(
  map: Record<string, MorphRef[]>,
  mesh: THREE.Mesh,
  dict: Record<string, number>,
) {
  for (const [name, index] of Object.entries(dict)) {
    if (!map[name]) map[name] = [];
    map[name].push({ mesh, index });
  }
}

/**
 * Applique une intensité normalisée (bornée dans `[0, 1]`) à tous les maillages possédant
 * le morph target demandé (ex. visage + dents synchronisés sur `jawOpen`).
 *
 * @param map - Dictionnaire des morph targets collectés.
 * @param name - Nom du blendshape ARKit/visème (ex. `jawOpen`, `eyeBlinkLeft`, `viseme_aa`).
 * @param value - Poids souhaité (automatiquement clampé entre 0 et 1).
 */
function setMorph(map: Record<string, MorphRef[]>, name: string, value: number) {
  const list = map[name];
  if (!list) return;
  const clamped = Math.max(0, Math.min(1, value));
  for (const { mesh, index } of list) {
    if (mesh.morphTargetInfluences) {
      mesh.morphTargetInfluences[index] = clamped;
    }
  }
}

/**
 * Scène WebGL Three.js rendant l'avatar 3D SIMANDOC en cadrage portrait avec lip-sync audio temps réel.
 *
 * Étapes clés du cycle de vie (`useEffect`) :
 * 1. Initialise la scène, la caméra portrait (FOV 26°) et le renderer WebGL optimisé (antialias désactivé sur mobile).
 * 2. Monte le modèle GLB (depuis le cache RAM ou un fichier custom), masque le bas du corps hors-champ,
 *    relaxe la T-pose des bras et recadre automatiquement la caméra sur l'os `Head`.
 * 3. Exécute une boucle `requestAnimationFrame` plafonnée à 30 FPS (desktop) / 20 FPS (mobile) qui pilote
 *    le lip-sync ARKit sur `audioLevelRef`, le clignement aléatoire et la respiration/mouvements de tête.
 * 4. Libère explicitement le contexte WebGL (`renderer.dispose()`) et les observateurs au démontage.
 *
 * @param props - Référence du niveau audio RMS, état conversationnel et URL GLB personnalisée éventuelle.
 * @returns Conteneur plein écran hébergeant le `<canvas>` Three.js et l'indicateur de chargement initial.
 */
export function Avatar3D({ audioLevelRef, state, customGlbUrl }: Avatar3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  // Copie synchronisée de `state` en ref pour éviter de recréer toute la scène WebGL quand l'état change
  const stateRef = useRef<AvatarState>(state);
  stateRef.current = state;
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let disposed = false;
    setLoading(true);

    const scene = new THREE.Scene();

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 480;
    // Focale portrait (FOV 26°) évitant la déformation grand-angle du visage
    const camera = new THREE.PerspectiveCamera(26, width / height, 0.05, 50);
    camera.position.set(0, 0.15, 3.6);

    // Renderer WebGL léger calibré pour les GPU intégrés de PC modestes et les smartphones
    const isMobile = window.innerWidth < 768;
    const renderer = new THREE.WebGLRenderer({
      antialias: !isMobile,
      alpha: true,
      powerPreference: "high-performance",
    });
    // Résolution réduite (0.75x sur mobile, 1x sur bureau) pour éviter toute surcharge GPU concurrente à l'audio
    renderer.setPixelRatio(isMobile ? 0.75 : 1);
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.LinearToneMapping;
    renderer.toneMappingExposure = 1.05;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // Éclairage studio 2 points économique (1 lumière hémisphérique douce + 1 directionnelle chaude)
    const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x334155, 1.35);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.45);
    keyLight.position.set(1.6, 2.4, 2.6);
    scene.add(keyLight);

    const avatarRoot = new THREE.Group();
    scene.add(avatarRoot);

    let glbLoaded = false;
    const morphs: Record<string, MorphRef[]> = {};
    let headBone: THREE.Object3D | null = null;
    let neckBone: THREE.Object3D | null = null;
    let spine2Bone: THREE.Object3D | null = null;
    // Mémorisation des rotations de repos du squelette pour y superposer des oscillations relatives
    const restRot = {
      head: new THREE.Euler(),
      neck: new THREE.Euler(),
      spine2: new THREE.Euler(),
    };

    /**
     * Prépare le modèle GLTF chargé : indexation des blendshapes, optimisation du rendu,
     * correction de la T-pose des bras et cadrage portrait automatique sur la tête.
     */
    const mountGltf = (gltf: GLTF) => {
      if (disposed) return;
      const model = gltf.scene;
      avatarRoot.add(model);

      // 1. Collecte tous les morph targets ARKit et masque les maillages bas du corps invisibles en plan buste
      model.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          if (/shoes|pants|shorts|legs/i.test(mesh.name)) {
            mesh.visible = false;
            return;
          }
          // Désactive le frustum culling afin d'éviter la disparition d'un maillage skinné lors d'une rotation d'os
          mesh.frustumCulled = false;
          if (mesh.morphTargetDictionary && mesh.morphTargetInfluences) {
            addMorphMap(morphs, mesh, mesh.morphTargetDictionary);
          }
        }
      });

      // 2. Relaxation procédurale des bras depuis la T-pose standard (Avaturn / Mixamo) le long du torse
      const leftArm = model.getObjectByName("LeftArm");
      const rightArm = model.getObjectByName("RightArm");
      const leftForeArm = model.getObjectByName("LeftForeArm");
      const rightForeArm = model.getObjectByName("RightForeArm");
      const leftShoulder = model.getObjectByName("LeftShoulder");
      const rightShoulder = model.getObjectByName("RightShoulder");

      if (leftShoulder) leftShoulder.rotation.x += 0.08;
      if (rightShoulder) rightShoulder.rotation.x += 0.08;
      if (leftArm) {
        leftArm.rotation.x += 1.24;
        leftArm.rotation.z += 0.06;
      }
      if (rightArm) {
        rightArm.rotation.x += 1.24;
        rightArm.rotation.z -= 0.06;
      }
      if (leftForeArm) {
        leftForeArm.rotation.x += 0.14;
        leftForeArm.rotation.y -= 0.12;
      }
      if (rightForeArm) {
        rightForeArm.rotation.x += 0.14;
        rightForeArm.rotation.y += 0.12;
      }

      // 3. Mise en cache des os Head / Neck / Spine2 et de leurs angles de repos
      headBone = model.getObjectByName("Head") || null;
      neckBone = model.getObjectByName("Neck") || null;
      spine2Bone = model.getObjectByName("Spine2") || null;
      if (headBone) restRot.head.copy(headBone.rotation);
      if (neckBone) restRot.neck.copy(neckBone.rotation);
      if (spine2Bone) restRot.spine2.copy(spine2Bone.rotation);

      // 4. Cadrage portrait tête-et-épaules centré sur l'os Head (avec repli sur la BoundingBox pour GLB génériques)
      model.updateMatrixWorld(true);
      if (headBone) {
        const headPos = new THREE.Vector3();
        headBone.getWorldPosition(headPos);
        camera.fov = 26;
        camera.position.set(headPos.x, headPos.y + 0.05, headPos.z + 1.1);
        camera.lookAt(headPos.x, headPos.y + 0.01, headPos.z);
        camera.updateProjectionMatrix();
      } else {
        const box = new THREE.Box3().setFromObject(model);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        const topY = box.max.y - size.y * 0.14;
        camera.fov = 26;
        camera.position.set(center.x, topY, center.z + size.y * 0.58);
        camera.lookAt(center.x, topY - size.y * 0.03, center.z);
        camera.updateProjectionMatrix();
      }

      // Léger sourire neutre de base pour une posture accueillante
      setMorph(morphs, "mouthSmileLeft", 0.12);
      setMorph(morphs, "mouthSmileRight", 0.12);
      glbLoaded = true;
      setLoading(false);
    };

    const loader = new GLTFLoader();
    if (customGlbUrl) {
      // Charge un avatar personnalisé uploadé par l'utilisateur via URL.createObjectURL
      loader.load(customGlbUrl, mountGltf, undefined, () => setLoading(false));
    } else {
      preloadDefaultAvatar();
      defaultAvatarPromise?.then((buffer) => {
        if (disposed || !buffer) {
          setLoading(false);
          return;
        }
        // Copie `buffer.slice(0)` indispensable car `loader.parse` peut détacher l'ArrayBuffer : préserve le cache RAM
        loader.parse(buffer.slice(0), "/", mountGltf, () => setLoading(false));
      });
    }

    // Adapte dynamiquement le ratio d'aspect WebGL quand le panneau de transcription s'ouvre/se ferme
    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 480;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(container);

    // Limitation FPS : 50 ms (20 FPS) sur mobile et 33 ms (30 FPS) sur PC pour réserver du CPU au pipeline audio temps réel
    const frameBudgetMs = isMobile ? 50 : 33;
    let rafId = 0;
    let lastFrameMs = 0;
    let smoothedLevel = 0;
    let wasSpeaking = false;
    let lastBlink = 0;
    let nextBlink = 2.4;
    const clock = new THREE.Clock();

    /**
     * Boucle de rendu temps réel synchronisée sur l'horloge Three.js et l'amplitude audio RMS.
     */
    const animate = (nowMs: number) => {
      rafId = requestAnimationFrame(animate);
      // Saute les frames excédentaires pour respecter le budget FPS (20 ou 30 FPS)
      if (nowMs - lastFrameMs < frameBudgetMs) return;
      lastFrameMs = nowMs;

      if (!glbLoaded) return;

      const t = clock.getElapsedTime();
      const currentState = stateRef.current;

      // Lissage asymétrique (attaque rapide 0.45 / relâchement doux 0.25) de l'amplitude RMS pour éviter les saccades labiales
      const rawLevel = Math.min(1, audioLevelRef.current * 3.0);
      smoothedLevel += (rawLevel - smoothedLevel) * (rawLevel > smoothedLevel ? 0.45 : 0.25);
      const speaking = smoothedLevel > 0.03;

      // Mise à jour des morph targets ARKit uniquement pendant la parole ou lors du retour au repos (économie CPU)
      if (speaking || wasSpeaking) {
        // Modulation multi-fréquences simulant l'articulation syllabique et l'alternance des voyelles (A/O/E)
        const syllableWave = 0.65 + 0.35 * Math.sin(t * 15.5);
        const vowelWaveA = 0.5 + 0.5 * Math.sin(t * 8.3);
        const vowelWaveO = 0.5 + 0.5 * Math.cos(t * 6.7);
        const jaw = speaking ? Math.min(0.75, smoothedLevel * 0.85 * syllableWave) : 0;

        setMorph(morphs, "jawOpen", jaw);
        setMorph(morphs, "mouthOpen", jaw * 0.65);
        setMorph(morphs, "viseme_aa", jaw * 0.55 * vowelWaveA);
        setMorph(morphs, "viseme_O", speaking ? smoothedLevel * 0.35 * vowelWaveO : 0);
        setMorph(morphs, "viseme_E", speaking ? smoothedLevel * 0.28 * (1 - vowelWaveO) : 0);
        setMorph(morphs, "mouthFunnel", speaking ? smoothedLevel * 0.22 * vowelWaveO : 0);
        setMorph(morphs, "mouthLowerDownLeft", jaw * 0.22);
        setMorph(morphs, "mouthLowerDownRight", jaw * 0.22);

        // Micro-expressions faciales accompagnant la parole (léger sourire et haussement des sourcils)
        const smile = 0.12 + (speaking ? smoothedLevel * 0.14 : 0);
        setMorph(morphs, "mouthSmileLeft", smile);
        setMorph(morphs, "mouthSmileRight", smile);
        setMorph(morphs, "browInnerUp", speaking ? smoothedLevel * 0.16 : 0.03);
        wasSpeaking = speaking;
      }

      // Clignement naturel des paupières : courbe sinusoïdale de 150 ms espacée aléatoirement toutes les 2,8 à 5,2 s
      let blink = 0;
      if (t > nextBlink) {
        const elapsed = t - nextBlink;
        if (elapsed < 0.15) {
          blink = Math.sin((elapsed / 0.15) * Math.PI);
        } else {
          nextBlink = t + 2.8 + Math.random() * 2.4;
        }
      }
      if (blink > 0 || lastBlink > 0) {
        setMorph(morphs, "eyeBlinkLeft", blink);
        setMorph(morphs, "eyeBlinkRight", blink);
        setMorph(morphs, "eyesClosed", blink * 0.85);
        lastBlink = blink;
      }

      // Animation organique : respiration lente sur Spine2 et mouvements subtils du cou/tête (inclinaison en mode thinking)
      if (spine2Bone) {
        spine2Bone.rotation.x = restRot.spine2.x + Math.sin(t * 1.35) * 0.014;
      }
      if (neckBone) {
        neckBone.rotation.y = restRot.neck.y + Math.sin(t * 0.55) * 0.03;
      }
      if (headBone) {
        const talkNod = speaking ? Math.sin(t * 4.2) * 0.028 * smoothedLevel : 0;
        const thinkTilt = currentState === "thinking" ? 0.055 : Math.sin(t * 0.4) * 0.022;
        headBone.rotation.x = restRot.head.x + Math.sin(t * 0.8) * 0.016 + talkNod;
        headBone.rotation.y = restRot.head.y + Math.sin(t * 0.65) * 0.04;
        headBone.rotation.z = restRot.head.z + thinkTilt;
      }

      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    // Nettoyage complet à la fermeture de l'appel vidéo (évite toute fuite de mémoire GPU/WebGL)
    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.dispose();
    };
  }, [audioLevelRef, customGlbUrl]);

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="h-full w-full" />
      {loading && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-[#9b9b9b]">
          Chargement de l&apos;avatar 3D...
        </div>
      )}
    </div>
  );
}

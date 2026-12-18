"""Chiffrement au repos des données sensibles (tickets MCP et historiques de chat) via DPAPI ou Fernet.

Rôle dans MaintiDoc/SIMANDOC :
    Couche cryptographique de protection des données au repos (statut : actif cœur). Assure
    qu'aucun titre/description de ticket de maintenance ni aucun message de conversation n'est
    écrit en clair dans les bases SQLite locales (`maintenance_mcp.sqlite3`, `chat_history.sqlite3`).

Position dans l'architecture et la feuille de route :
    - Étape 5 : chiffrement natif Windows DPAPI des champs texte créés par le serveur MCP.
    - Étape 7 : support portable Linux/Docker Compose via une clé symétrique Fernet injectée
      en tant que secret monté (`MAINTIDOC_STORAGE_KEY_FILE`, ex. `/run/secrets/storage_key`).

Fichiers appelants :
    - `src/maintidoc/mcp_server.py` (chiffrement/déchiffrement des titres et descriptions de tickets)
    - `src/maintidoc/chat_store.py` (chiffrement/déchiffrement des titres, textes et payloads de chat)
    - `tests/test_policy.py` (vérification du chiffrement Fernet et de la non-lisibilité brute en SQLite)

Dépendances :
    - `ctypes` + `ctypes.wintypes` (bibliothèque standard) : appels directs aux DLL système Windows
      `crypt32.dll` (DPAPI) et `kernel32.dll` (`LocalFree`) sans installer `pywin32`.
    - `cryptography.fernet.Fernet` (import paresseux) : chiffrement authentifié AES-128-CBC +
      HMAC-SHA256 pour les déploiements hors Windows ou avec gestion de clé dédiée.

Principales fonctionnalités :
    - Sélection automatique du moteur cryptographique (`_cipher`) : Fernet si clé configurée,
      sinon Windows DPAPI, sinon refus explicite hors Windows (fail-closed, jamais de clair).
    - API minimaliste `encrypt_text(str) -> bytes` et `decrypt_text(bytes) -> str`.

Moment d'intervention dans le cycle de vie :
    À chaque écriture et lecture des colonnes BLOB chiffrées dans les bases SQLite de tickets
    et d'historique de conversations.
"""
# Interface FFI (Foreign Function Interface) standard pour appeler l'API Win32 DPAPI sans dépendance tierce.
import ctypes
from ctypes import wintypes
# Détection de la plateforme (`os.name == "nt"`) et lecture de `MAINTIDOC_STORAGE_KEY_FILE`.
import os
from pathlib import Path


def _cipher():
    """Retourne un objet `Fernet` si une clé de déploiement est configurée, ou `None` pour DPAPI Windows.

    Justification technique (Fernet vs DPAPI) :
        - **Fernet** (`MAINTIDOC_STORAGE_KEY_FILE`) : chiffrement symétrique authentifié
          (AES-128-CBC + HMAC-SHA256 + IV aléatoire), portable sur Linux/Docker/CI et compatible
          avec les Docker secrets. Prioritaire dès que la variable d'environnement est définie.
        - **DPAPI** (`CryptProtectData` sous Windows) : clé dérivée automatiquement du profil
          utilisateur Windows hébergeant le service (zéro fichier de clé à gérer sur un poste de démo).
          Attention : DPAPI protège le stockage au repos, il ne remplace pas les droits RBAC MaintiDoc.

    Exceptions :
        RuntimeError : si aucune clé Fernet n'est fournie sur un système non-Windows (principe
        *fail-closed* : refuse de stocker en clair).
    """
    key_file = os.environ.get("MAINTIDOC_STORAGE_KEY_FILE")
    if key_file:
        # Import paresseux : évite de charger la bibliothèque C `cryptography` si DPAPI suffit sous Windows.
        from cryptography.fernet import Fernet

        return Fernet(Path(key_file).read_bytes().strip())
    if os.name != "nt":
        raise RuntimeError("MAINTIDOC_STORAGE_KEY_FILE est requis pour le stockage hors Windows.")
    return None


class Blob(ctypes.Structure):
    """Structure C équivalente à `DATA_BLOB` (`CRYPTOAPI_BLOB`) attendue par Windows `crypt32.dll`.

    Champs :
        length (DWORD) : taille du tampon mémoire en octets (`cbData`).
        data (c_void_p) : pointeur brut vers les octets (`pbData`).
    """
    _fields_ = [("length", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _transform(value: bytes, *, decrypt: bool) -> bytes:
    """Chiffre ou déchiffre un tampon d'octets via l'API Windows DPAPI (`crypt32.dll`).

    Paramètres :
        value (bytes) : octets en clair (si `decrypt=False`) ou chiffrés DPAPI (si `decrypt=True`).
        decrypt (bool) : sélectionne `CryptUnprotectData` (`True`) ou `CryptProtectData` (`False`).

    Retour :
        bytes : résultat transformé, copié dans un objet `bytes` Python avant libération native.

    Exceptions :
        OSError (`ctypes.WinError`) : si l'appel Win32 échoue (ex. mauvais compte Windows ou BLOB altéré).

    Sécurité mémoire :
        Le bloc `finally` appelle systématiquement `kernel32.LocalFree(result.data)` pour libérer
        la mémoire allouée par `crypt32.dll` et éviter toute fuite mémoire native.
    """
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    # Déclaration explicite des prototypes C (indispensable en 64 bits pour éviter la troncature des pointeurs).
    operation.argtypes = (ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob))
    operation.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = (ctypes.c_void_p,)
    kernel32.LocalFree.restype = ctypes.c_void_p
    storage = ctypes.create_string_buffer(value)
    source = Blob(len(value), ctypes.addressof(storage))
    result = Blob()
    # Drapeau 1 = CRYPTPROTECT_UI_FORBIDDEN : interdit toute boîte de dialogue interactive en mode serveur.
    # La clé maître appartient au compte Windows qui exécute le service.
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.length)
    finally:
        # Libération obligatoire du tampon alloué par Windows (Win32 LocalAlloc).
        kernel32.LocalFree(result.data)


def encrypt_text(value: str) -> bytes:
    """Encode une chaîne UTF-8 et la chiffre pour un stockage sûr en colonne SQLite `BLOB`.

    Paramètres :
        value (str) : texte en clair (titre/description de ticket, message de chat, JSON).

    Retour :
        bytes : texte chiffré (jeton Fernet authentifié ou BLOB DPAPI).

    Appelants :
        `src/maintidoc/mcp_server.py`, `src/maintidoc/chat_store.py`.
    """
    data = value.encode("utf-8")
    cipher = _cipher()
    return cipher.encrypt(data) if cipher else _transform(data, decrypt=False)


def decrypt_text(value: bytes) -> str:
    """Déchiffre un BLOB SQLite et restitue la chaîne UTF-8 d'origine.

    Paramètres :
        value (bytes) : octets chiffrés produits par `encrypt_text`.

    Retour :
        str : texte déchiffré en UTF-8.

    Exceptions :
        InvalidToken (Fernet), OSError (DPAPI) ou UnicodeDecodeError si la donnée est corrompue
        ou si la clé ne correspond pas.

    Appelants :
        `src/maintidoc/mcp_server.py`, `src/maintidoc/chat_store.py`.
    """
    cipher = _cipher()
    return (cipher.decrypt(value) if cipher else _transform(value, decrypt=True)).decode("utf-8")

"""
Client LLM agnostique du fournisseur (Partie 4).

Deux fournisseurs sont pris en charge :

  * **ollama** (défaut) : modèle local type Llama 3.1, gratuit, sans clé API et
    sans donnée qui sort de la machine. C'est l'option à privilégier pour un
    projet bancaire, même pédagogique : les métadonnées de transaction ne
    quittent pas l'infrastructure.
  * **openai** : tout endpoint compatible OpenAI (OpenAI, vLLM, Groq, Together).

Un mode dégradé par gabarit prend le relais si aucun LLM n'est joignable, afin
que la démonstration ne s'interrompe pas pendant la soutenance.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

REQUEST_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))


class LLMUnavailable(RuntimeError):
    """Levée quand aucun fournisseur n'est joignable."""


def _post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    """POST JSON minimaliste, sans dépendance externe."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMUnavailable(f"HTTP {exc.code} de {url} : {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMUnavailable(f"Connexion impossible à {url} : {exc}") from exc


def _call_ollama(system: str, user: str, temperature: float) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    result = _post_json(f"{OLLAMA_BASE_URL}/api/chat", payload)
    return result["message"]["content"].strip()


def _call_openai(system: str, user: str, temperature: float) -> str:
    if not OPENAI_API_KEY:
        raise LLMUnavailable("OPENAI_API_KEY absente de l'environnement.")
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    result = _post_json(
        f"{OPENAI_BASE_URL}/chat/completions",
        payload,
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
    )
    return result["choices"][0]["message"]["content"].strip()


def generate(system: str, user: str, temperature: float = 0.3) -> str:
    """
    Appelle le LLM configuré.

    La température est basse par défaut (0.3) : on veut une reformulation
    fidèle et reproductible d'un diagnostic, pas de la créativité. Sur un
    courrier bancaire, la variabilité est un défaut.
    """
    if PROVIDER == "ollama":
        return _call_ollama(system, user, temperature)
    if PROVIDER in ("openai", "compatible"):
        return _call_openai(system, user, temperature)
    raise LLMUnavailable(f"Fournisseur inconnu : {PROVIDER!r}")


def is_available() -> bool:
    """Teste la disponibilité du fournisseur avant de lancer la démonstration."""
    try:
        if PROVIDER == "ollama":
            with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=5):
                return True
        return bool(OPENAI_API_KEY)
    except Exception:
        return False

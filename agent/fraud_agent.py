#!/usr/bin/env python3
"""
Partie 4 - Agent IA et Génération de Réponses (GenAI)
======================================================
Agent déclenché lorsqu'une transaction est marquée comme frauduleuse par le
modèle Spark. Il réalise les trois tâches demandées par le sujet :

  1. récupérer les métadonnées de la transaction et le motif du score de
     risque (collection MongoDB `fraud_alerts`, alimentée par score_and_alert.py) ;
  2. générer une explication vulgarisée pour le conseiller bancaire ;
  3. rédiger un email automatique personnalisé pour le client final, lui
     demandant de valider l'opération via son application, sur un ton
     rassurant et sécuritaire.

Utilisation :
    # Traiter les 3 alertes les plus fortes depuis MongoDB
    python fraud_agent.py --top 3

    # Traiter une alerte précise
    python fraud_agent.py --transaction-id 7f3a...

    # Démonstration autonome, sans MongoDB ni Spark
    python fraud_agent.py --demo

Deux partis pris à défendre
---------------------------
**Le LLM ne diagnostique pas, il rédige.** Le diagnostic est produit par
risk_analysis.py à partir des valeurs réelles de la transaction et des
importances de variables du Random Forest. Le LLM reçoit ce diagnostic déjà
constitué. Sans cette séparation, il produirait une justification plausible
mais fabriquée, ce qui est inacceptable pour motiver le blocage d'un paiement.

**L'email ne contient aucun lien ni aucune pièce jointe.** C'est une règle
anti-hameçonnage : un message qui invite à cliquer habitue le client à faire
exactement ce que les fraudeurs exploitent. Le client est systématiquement
renvoyé vers son application, qu'il ouvre lui-même. L'agent n'y déroge pas,
et la consigne est inscrite dans le prompt système.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import llm_client
from risk_analysis import RiskAssessment, analyse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] agent: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://{u}:{p}@{h}:{port}/?authSource=admin".format(
        u=os.getenv("MONGO_USER", "fraudadmin"),
        p=os.getenv("MONGO_PASSWORD", "changeme"),
        h=os.getenv("MONGO_HOST", "localhost"),
        port=os.getenv("MONGO_PORT", "27017"),
    ),
)
MONGO_DB = os.getenv("MONGO_DB", "fraud_datalab")
ALERT_COLLECTION = os.getenv("ALERT_COLLECTION", "fraud_alerts")
MODEL_METRICS = os.getenv("PATH_MODEL_METRICS", "./models/metrics.json")

BANK_NAME = os.getenv("BANK_NAME", "Banque Hexagone")
SUPPORT_PHONE = os.getenv("SUPPORT_PHONE", "01 88 88 32 90")


# =============================================================================
# Prompts
# =============================================================================
SYSTEM_ANALYST = f"""Tu es l'assistant d'une cellule de lutte contre la fraude \
de {BANK_NAME}. Tu t'adresses à un conseiller bancaire, pas à un data scientist.

Règles strictes :
- Tu expliques UNIQUEMENT à partir des facteurs de risque qui te sont fournis. \
Tu n'en inventes aucun autre et tu n'extrapoles pas de motif qui n'est pas listé.
- Tu n'emploies aucun terme technique de machine learning : pas de "modèle", \
"score", "features", "random forest", "probabilité". Tu traduis en langage métier.
- Tu restes factuel et mesuré. Une alerte est un soupçon à vérifier, jamais une \
accusation établie.
- Tu écris en français, sans tirets longs, avec des phrases courtes.
- Tu produis entre 4 et 7 lignes, puis une ligne "Action recommandée :"."""

SYSTEM_CLIENT_EMAIL = f"""Tu rédiges un email de {BANK_NAME} à un client dont une \
opération vient d'être suspendue par sécurité.

Règles strictes et non négociables :
- Ton rassurant et sécuritaire. Le client ne doit pas paniquer : son argent est \
protégé, rien n'est perdu, c'est une vérification de routine.
- Tu n'accuses jamais le client et tu ne parles jamais de "fraude avérée".
- INTERDICTION ABSOLUE d'inclure un lien, une URL, un bouton ou une pièce jointe. \
Tu demandes au client d'ouvrir LUI-MEME son application bancaire habituelle. \
C'est une règle anti-hameçonnage : un vrai message de banque ne fait jamais cliquer.
- Tu ne demandes JAMAIS de code, de mot de passe, de numéro de carte ni de \
données personnelles, et tu rappelles au client que la banque ne les demandera jamais.
- Tu ne détailles pas les mécanismes de détection : le client n'a pas à savoir \
comment la fraude est repérée.
- Tu mentionnes le montant, le type d'opération et la date, pour que le client \
reconnaisse l'opération.
- Français correct, pas de tirets longs, 150 à 220 mots.
- Structure : objet, salutation, corps, marche à suivre numérotée, signature.
- Tu termines en indiquant le numéro d'assistance {SUPPORT_PHONE}."""


def build_analyst_prompt(assessment: RiskAssessment) -> str:
    return (
        "Voici une opération suspendue par la cellule antifraude.\n\n"
        f"{assessment.to_prompt_context()}\n\n"
        "Rédige l'explication destinée au conseiller qui va traiter ce dossier. "
        "Dis-lui en langage simple ce qui a attiré l'attention sur cette "
        "opération, et ce qu'il doit faire."
    )


def build_client_email_prompt(assessment: RiskAssessment) -> str:
    tx = assessment.transaction
    type_fr = {
        "TRANSFER": "un virement",
        "CASH_OUT": "un retrait d'espèces",
        "PAYMENT": "un paiement",
        "DEBIT": "un prélèvement",
        "CASH_IN": "un dépôt",
    }.get(tx.get("type", ""), "une opération")

    amount = f"{float(tx.get('amount', 0)):,.2f}".replace(",", " ").replace(".", ",")
    date = str(tx.get("event_timestamp", "aujourd'hui"))[:16]

    return (
        "Rédige l'email à destination du client final.\n\n"
        f"Opération concernée : {type_fr} de {amount} EUR, le {date}.\n"
        f"Référence à citer : {assessment.transaction_id[:8].upper()}\n"
        f"Statut : opération suspendue, en attente de validation par le client.\n\n"
        "Rappel : aucun lien, aucune pièce jointe. Le client doit ouvrir son "
        "application bancaire lui-même."
    )


# =============================================================================
# Mode dégradé (gabarits)
# =============================================================================
def fallback_analyst(assessment: RiskAssessment) -> str:
    """Explication par gabarit si aucun LLM n'est joignable."""
    lines = [
        f"Opération suspendue, référence {assessment.transaction_id[:8].upper()}.",
        f"Décision automatique : {assessment.decision}.",
        "",
        "Ce qui a attiré l'attention :",
    ]
    for f in assessment.factors[:4]:
        lines.append(f"  - {f.label} : {f.detail}")
    lines += [
        "",
        "Action recommandée : contacter le client pour confirmer qu'il est bien "
        "à l'origine de cette opération avant toute levée de la suspension.",
    ]
    return "\n".join(lines)


def fallback_client_email(assessment: RiskAssessment) -> str:
    """Email par gabarit si aucun LLM n'est joignable."""
    tx = assessment.transaction
    amount = f"{float(tx.get('amount', 0)):,.2f}".replace(",", " ").replace(".", ",")
    ref = assessment.transaction_id[:8].upper()
    return f"""Objet : Vérification d'une opération sur votre compte (réf. {ref})

Bonjour,

Par précaution, nous avons suspendu une opération de {amount} EUR effectuée sur
votre compte. Votre argent est en sécurité et aucun montant n'a été débité.

Cette vérification est une mesure de routine. Il vous suffit de confirmer que
vous êtes bien à l'origine de cette opération.

Marche à suivre :
1. Ouvrez vous-même votre application {BANK_NAME} depuis votre téléphone.
2. Rendez-vous dans la rubrique Opérations à valider.
3. Confirmez ou refusez l'opération portant la référence {ref}.

Si vous ne reconnaissez pas cette opération, refusez-la dans l'application et
appelez-nous au {SUPPORT_PHONE}.

Pour votre sécurité, nous ne vous demanderons jamais par email ou par téléphone
votre mot de passe, vos codes de validation ou votre numéro de carte.

Le service sécurité de {BANK_NAME}
"""


# =============================================================================
# Sources de données
# =============================================================================
def load_feature_importances() -> dict[str, float]:
    """Charge les importances apprises par le Random Forest (Partie 3)."""
    path = Path(MODEL_METRICS)
    if not path.exists():
        log.warning("metrics.json introuvable (%s) : tri des facteurs par gravité "
                    "seule.", path)
        return {}
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return {d["feature"]: d["importance"] for d in data.get("feature_importances", [])}


def fetch_alerts(top: int, transaction_id: str | None) -> list[dict[str, Any]]:
    """Lit les alertes depuis le Data Lab MongoDB."""
    try:
        from pymongo import MongoClient
    except ImportError:
        log.error("pymongo absent. Installez : pip install -r agent/requirements.txt")
        return []

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    coll = client[MONGO_DB][ALERT_COLLECTION]

    if transaction_id:
        doc = coll.find_one({"transaction_id": transaction_id})
        return [doc] if doc else []
    return list(coll.find().sort("fraud_score", -1).limit(top))


def demo_alert() -> dict[str, Any]:
    """
    Transaction frauduleuse type, pour démontrer l'agent sans lancer le cluster.

    Elle reproduit la signature complète du scénario PaySim : compte vidé,
    incohérence de solde des deux côtés, destinataire sans historique.
    """
    return {
        "transaction_id": "a3f91c7e-4b22-4d81-9f0e-77c2e1d5b8a4",
        "step": 212,
        "type": "TRANSFER",
        "amount": 184_320.47,
        "nameOrig": "C1420398871",
        "oldbalanceOrg": 184_320.47,
        "newbalanceOrig": 0.0,
        "nameDest": "C2039481002",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "errorBalanceOrig": 0.0,
        "errorBalanceDest": 184_320.47,
        "amount_zscore_account": 6.8,
        "drains_account": 1,
        "dest_was_empty": 1,
        "is_merchant": 0,
        "hour_of_day": 3,
        "event_timestamp": "2026-11-26T03:14:22",
        "fraud_score": 0.9412,
        "ground_truth_fraud": 1,
    }


# =============================================================================
# Traitement d'une alerte
# =============================================================================
def process(alert: dict[str, Any], importances: dict[str, float],
            use_llm: bool) -> dict[str, str]:
    """Exécute les trois tâches de l'agent sur une alerte."""
    score = float(alert.get("fraud_score", 0.0))

    # Tâche 1 : métadonnées et motif du score, calculés de façon déterministe.
    assessment = analyse(alert, score, importances)

    print("\n" + "=" * 78)
    print(f"ALERTE {assessment.transaction_id[:8].upper()}  |  "
          f"score {score:.1%}  |  {assessment.decision}")
    print("=" * 78)
    print("\n[1] METADONNEES ET MOTIF DU SCORE DE RISQUE")
    print("-" * 78)
    print(assessment.to_prompt_context())

    # Tâches 2 et 3 : génération par le LLM.
    if use_llm:
        try:
            explanation = llm_client.generate(
                SYSTEM_ANALYST, build_analyst_prompt(assessment), temperature=0.3
            )
            email = llm_client.generate(
                SYSTEM_CLIENT_EMAIL, build_client_email_prompt(assessment),
                temperature=0.4,
            )
        except llm_client.LLMUnavailable as exc:
            log.warning("LLM indisponible (%s), bascule sur les gabarits.", exc)
            explanation = fallback_analyst(assessment)
            email = fallback_client_email(assessment)
    else:
        explanation = fallback_analyst(assessment)
        email = fallback_client_email(assessment)

    print("\n[2] EXPLICATION POUR LE CONSEILLER BANCAIRE")
    print("-" * 78)
    print(explanation)

    print("\n[3] EMAIL AU CLIENT FINAL")
    print("-" * 78)
    print(email)

    # Contrôle automatique de la règle anti-hameçonnage. Un LLM peut dériver
    # malgré la consigne : on vérifie plutôt que de faire confiance.
    forbidden = ("http://", "https://", "www.", "cliquez ici", "cliquer ici")
    hits = [t for t in forbidden if t in email.lower()]
    if hits:
        log.warning(
            "L'email généré contient un motif interdit %s. Il doit être rejeté "
            "et régénéré avant tout envoi réel.", hits,
        )
    print()

    return {
        "transaction_id": assessment.transaction_id,
        "decision": assessment.decision,
        "advisor_explanation": explanation,
        "client_email": email,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Agent GenAI d'explication des alertes de fraude."
    )
    parser.add_argument("--top", type=int, default=3,
                        help="Nombre d'alertes à traiter (défaut : 3)")
    parser.add_argument("--transaction-id", type=str, default=None,
                        help="Traiter une transaction précise")
    parser.add_argument("--demo", action="store_true",
                        help="Démonstration sans MongoDB ni Spark")
    parser.add_argument("--no-llm", action="store_true",
                        help="Forcer les gabarits, sans appel au LLM")
    parser.add_argument("--output", type=str, default=None,
                        help="Écrire les résultats dans un fichier JSON")
    args = parser.parse_args()

    use_llm = not args.no_llm and llm_client.is_available()
    if not use_llm and not args.no_llm:
        log.warning(
            "Aucun LLM joignable (fournisseur %s). Lancez `ollama serve` puis "
            "`ollama pull %s`, ou renseignez OPENAI_API_KEY. "
            "La démonstration continue avec les gabarits.",
            llm_client.PROVIDER, llm_client.OLLAMA_MODEL,
        )
    elif use_llm:
        log.info("LLM actif : fournisseur %s", llm_client.PROVIDER)

    importances = load_feature_importances()

    if args.demo:
        alerts = [demo_alert()]
    else:
        alerts = fetch_alerts(args.top, args.transaction_id)
        if not alerts:
            log.error(
                "Aucune alerte dans %s.%s. Lancez score_and_alert.py, ou "
                "utilisez --demo.", MONGO_DB, ALERT_COLLECTION,
            )
            return 1

    log.info("Traitement de %d alerte(s).", len(alerts))
    results = [process(a, importances, use_llm) for a in alerts]

    if args.output:
        Path(args.output).write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        log.info("Résultats écrits : %s", args.output)

    return 0


if __name__ == "__main__":
    sys.exit(main())

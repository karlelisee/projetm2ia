"""
Analyse de risque déterministe (Partie 4).

Ce module est volontairement séparé de l'appel au LLM, et c'est le choix
d'architecture central de la Partie 4.

Le diagnostic est produit ici, en Python, à partir des valeurs réelles de la
transaction et des importances de variables apprises par le Random Forest. Le
LLM n'intervient qu'ensuite, pour mettre ce diagnostic en mots.

Pourquoi cette séparation
-------------------------
Si l'on envoyait la transaction brute au LLM en lui demandant « explique
pourquoi c'est frauduleux », il inventerait une justification plausible mais
sans lien avec ce que le modèle a réellement regardé. Sur un sujet bancaire,
une explication inventée est inacceptable : elle serait présentée à un client
et à un analyste comme le motif d'un blocage.

Ici, le LLM reçoit une liste de facteurs déjà établis et sa seule liberté est
la formulation. C'est la différence entre un assistant de rédaction et un
oracle, et c'est ce qui rend le dispositif défendable en conformité.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RiskFactor:
    """Un motif de risque constaté, avec son libellé métier."""
    code: str
    label: str
    detail: str
    severity: str  # "haute", "moyenne", "faible"
    model_importance: float = 0.0


@dataclass
class RiskAssessment:
    """Diagnostic complet d'une transaction."""
    transaction_id: str
    score: float
    decision: str
    factors: list[RiskFactor] = field(default_factory=list)
    transaction: dict[str, Any] = field(default_factory=dict)

    def to_prompt_context(self) -> str:
        """Sérialise le diagnostic pour l'injecter dans le prompt du LLM."""
        lines = [
            f"Identifiant de transaction : {self.transaction_id}",
            f"Type d'opération : {self.transaction.get('type')}",
            f"Montant : {_fmt(float(self.transaction.get('amount', 0) or 0))} EUR",
            f"Score de risque du modèle : {self.score:.1%}",
            f"Décision automatique : {self.decision}",
            "",
            "Facteurs de risque constatés, par ordre d'importance :",
        ]
        for i, f in enumerate(self.factors, 1):
            lines.append(f"{i}. [{f.severity}] {f.label} - {f.detail}")
        if not self.factors:
            lines.append("Aucun facteur de risque majeur isolé.")
        return "\n".join(lines)


# Seuils de décision. Ils sont volontairement explicites et non codés en dur
# dans le modèle : en production ils sont arbitrés par la conformité, qui
# arbitre entre gêne client (faux positifs) et pertes (faux négatifs).
THRESHOLD_BLOCK = 0.85
THRESHOLD_REVIEW = 0.50


def _fmt(value: float) -> str:
    """Formate un montant à la française."""
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def analyse(transaction: dict[str, Any], score: float,
            importances: dict[str, float] | None = None) -> RiskAssessment:
    """
    Construit le diagnostic à partir des valeurs de la transaction.

    Chaque règle correspond à une variable réellement utilisée par le modèle
    (voir NUMERIC_FEATURES dans train_fraud_model.py). L'importance apprise par
    le Random Forest sert à trier les facteurs : on expose en premier ce qui a
    réellement pesé dans la décision.
    """
    importances = importances or {}
    factors: list[RiskFactor] = []

    amount = float(transaction.get("amount", 0) or 0)
    old_orig = float(transaction.get("oldbalanceOrg", 0) or 0)
    new_orig = float(transaction.get("newbalanceOrig", 0) or 0)
    old_dest = float(transaction.get("oldbalanceDest", 0) or 0)
    new_dest = float(transaction.get("newbalanceDest", 0) or 0)
    ttype = transaction.get("type", "")
    is_merchant = int(transaction.get("is_merchant", 0) or 0)

    # --- Compte vidé ---------------------------------------------------------
    if old_orig > 0 and amount >= old_orig * 0.99:
        factors.append(RiskFactor(
            code="DRAINS_ACCOUNT",
            label="Vidage intégral du compte",
            detail=(
                f"L'opération mobilise {_fmt(amount)} EUR sur un solde de "
                f"{_fmt(old_orig)} EUR, soit la quasi-totalité du compte. "
                "Les opérations légitimes laissent presque toujours un reliquat."
            ),
            severity="haute",
            model_importance=importances.get("drains_account", 0.0),
        ))

    # --- Incohérence comptable côté émetteur ---------------------------------
    error_orig = round(old_orig - amount - new_orig, 2)
    if abs(error_orig) > 0.01:
        factors.append(RiskFactor(
            code="BALANCE_ERROR_ORIG",
            label="Incohérence du solde émetteur",
            detail=(
                f"Le solde après opération devrait être de "
                f"{_fmt(old_orig - amount)} EUR, il est de {_fmt(new_orig)} EUR "
                f"(écart de {_fmt(abs(error_orig))} EUR)."
            ),
            severity="haute",
            model_importance=importances.get("errorBalanceOrig", 0.0),
        ))

    # --- Incohérence comptable côté destinataire -----------------------------
    error_dest = round(old_dest + amount - new_dest, 2)
    if abs(error_dest) > 0.01 and not is_merchant:
        factors.append(RiskFactor(
            code="BALANCE_ERROR_DEST",
            label="Incohérence du solde destinataire",
            detail=(
                f"Le compte destinataire aurait dû être crédité à "
                f"{_fmt(old_dest + amount)} EUR, il affiche {_fmt(new_dest)} EUR."
            ),
            severity="moyenne",
            model_importance=importances.get("errorBalanceDest", 0.0),
        ))

    # --- Destinataire inactif ------------------------------------------------
    if old_dest == 0 and not is_merchant:
        factors.append(RiskFactor(
            code="DEST_EMPTY",
            label="Compte destinataire sans historique de solde",
            detail=(
                "Le compte bénéficiaire présentait un solde nul avant "
                "l'opération, motif fréquent des comptes relais utilisés pour "
                "faire transiter des fonds."
            ),
            severity="moyenne",
            model_importance=importances.get("dest_was_empty", 0.0),
        ))

    # --- Écart au comportement habituel du compte ----------------------------
    zscore = float(transaction.get("amount_zscore_account", 0) or 0)
    if abs(zscore) >= 3:
        factors.append(RiskFactor(
            code="AMOUNT_OUTLIER",
            label="Montant atypique pour ce compte",
            detail=(
                f"Le montant s'écarte de {abs(zscore):.1f} écarts-types de la "
                "moyenne habituelle des opérations de ce compte."
            ),
            severity="haute" if abs(zscore) >= 5 else "moyenne",
            model_importance=importances.get("amount_zscore_account", 0.0),
        ))

    # --- Type d'opération ----------------------------------------------------
    if ttype in ("TRANSFER", "CASH_OUT"):
        factors.append(RiskFactor(
            code="RISKY_TYPE",
            label=f"Type d'opération à risque ({ttype})",
            detail=(
                "Les virements et les retraits d'espèces sont les deux canaux "
                "par lesquels transite la totalité de la fraude observée."
            ),
            severity="faible",
            model_importance=importances.get("amount", 0.0),
        ))

    # --- Horaire inhabituel --------------------------------------------------
    hour = transaction.get("hour_of_day")
    if hour is not None and 1 <= int(hour) <= 5:
        factors.append(RiskFactor(
            code="UNUSUAL_HOUR",
            label="Horaire inhabituel",
            detail=f"Opération initiée à {int(hour)} h, en dehors des plages d'activité usuelles.",
            severity="faible",
            model_importance=importances.get("hour_of_day", 0.0),
        ))

    # Tri par importance réelle du modèle, puis par gravité : l'analyste voit
    # d'abord ce qui a effectivement déclenché l'alerte.
    severity_rank = {"haute": 0, "moyenne": 1, "faible": 2}
    factors.sort(key=lambda f: (-f.model_importance, severity_rank[f.severity]))

    if score >= THRESHOLD_BLOCK:
        decision = "BLOQUEE - validation client requise"
    elif score >= THRESHOLD_REVIEW:
        decision = "SUSPENDUE - revue par un analyste"
    else:
        decision = "AUTORISEE - sous surveillance"

    return RiskAssessment(
        transaction_id=str(transaction.get("transaction_id", "inconnu")),
        score=score,
        decision=decision,
        factors=factors,
        transaction=transaction,
    )

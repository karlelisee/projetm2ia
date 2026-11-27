#!/usr/bin/env python3
"""
Partie 1 - Collecte
===================
Producteur Kafka simulant un flux de transactions bancaires au format JSON.

Deux modes, pilotés par la variable d'environnement PRODUCER_MODE :

  * paysim    : rejoue ligne à ligne le dataset PaySim de Kaggle
                (https://www.kaggle.com/datasets/ealaxi/paysim1)
  * synthetic : génère des transactions à la volée en reproduisant les
                caractéristiques statistiques de PaySim. Aucun téléchargement
                nécessaire, ce qui rend le projet reproductible immédiatement.

Les deux modes émettent exactement le même schéma, si bien que les jobs Spark
en aval sont strictement identiques quel que soit le mode choisi.

Schéma du message (JSON) :
    step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
    nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud,
    transaction_id, event_time

`transaction_id` et `event_time` sont des ajouts au schéma PaySim d'origine :
le premier sert de clé de partitionnement Kafka et de clé de jointure avec
l'agent IA (Partie 4), le second porte le temps d'événement nécessaire aux
fenêtres temporelles de Spark Structured Streaming (Partie 1).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "transactions")
PRODUCER_MODE = os.getenv("PRODUCER_MODE", "synthetic").lower()
PAYSIM_CSV = os.getenv("PAYSIM_CSV", "/opt/data/PS_20174392719_1491204439457_log.csv")
EVENTS_PER_SECOND = float(os.getenv("EVENTS_PER_SECOND", "50"))
FRAUD_RATE = float(os.getenv("FRAUD_RATE", "0.012"))
MAX_EVENTS = int(os.getenv("MAX_EVENTS", "0"))  # 0 = illimité
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] producer: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# PaySim ne contient que ces cinq types d'opération.
TRANSACTION_TYPES = ["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"]

# Distribution observée dans PaySim (approximée).
TYPE_WEIGHTS = [0.338, 0.351, 0.219, 0.084, 0.008]

# Fait de domaine important : dans PaySim, la fraude n'apparaît QUE sur
# TRANSFER et CASH_OUT. Le scénario est toujours le même : le fraudeur vide le
# compte par un TRANSFER vers un compte mule, puis effectue un CASH_OUT.
FRAUD_TYPES = ["TRANSFER", "CASH_OUT"]

_running = True


def _handle_sigterm(signum: int, frame: Any) -> None:
    """Arrêt propre sur docker stop / Ctrl+C."""
    global _running
    log.info("Signal %s reçu, arrêt du producteur.", signum)
    _running = False


signal.signal(signal.SIGTERM, _handle_sigterm)
signal.signal(signal.SIGINT, _handle_sigterm)


# -----------------------------------------------------------------------------
# Connexion Kafka
# -----------------------------------------------------------------------------
def build_producer(retries: int = 30, delay: int = 5) -> KafkaProducer:
    """
    Crée le producteur Kafka en réessayant tant que le broker n'est pas prêt.

    Le healthcheck Docker couvre déjà ce cas, mais une reprise explicite évite
    un crash si le conteneur Kafka redémarre pendant la démonstration.
    """
    for attempt in range(1, retries + 1):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
                # acks=1 : compromis débit/durabilité adapté à une démonstration.
                # En production sur un flux financier on passerait à acks="all".
                acks=1,
                linger_ms=20,          # micro-batching : moins d'appels réseau
                compression_type="gzip",
                retries=5,
            )
            log.info("Connecté au broker Kafka %s", KAFKA_BOOTSTRAP)
            return producer
        except NoBrokersAvailable:
            log.warning(
                "Broker indisponible (tentative %d/%d), nouvel essai dans %ds",
                attempt, retries, delay,
            )
            time.sleep(delay)
    raise RuntimeError(f"Impossible de joindre Kafka sur {KAFKA_BOOTSTRAP}")


# -----------------------------------------------------------------------------
# Mode 1 : rejeu du dataset PaySim
# -----------------------------------------------------------------------------
def stream_from_paysim(path: str) -> Iterator[dict]:
    """
    Lit le CSV PaySim en flux (sans le charger en mémoire : 6,3 M de lignes).

    Le fichier est relu en boucle pour que la démonstration puisse tourner
    indéfiniment.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset PaySim introuvable : {path}\n"
            "Téléchargez-le sur https://www.kaggle.com/datasets/ealaxi/paysim1 "
            "et placez le CSV dans ./data/, ou basculez PRODUCER_MODE=synthetic."
        )

    while _running:
        with csv_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if not _running:
                    return
                yield {
                    "step": int(row["step"]),
                    "type": row["type"],
                    "amount": round(float(row["amount"]), 2),
                    "nameOrig": row["nameOrig"],
                    "oldbalanceOrg": round(float(row["oldbalanceOrg"]), 2),
                    "newbalanceOrig": round(float(row["newbalanceOrig"]), 2),
                    "nameDest": row["nameDest"],
                    "oldbalanceDest": round(float(row["oldbalanceDest"]), 2),
                    "newbalanceDest": round(float(row["newbalanceDest"]), 2),
                    "isFraud": int(row["isFraud"]),
                    "isFlaggedFraud": int(row["isFlaggedFraud"]),
                }
        log.info("Fin du CSV atteinte, rejeu depuis le début.")


# -----------------------------------------------------------------------------
# Mode 2 : générateur synthétique
# -----------------------------------------------------------------------------
class SyntheticGenerator:
    """
    Génère des transactions reproduisant les propriétés de PaySim utiles au
    projet :

      * cohérence comptable (newbalance = oldbalance -/+ amount) ;
      * soldes nuls chez les marchands (nameDest commençant par 'M') ;
      * fraude limitée à TRANSFER et CASH_OUT ;
      * scénario de fraude en deux temps (vidage puis retrait) ;
      * un petit nombre de comptes mules recevant beaucoup de transferts, ce
        qui crée les "hubs" que Gephi doit faire ressortir en Partie 2.
    """

    def __init__(self, n_customers: int = 20_000, n_merchants: int = 2_000,
                 n_mules: int = 25, seed: int = RANDOM_SEED) -> None:
        self.rng = random.Random(seed)
        self.customers = [f"C{self.rng.randint(10**8, 10**10)}" for _ in range(n_customers)]
        self.merchants = [f"M{self.rng.randint(10**8, 10**10)}" for _ in range(n_merchants)]
        # Les mules sont un sous-ensemble restreint de comptes clients : ce sont
        # elles qui formeront les hubs du graphe de blanchiment.
        self.mules = [f"C{self.rng.randint(10**8, 10**10)}" for _ in range(n_mules)]
        self.balances: dict[str, float] = {}
        self.step = 1
        self.emitted = 0
        # File des CASH_OUT frauduleux à émettre après un TRANSFER frauduleux.
        self.pending_cashouts: list[dict] = []

    def _balance_of(self, account: str) -> float:
        """Solde courant d'un compte, initialisé paresseusement."""
        if account not in self.balances:
            # Log-normale : beaucoup de petits soldes, quelques très gros.
            self.balances[account] = round(self.rng.lognormvariate(8.5, 1.3), 2)
        return self.balances[account]

    def _next_step(self) -> int:
        """PaySim indexe le temps en heures de simulation."""
        self.emitted += 1
        if self.emitted % 500 == 0:
            self.step += 1
        return self.step

    def _legit(self) -> dict:
        ttype = self.rng.choices(TRANSACTION_TYPES, weights=TYPE_WEIGHTS, k=1)[0]
        orig = self.rng.choice(self.customers)
        old_orig = self._balance_of(orig)

        if ttype == "PAYMENT":
            dest = self.rng.choice(self.merchants)
            amount = round(min(old_orig, self.rng.lognormvariate(7.2, 1.0)), 2)
        elif ttype == "CASH_IN":
            dest = self.rng.choice(self.merchants)
            amount = round(self.rng.lognormvariate(8.0, 1.1), 2)
        elif ttype == "DEBIT":
            dest = self.rng.choice(self.merchants)
            amount = round(min(old_orig, self.rng.lognormvariate(6.5, 0.9)), 2)
        else:  # TRANSFER ou CASH_OUT légitimes
            dest = self.rng.choice(self.customers)
            amount = round(min(old_orig, self.rng.lognormvariate(8.8, 1.2)), 2)

        if ttype == "CASH_IN":
            new_orig = round(old_orig + amount, 2)
        else:
            new_orig = round(max(0.0, old_orig - amount), 2)
        self.balances[orig] = new_orig

        # Convention PaySim : les soldes des marchands ne sont pas renseignés.
        if dest.startswith("M"):
            old_dest = new_dest = 0.0
        else:
            old_dest = self._balance_of(dest)
            new_dest = round(old_dest + amount, 2)
            self.balances[dest] = new_dest

        return {
            "step": self._next_step(),
            "type": ttype,
            "amount": amount,
            "nameOrig": orig,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "nameDest": dest,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": 0,
            "isFlaggedFraud": 0,
        }

    def _fraud(self) -> dict:
        """
        Scénario de fraude : le compte victime est intégralement vidé vers un
        compte mule. Le CASH_OUT correspondant est mis en file et émis juste
        après, ce qui reproduit la séquence observée dans PaySim.
        """
        victim = self.rng.choice(self.customers)
        mule = self.rng.choice(self.mules)
        old_orig = self._balance_of(victim)
        # Signature caractéristique : amount == oldbalanceOrg, solde final nul.
        amount = round(old_orig, 2)
        self.balances[victim] = 0.0
        old_dest = self._balance_of(mule)
        new_dest = round(old_dest + amount, 2)
        self.balances[mule] = new_dest

        step = self._next_step()

        # Le retrait qui suivra le transfert.
        self.pending_cashouts.append({
            "step": step,
            "type": "CASH_OUT",
            "amount": amount,
            "nameOrig": mule,
            "oldbalanceOrg": new_dest,
            "newbalanceOrig": round(max(0.0, new_dest - amount), 2),
            "nameDest": self.rng.choice(self.merchants),
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
            "isFraud": 1,
            # PaySim ne lève ce drapeau que sur les transferts > 200 000.
            "isFlaggedFraud": 1 if amount > 200_000 else 0,
        })

        return {
            "step": step,
            "type": "TRANSFER",
            "amount": amount,
            "nameOrig": victim,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": 0.0,
            "nameDest": mule,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": 1,
            "isFlaggedFraud": 1 if amount > 200_000 else 0,
        }

    def __iter__(self) -> Iterator[dict]:
        while _running:
            if self.pending_cashouts:
                yield self.pending_cashouts.pop(0)
            elif self.rng.random() < FRAUD_RATE:
                yield self._fraud()
            else:
                yield self._legit()


# -----------------------------------------------------------------------------
# Boucle principale
# -----------------------------------------------------------------------------
def main() -> int:
    log.info(
        "Démarrage | mode=%s topic=%s débit=%.0f msg/s",
        PRODUCER_MODE, KAFKA_TOPIC, EVENTS_PER_SECOND,
    )

    if PRODUCER_MODE == "paysim":
        source: Iterator[dict] = stream_from_paysim(PAYSIM_CSV)
    elif PRODUCER_MODE == "synthetic":
        source = iter(SyntheticGenerator())
    else:
        log.error("PRODUCER_MODE invalide : %r (attendu 'paysim' ou 'synthetic')",
                  PRODUCER_MODE)
        return 2

    producer = build_producer()
    interval = 1.0 / EVENTS_PER_SECOND if EVENTS_PER_SECOND > 0 else 0.0
    sent = fraud_sent = 0
    t_start = time.monotonic()

    try:
        for tx in source:
            if not _running:
                break

            tx["transaction_id"] = str(uuid.uuid4())
            tx["event_time"] = datetime.now(timezone.utc).isoformat()

            # Clé = compte émetteur : toutes les transactions d'un même compte
            # atterrissent dans la même partition, ce qui préserve leur ordre.
            producer.send(KAFKA_TOPIC, key=tx["nameOrig"], value=tx)

            sent += 1
            fraud_sent += tx["isFraud"]

            if sent % 1000 == 0:
                elapsed = time.monotonic() - t_start
                log.info(
                    "%d messages envoyés | %d fraudes (%.3f%%) | %.1f msg/s réels",
                    sent, fraud_sent, 100 * fraud_sent / sent, sent / max(elapsed, 1e-9),
                )

            if MAX_EVENTS and sent >= MAX_EVENTS:
                log.info("MAX_EVENTS=%d atteint, arrêt.", MAX_EVENTS)
                break

            if interval:
                time.sleep(interval)
    finally:
        log.info("Vidage du buffer Kafka...")
        producer.flush(timeout=30)
        producer.close(timeout=10)
        log.info("Terminé. Total : %d messages, dont %d frauduleux.", sent, fraud_sent)

    return 0


if __name__ == "__main__":
    sys.exit(main())

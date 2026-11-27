#!/usr/bin/env python3
"""
Liaison Partie 3 -> Partie 4 : scoring et génération des alertes
=================================================================
Applique le modèle Random Forest entraîné aux transactions du Data Lake et
écrit les transactions suspectes dans la collection MongoDB `fraud_alerts`.

C'est cette collection que l'agent GenAI consomme : le sujet demande que
l'agent se déclenche « lorsqu'une transaction est marquée comme frauduleuse
par le modèle Spark », ce script est ce marquage.

Lancement :
    docker exec -it spark-master spark-submit \
        --master spark://spark-master:7077 \
        --packages org.mongodb.spark:mongo-spark-connector_2.12:10.3.0 \
        /opt/jobs/score_and_alert.py

Le seuil d'alerte est paramétrable (ALERT_THRESHOLD). Il ne vaut pas 0,5 par
défaut : sur une classe à 0,13 %, le seuil naturel du classifieur produit trop
de faux positifs pour une cellule antifraude. Le réglage du seuil est un
arbitrage métier entre le coût d'un analyste et le coût d'une fraude non
détectée, pas un paramètre technique.
"""

from __future__ import annotations

import logging
import os
import sys

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from common import MONGO_DB, PATH_MODEL, PATH_TRANSACTIONS, get_spark
from train_fraud_model import FRAUD_TYPES, engineer_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] scoring: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.50"))
ALERT_COLLECTION = os.getenv("ALERT_COLLECTION", "fraud_alerts")


def main() -> int:
    spark = get_spark("FraudDetection-Scoring", with_mongo=True)

    log.info("Chargement du modèle : %s", PATH_MODEL)
    try:
        model = PipelineModel.load(PATH_MODEL)
    except Exception as exc:
        log.error("Modèle introuvable (%s). Lancez d'abord train_fraud_model.py.", exc)
        return 1

    df = spark.read.parquet(PATH_TRANSACTIONS).filter(F.col("type").isin(FRAUD_TYPES))
    if df.rdd.isEmpty():
        log.error("Aucune transaction à scorer dans le Data Lake.")
        return 1

    featured = engineer_features(df)
    scored = model.transform(featured)

    # `probability` est un Vector ; on extrait la probabilité de la classe 1.
    extract_p1 = F.udf(lambda v: float(v[1]) if v is not None else 0.0, DoubleType())

    alerts = (
        scored
        .withColumn("fraud_score", extract_p1(F.col("probability")))
        .filter(F.col("fraud_score") >= ALERT_THRESHOLD)
        .select(
            "transaction_id", "step", "type", "amount",
            "nameOrig", "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest",
            "errorBalanceOrig", "errorBalanceDest",
            "amount_to_balance_ratio", "amount_zscore_account",
            "drains_account", "dest_was_empty", "is_merchant", "hour_of_day",
            "event_timestamp",
            F.round("fraud_score", 4).alias("fraud_score"),
            # Vérité terrain : conservée pour mesurer la qualité des alertes en
            # démonstration. Elle n'existe évidemment pas en production.
            F.col("isFraud").alias("ground_truth_fraud"),
        )
        .withColumn("alert_status", F.lit("NEW"))
        .withColumn("created_at", F.current_timestamp())
        .orderBy(F.col("fraud_score").desc())
    )

    count = alerts.count()
    total = scored.count()
    log.info("%d alertes générées sur %d transactions scorées (seuil %.2f, %.3f %%).",
             count, total, ALERT_THRESHOLD, 100 * count / max(total, 1))

    if count:
        true_pos = alerts.filter(F.col("ground_truth_fraud") == 1).count()
        log.info("Dont %d réellement frauduleuses : précision des alertes %.1f %%.",
                 true_pos, 100 * true_pos / count)

        (
            alerts.write
            .format("mongodb")
            .mode("overwrite")
            .option("database", MONGO_DB)
            .option("collection", ALERT_COLLECTION)
            .save()
        )
        log.info("Alertes écrites dans %s.%s", MONGO_DB, ALERT_COLLECTION)

        log.info("Les 5 alertes les plus fortes :")
        alerts.select("transaction_id", "type", "amount", "fraud_score",
                      "ground_truth_fraud").show(5, truncate=False)

    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

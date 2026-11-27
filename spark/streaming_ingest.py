#!/usr/bin/env python3
"""
Partie 1 - Streaming, Stockage et Analyse de flux
=================================================
Job Spark Structured Streaming qui :

  1. consomme le topic Kafka `transactions` ;
  2. transforme les données à la volée (typage, nettoyage) ;
  3. les persiste dans le Data Lake HDFS au format Parquet ;
  4. calcule en parallèle des métriques temps réel :
       - volume de transactions par minute,
       - montant total par type d'opération.

Lancement (depuis l'hôte) :
    docker exec -it spark-master spark-submit \
        --master spark://spark-master:7077 \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
        /opt/jobs/streaming_ingest.py

Choix d'architecture notables
-----------------------------
* **Parquet plutôt que CSV ou JSON** : format colonne compressé. Les requêtes
  des Parties 2 et 3 ne lisent que quelques colonnes sur des millions de
  lignes ; Parquet évite de lire le reste et divise le volume sur disque par
  un facteur 5 à 10 face au JSON brut.

* **Partitionnement par `ingest_date` et `type`** : le partition pruning permet
  à Spark d'ignorer des répertoires entiers. La Partie 3 ne s'intéresse qu'aux
  TRANSFER et CASH_OUT (seuls types frauduleux dans PaySim) et saute donc
  directement les trois autres.

* **Deux requêtes de streaming distinctes** : la persistance et les métriques
  ont des exigences opposées. La première veut de gros fichiers et tolère la
  latence ; la seconde veut des fenêtres courtes. Les séparer permet de régler
  indépendamment leur `trigger` et leur mode de sortie.

* **`append` pour les données, `complete` pour les métriques** : Parquet ne
  supporte que l'append. Les métriques agrégées sont relues entièrement à
  chaque micro-batch, ce que seul le mode `complete` autorise.
"""

from __future__ import annotations

import logging
import sys

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from common import (
    KAFKA_BOOTSTRAP,
    KAFKA_TOPIC,
    PATH_CHECKPOINT_METRICS,
    PATH_CHECKPOINT_TX,
    PATH_METRICS,
    PATH_TRANSACTIONS,
    TRANSACTION_SCHEMA,
    clean_transactions,
    get_spark,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] streaming: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# Fenêtre d'analyse de flux demandée par le sujet.
METRICS_WINDOW = "1 minute"

# Tolérance aux messages en retard. Au-delà, l'événement est ignoré et Spark
# peut libérer l'état de la fenêtre correspondante : sans watermark, l'état
# d'un job de streaming croît indéfiniment jusqu'à saturer la mémoire.
WATERMARK_DELAY = "2 minutes"


def read_kafka_stream(spark) -> DataFrame:
    """Ouvre le flux Kafka et désérialise la charge utile JSON."""
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", KAFKA_TOPIC)
        # `latest` : la démonstration part du flux courant. Passer à `earliest`
        # pour rejouer tout l'historique conservé par le broker.
        .option("startingOffsets", "latest")
        # Plafond par micro-batch : évite qu'un redémarrage après une longue
        # interruption ne déclenche un batch gigantesque.
        .option("maxOffsetsPerTrigger", 20_000)
        .option("failOnDataLoss", "false")
        .load()
    )

    # La valeur Kafka est un tableau d'octets : on la décode puis on applique
    # le schéma explicite défini dans common.py.
    return (
        raw
        .selectExpr("CAST(value AS STRING) AS json_payload",
                    "timestamp AS kafka_timestamp")
        .select(
            F.from_json("json_payload", TRANSACTION_SCHEMA).alias("tx"),
            F.col("kafka_timestamp"),
        )
        .select("tx.*", "kafka_timestamp")
    )


def start_datalake_sink(df: DataFrame):
    """
    Requête 1 : persistance dans le Data Lake HDFS au format Parquet.

    Le trigger de 30 secondes est un compromis classique : plus court, on crée
    une multitude de petits fichiers (le "small files problem" qui dégrade
    autant HDFS que les lectures Spark ultérieures) ; plus long, la fraîcheur
    du Data Lake se dégrade.
    """
    return (
        df.writeStream
        .format("parquet")
        .option("path", PATH_TRANSACTIONS)
        .option("checkpointLocation", PATH_CHECKPOINT_TX)
        .partitionBy("ingest_date", "type")
        .outputMode("append")
        .trigger(processingTime="30 seconds")
        .queryName("datalake_sink")
        .start()
    )


def build_stream_metrics(df: DataFrame) -> DataFrame:
    """
    Métriques temps réel exigées par le sujet :
      - volume de transactions par minute,
      - montant total par type.

    Les deux sont calculées dans une seule agrégation fenêtrée groupée par
    (fenêtre, type). Le volume par minute s'obtient en sommant les lignes
    d'une même fenêtre, ce que fait la vue d'affichage plus bas.
    """
    return (
        df
        .withWatermark("event_timestamp", WATERMARK_DELAY)
        .groupBy(
            F.window("event_timestamp", METRICS_WINDOW).alias("time_window"),
            F.col("type"),
        )
        .agg(
            F.count("*").alias("tx_count"),
            F.round(F.sum("amount"), 2).alias("total_amount"),
            F.round(F.avg("amount"), 2).alias("avg_amount"),
            F.round(F.max("amount"), 2).alias("max_amount"),
            F.sum("isFraud").alias("fraud_count"),
            F.approx_count_distinct("nameOrig").alias("distinct_senders"),
        )
        .select(
            F.col("time_window.start").alias("window_start"),
            F.col("time_window.end").alias("window_end"),
            "type",
            "tx_count",
            "total_amount",
            "avg_amount",
            "max_amount",
            "fraud_count",
            "distinct_senders",
            F.round(
                100 * F.col("fraud_count") / F.col("tx_count"), 3
            ).alias("fraud_rate_pct"),
        )
    )


def start_metrics_console_sink(metrics: DataFrame):
    """
    Requête 2 : affichage des métriques en console.

    C'est ce flux que l'on filme pour la démonstration vidéo : il montre les
    métriques évoluer en direct à mesure que le producteur alimente Kafka.
    """
    return (
        metrics.writeStream
        .format("console")
        .outputMode("complete")
        .option("truncate", "false")
        .option("numRows", 30)
        .trigger(processingTime="20 seconds")
        .queryName("metrics_console")
        .start()
    )


def start_metrics_hdfs_sink(metrics: DataFrame):
    """
    Requête 3 : archivage des métriques dans HDFS.

    `complete` est incompatible avec le sink Parquet, d'où le passage par
    `foreachBatch` : chaque micro-batch est un DataFrame statique ordinaire que
    l'on peut écrire avec l'API batch. C'est le motif standard pour brancher un
    agrégat streaming sur un sink qui ne gère que l'append.
    """
    def write_batch(batch_df: DataFrame, batch_id: int) -> None:
        if batch_df.isEmpty():
            return
        (
            batch_df
            .withColumn("batch_id", F.lit(batch_id))
            .withColumn("window_date", F.to_date("window_start"))
            .write
            .mode("append")
            .partitionBy("window_date")
            .parquet(PATH_METRICS)
        )

    return (
        metrics.writeStream
        .foreachBatch(write_batch)
        .outputMode("complete")
        .option("checkpointLocation", PATH_CHECKPOINT_METRICS)
        .trigger(processingTime="60 seconds")
        .queryName("metrics_hdfs")
        .start()
    )


def main() -> int:
    spark = get_spark("FraudDetection-StreamingIngest")

    log.info("Lecture du topic Kafka '%s' sur %s", KAFKA_TOPIC, KAFKA_BOOTSTRAP)
    raw_stream = read_kafka_stream(spark)
    clean_stream = clean_transactions(raw_stream)

    log.info("Démarrage du sink Data Lake -> %s", PATH_TRANSACTIONS)
    q_datalake = start_datalake_sink(clean_stream)

    log.info("Démarrage des métriques de flux (fenêtre %s)", METRICS_WINDOW)
    metrics = build_stream_metrics(clean_stream)
    q_console = start_metrics_console_sink(metrics)
    q_hdfs = start_metrics_hdfs_sink(metrics)

    log.info(
        "3 requêtes actives. Spark UI : http://localhost:4040 | "
        "HDFS UI : http://localhost:9870. Ctrl+C pour arrêter."
    )

    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        log.info("Interruption demandée, arrêt des requêtes...")
        for q in (q_datalake, q_console, q_hdfs):
            q.stop()
        spark.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())

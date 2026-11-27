"""
Définitions partagées par tous les jobs Spark du projet.

Centraliser le schéma et les chemins évite les divergences entre le job de
streaming, le job graphe et le job d'entraînement : les trois lisent et
écrivent exactement les mêmes structures.
"""

from __future__ import annotations

import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

# -----------------------------------------------------------------------------
# Chemins HDFS
# -----------------------------------------------------------------------------
HDFS_BASE = os.getenv("HDFS_BASE", "hdfs://namenode:8020")

# Couche bronze : transactions nettoyées et typées, au format Parquet.
PATH_TRANSACTIONS = f"{HDFS_BASE}/datalake/bronze/transactions"

# Couche silver : métriques de flux agrégées par fenêtre temporelle.
PATH_METRICS = f"{HDFS_BASE}/datalake/silver/stream_metrics"

# Checkpoints Structured Streaming (obligatoires pour la reprise sur incident).
PATH_CHECKPOINT_TX = f"{HDFS_BASE}/checkpoints/transactions"
PATH_CHECKPOINT_METRICS = f"{HDFS_BASE}/checkpoints/metrics"

# Modèle MLlib entraîné (volume Docker local, pas HDFS : il est relu par
# l'agent Python de la Partie 4 qui tourne hors cluster).
PATH_MODEL = os.getenv("PATH_MODEL", "/opt/models/fraud_rf")
PATH_MODEL_METRICS = os.getenv("PATH_MODEL_METRICS", "/opt/models/metrics.json")

# -----------------------------------------------------------------------------
# Kafka
# -----------------------------------------------------------------------------
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "transactions")

# -----------------------------------------------------------------------------
# MongoDB (Data Lab)
# -----------------------------------------------------------------------------
MONGO_USER = os.getenv("MONGO_USER", "fraudadmin")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD", "changeme")
MONGO_HOST = os.getenv("MONGO_HOST", "mongodb")
MONGO_PORT = os.getenv("MONGO_PORT", "27017")
MONGO_DB = os.getenv("MONGO_DB", "fraud_datalab")
MONGO_URI = (
    f"mongodb://{MONGO_USER}:{MONGO_PASSWORD}@{MONGO_HOST}:{MONGO_PORT}/"
    f"?authSource=admin"
)

# -----------------------------------------------------------------------------
# Schéma du message Kafka
# -----------------------------------------------------------------------------
# Un schéma explicite est imposé plutôt qu'une inférence : en streaming
# l'inférence est impossible (le flux est infini), et en batch elle coûte une
# passe de lecture complète. C'est aussi un garde-fou : un message malformé
# produit des NULL identifiables plutôt qu'un schéma qui dérive silencieusement.
TRANSACTION_SCHEMA = StructType([
    StructField("step",            IntegerType(), True),
    StructField("type",            StringType(),  True),
    StructField("amount",          DoubleType(),  True),
    StructField("nameOrig",        StringType(),  True),
    StructField("oldbalanceOrg",   DoubleType(),  True),
    StructField("newbalanceOrig",  DoubleType(),  True),
    StructField("nameDest",        StringType(),  True),
    StructField("oldbalanceDest",  DoubleType(),  True),
    StructField("newbalanceDest",  DoubleType(),  True),
    StructField("isFraud",         IntegerType(), True),
    StructField("isFlaggedFraud",  IntegerType(), True),
    StructField("transaction_id",  StringType(),  True),
    StructField("event_time",      StringType(),  True),
])


# -----------------------------------------------------------------------------
# Session Spark
# -----------------------------------------------------------------------------
def get_spark(app_name: str, with_mongo: bool = False) -> SparkSession:
    """
    Construit la SparkSession.

    Les paquets Maven (connecteur Kafka, connecteur MongoDB) sont déclarés ici
    plutôt qu'en ligne de commande pour que `spark-submit script.py` suffise.
    Ils sont téléchargés au premier lancement puis mis en cache dans le volume
    `spark_ivy`, ce qui évite de les retélécharger à chaque exécution.
    """
    packages = ["org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1"]
    if with_mongo:
        packages.append("org.mongodb.spark:mongo-spark-connector_2.12:10.3.0")

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.jars.packages", ",".join(packages))
        .config("spark.sql.session.timeZone", "UTC")
        # Adaptive Query Execution : Spark ajuste le nombre de partitions
        # au volume réel, utile ici car les agrégats par compte sont très
        # déséquilibrés (quelques comptes mules concentrent les transferts).
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # 200 partitions par défaut est surdimensionné pour un cluster à
        # 2 cœurs : cela produirait 200 petits fichiers par écriture.
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.parquet.compression.codec", "snappy")
    )

    if with_mongo:
        builder = (
            builder
            .config("spark.mongodb.read.connection.uri", MONGO_URI)
            .config("spark.mongodb.write.connection.uri", MONGO_URI)
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


# -----------------------------------------------------------------------------
# Nettoyage et typage
# -----------------------------------------------------------------------------
def clean_transactions(df: DataFrame) -> DataFrame:
    """
    Applique le nettoyage demandé en Partie 1 (typage, nettoyage) avant
    persistance dans le Data Lake.

    Les règles :
      * `event_time` passe de chaîne ISO à timestamp (indispensable aux
        fenêtres temporelles) ;
      * les montants négatifs sont écartés : ils n'ont pas de sens métier et
        signalent un message corrompu ;
      * `is_merchant` matérialise la convention PaySim selon laquelle un
        destinataire préfixé 'M' est un marchand, dont les soldes ne sont pas
        renseignés. Sans ce drapeau, les features de solde destinataire
        seraient interprétées à tort comme des comptes vides ;
      * `hour_of_day` est dérivé de `step`, qui est un index horaire.
    """
    return (
        df
        .withColumn("event_timestamp", F.to_timestamp("event_time"))
        .withColumn("ingest_date", F.to_date("event_timestamp"))
        .withColumn("is_merchant", F.col("nameDest").startswith("M").cast("int"))
        .withColumn("hour_of_day", (F.col("step") % F.lit(24)).cast("int"))
        # Un message sans identifiant ou sans montant est inexploitable.
        .filter(F.col("transaction_id").isNotNull())
        .filter(F.col("amount").isNotNull() & (F.col("amount") >= 0))
        .filter(F.col("type").isin(
            "PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"
        ))
    )

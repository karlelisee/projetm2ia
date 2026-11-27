#!/usr/bin/env python3
"""
Partie 2 - Extraction et Visualisation (Data Lab & Gephi)
==========================================================
Job Spark batch qui :

  1. lit les transactions depuis le Data Lake HDFS ;
  2. les restructure en modèle graphe "Nodes" (comptes) / "Edges"
     (transactions agrégées) ;
  3. écrit les deux collections dans MongoDB (le Data Lab NoSQL) ;
  4. exporte deux CSV directement importables dans Gephi.

Lancement :
    docker exec -it spark-master spark-submit \
        --master spark://spark-master:7077 \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,\
org.mongodb.spark:mongo-spark-connector_2.12:10.3.0 \
        /opt/jobs/batch_graph_export.py

Choix analytiques notables
--------------------------
* **Les arêtes vers les marchands sont exclues par défaut.** Dans PaySim, tout
  PAYMENT pointe vers un marchand ; les inclure crée des hubs de degré
  gigantesque qui sont de purs artefacts commerciaux et qui écrasent le signal
  de blanchiment. Le graphe pertinent est celui des transferts de compte à
  compte. Mettre INCLUDE_MERCHANTS=1 pour les réintégrer.

* **Les arêtes sont agrégées par couple (source, destination).** Deux comptes
  qui s'échangent 40 virements donnent une seule arête de poids 40, et non 40
  arêtes parallèles que Gephi afficherait mal et compterait mal.

* **Le nombre de nœuds exportés est plafonné.** Gephi est une application de
  bureau : au-delà de quelques dizaines de milliers de nœuds, la disposition
  ForceAtlas devient inutilisable. On exporte donc le sous-graphe des comptes
  les plus actifs, qui est aussi celui où se trouvent les mules.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from common import MONGO_DB, PATH_TRANSACTIONS, get_spark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] graph: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

GEPHI_DIR = Path(os.getenv("GEPHI_DIR", "/opt/gephi_export"))
INCLUDE_MERCHANTS = os.getenv("INCLUDE_MERCHANTS", "0") == "1"
MAX_NODES = int(os.getenv("MAX_NODES", "15000"))

# Seuls ces types déplacent de l'argent entre deux comptes clients ; ce sont
# aussi les deux seuls types frauduleux dans PaySim.
GRAPH_TYPES = ["TRANSFER", "CASH_OUT"]


def load_transactions(spark) -> DataFrame:
    """
    Charge la couche bronze du Data Lake.

    Le filtre sur `type` est poussé au niveau du partitionnement : Spark ne lit
    physiquement que les répertoires TRANSFER et CASH_OUT (partition pruning).
    """
    df = spark.read.parquet(PATH_TRANSACTIONS)
    df = df.filter(F.col("type").isin(GRAPH_TYPES))
    if not INCLUDE_MERCHANTS:
        df = df.filter(F.col("is_merchant") == 0)
    return df


def build_edges(tx: DataFrame) -> DataFrame:
    """
    Construit les arêtes : un couple (émetteur, destinataire) agrégé.

    Les en-têtes `Source`, `Target`, `Type`, `Weight` sont ceux attendus par
    l'importateur CSV de Gephi, ce qui évite tout remappage manuel à l'import.
    """
    return (
        tx.groupBy(
            F.col("nameOrig").alias("Source"),
            F.col("nameDest").alias("Target"),
        )
        .agg(
            F.count("*").alias("tx_count"),
            F.round(F.sum("amount"), 2).alias("total_amount"),
            F.round(F.avg("amount"), 2).alias("avg_amount"),
            F.sum("isFraud").alias("fraud_count"),
            F.min("step").alias("first_step"),
            F.max("step").alias("last_step"),
            F.collect_set("type").alias("tx_types"),
        )
        # Gephi pondère la disposition et les métriques par "Weight". On y met
        # le nombre de transactions plutôt que le montant : le blanchiment se
        # caractérise par la répétition (smurfing), pas nécessairement par de
        # gros montants unitaires.
        .withColumn("Weight", F.col("tx_count"))
        .withColumn("Type", F.lit("Directed"))
        .withColumn("is_fraud_edge", (F.col("fraud_count") > 0).cast("int"))
        .withColumn("tx_types", F.concat_ws("|", F.col("tx_types")))
    )


def build_nodes(tx: DataFrame) -> DataFrame:
    """
    Construit les nœuds : un compte, avec ses agrégats sortants et entrants.

    Un compte peut apparaître comme émetteur, comme destinataire ou les deux.
    On calcule donc les deux profils séparément avant un `full outer join`,
    car un `inner join` perdrait tous les comptes purement receveurs, c'est à
    dire précisément les comptes mules que l'on cherche.
    """
    outgoing = tx.groupBy(F.col("nameOrig").alias("Id")).agg(
        F.count("*").alias("out_degree"),
        F.round(F.sum("amount"), 2).alias("total_sent"),
        F.sum("isFraud").alias("fraud_sent"),
        F.round(F.max("oldbalanceOrg"), 2).alias("max_balance_seen"),
    )

    incoming = tx.groupBy(F.col("nameDest").alias("Id")).agg(
        F.count("*").alias("in_degree"),
        F.round(F.sum("amount"), 2).alias("total_received"),
        F.sum("isFraud").alias("fraud_received"),
        F.approx_count_distinct("nameOrig").alias("distinct_senders"),
    )

    nodes = (
        outgoing.join(incoming, on="Id", how="full_outer")
        .fillna(0, subset=[
            "out_degree", "in_degree", "total_sent", "total_received",
            "fraud_sent", "fraud_received", "distinct_senders",
            "max_balance_seen",
        ])
        .withColumn("Label", F.col("Id"))
        .withColumn("degree", F.col("in_degree") + F.col("out_degree"))
        .withColumn("fraud_total", F.col("fraud_sent") + F.col("fraud_received"))
        .withColumn("net_flow",
                    F.round(F.col("total_received") - F.col("total_sent"), 2))
    )

    # Catégorisation métier, utilisée comme partition de couleur dans Gephi.
    #
    # "mule_suspect" encode l'heuristique classique du compte collecteur :
    # il reçoit de beaucoup d'expéditeurs distincts et renvoie presque tout.
    # Elle est volontairement indépendante du label `isFraud` : on veut
    # pouvoir confronter visuellement l'heuristique à la vérité terrain.
    nodes = nodes.withColumn(
        "category",
        F.when(F.col("Id").startswith("M"), F.lit("merchant"))
         .when(
             (F.col("distinct_senders") >= 5)
             & (F.col("total_received") > 0)
             & (F.col("total_sent") >= 0.7 * F.col("total_received")),
             F.lit("mule_suspect"),
         )
         .when(F.col("fraud_total") > 0, F.lit("fraud_involved"))
         .otherwise(F.lit("customer")),
    )

    return nodes


def write_to_mongo(df: DataFrame, collection: str) -> None:
    """Écrit une collection dans le Data Lab MongoDB."""
    (
        df.write
        .format("mongodb")
        .mode("overwrite")
        .option("database", MONGO_DB)
        .option("collection", collection)
        .save()
    )
    log.info("Collection MongoDB '%s.%s' écrite.", MONGO_DB, collection)


def export_for_gephi(nodes: DataFrame, edges: DataFrame) -> None:
    """
    Exporte deux CSV à en-têtes Gephi.

    Le sous-graphe exporté est celui des MAX_NODES comptes les plus actifs,
    puis les arêtes sont filtrées pour ne conserver que celles dont les deux
    extrémités font partie de cette sélection : un CSV d'arêtes référençant un
    nœud absent produirait des nœuds fantômes à l'import.

    La conversion en pandas est sûre ici parce que le volume est déjà borné
    par MAX_NODES. Sur un graphe non borné il faudrait écrire en CSV distribué.
    """
    GEPHI_DIR.mkdir(parents=True, exist_ok=True)

    top_nodes = nodes.orderBy(F.col("degree").desc()).limit(MAX_NODES).cache()
    kept_ids = top_nodes.select("Id")

    filtered_edges = (
        edges
        .join(kept_ids.withColumnRenamed("Id", "Source"), on="Source", how="inner")
        .join(kept_ids.withColumnRenamed("Id", "Target"), on="Target", how="inner")
    )

    nodes_pd = top_nodes.select(
        "Id", "Label", "category", "in_degree", "out_degree", "degree",
        "total_sent", "total_received", "net_flow", "distinct_senders",
        "fraud_total",
    ).toPandas()

    edges_pd = filtered_edges.select(
        "Source", "Target", "Type", "Weight",
        "tx_count", "total_amount", "avg_amount",
        "fraud_count", "is_fraud_edge", "tx_types",
    ).toPandas()

    nodes_csv = GEPHI_DIR / "nodes.csv"
    edges_csv = GEPHI_DIR / "edges.csv"
    nodes_pd.to_csv(nodes_csv, index=False)
    edges_pd.to_csv(edges_csv, index=False)

    log.info("Export Gephi : %d nœuds -> %s", len(nodes_pd), nodes_csv)
    log.info("Export Gephi : %d arêtes -> %s", len(edges_pd), edges_csv)
    top_nodes.unpersist()


def print_summary(nodes: DataFrame, edges: DataFrame) -> None:
    """Chiffres à reprendre dans le rapport technique."""
    log.info("--- Synthèse du graphe ---")
    log.info("Nœuds : %d", nodes.count())
    log.info("Arêtes : %d", edges.count())

    log.info("Répartition par catégorie :")
    nodes.groupBy("category").count().orderBy(F.col("count").desc()).show(truncate=False)

    log.info("Top 10 des comptes collecteurs (candidats mules) :")
    (
        nodes
        .filter(F.col("category") != "merchant")
        .orderBy(F.col("distinct_senders").desc(), F.col("total_received").desc())
        .select("Id", "category", "distinct_senders", "in_degree",
                "total_received", "total_sent", "fraud_total")
        .show(10, truncate=False)
    )


def main() -> int:
    spark = get_spark("FraudDetection-GraphExport", with_mongo=True)

    log.info("Lecture du Data Lake : %s", PATH_TRANSACTIONS)
    tx = load_transactions(spark).cache()
    total = tx.count()
    if total == 0:
        log.error(
            "Aucune transaction dans le Data Lake. Lancez d'abord le producteur "
            "et streaming_ingest.py, et laissez tourner au moins une minute."
        )
        return 1
    log.info("%d transactions chargées (types %s, marchands %s).",
             total, GRAPH_TYPES, "inclus" if INCLUDE_MERCHANTS else "exclus")

    edges = build_edges(tx).cache()
    nodes = build_nodes(tx).cache()

    print_summary(nodes, edges)

    log.info("Écriture dans le Data Lab MongoDB...")
    write_to_mongo(nodes, "graph_nodes")
    write_to_mongo(edges, "graph_edges")

    log.info("Export des CSV pour Gephi...")
    export_for_gephi(nodes, edges)

    log.info(
        "Terminé. Importez gephi_export/nodes.csv puis edges.csv dans Gephi "
        "(Fichier > Importer un classeur), voir docs/RAPPORT_TECHNIQUE.md."
    )
    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

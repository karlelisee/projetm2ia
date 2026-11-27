#!/usr/bin/env python3
"""
Partie 3 - Modélisation IA (Prédiction de fraude avec Spark MLlib)
===================================================================
Entraîne et compare une Régression Logistique et un Random Forest sur la
variable cible `isFraud`, puis sauvegarde le meilleur modèle et ses métriques
pour l'agent GenAI de la Partie 4.

Lancement :
    docker exec -it spark-master spark-submit \
        --master spark://spark-master:7077 \
        /opt/jobs/train_fraud_model.py

Quatre décisions méthodologiques à défendre à l'oral
-----------------------------------------------------
1. **Restriction aux TRANSFER et CASH_OUT.** Dans PaySim, la fraude n'existe
   que sur ces deux types. Entraîner sur les cinq types revient à noyer le
   modèle sous 60 % d'exemples qui ne peuvent structurellement pas être
   positifs, ce qui dégrade le rappel sans rien apporter.

2. **`isFlaggedFraud` est exclu des variables explicatives.** C'est un drapeau
   produit par le système antifraude existant, donc postérieur à la
   transaction. L'inclure crée une fuite de données : le modèle obtiendrait un
   AUC quasi parfait en apprenant à recopier une décision qui n'existe pas au
   moment où l'on doit prédire.

3. **Découpage temporel, pas aléatoire.** Le jeu est un flux chronologique.
   Un `randomSplit` placerait dans l'entraînement des transactions postérieures
   à celles du test, ce qui gonfle artificiellement le score. On coupe donc sur
   `step` : les premiers 70 % du temps servent à apprendre, les 30 % suivants
   à évaluer. C'est la seule évaluation qui reflète l'usage réel.

4. **Les agrégats par compte n'utilisent que le passé.** L'écart à la moyenne
   des transactions du compte est calculé sur une fenêtre glissante bornée à
   la transaction précédente (`unboundedPreceding` à `-1`). Une moyenne
   calculée sur tout l'historique du compte, transaction courante incluse,
   serait une seconde fuite de données, bien plus discrète que la première.

Sur les métriques
-----------------
Le taux de fraude est d'environ 0,13 %. Un modèle qui prédit systématiquement
"non frauduleux" atteint donc 99,87 % d'exactitude tout en étant parfaitement
inutile. L'exactitude est volontairement reléguée au second plan au profit du
**rappel** (quelle part des fraudes attrape-t-on ?) et de l'**AUC-PR**, qui
est la métrique de référence sur les classes très déséquilibrées.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from common import PATH_MODEL, PATH_MODEL_METRICS, PATH_TRANSACTIONS, get_spark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] train: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

FRAUD_TYPES = ["TRANSFER", "CASH_OUT"]
TRAIN_RATIO = float(os.getenv("TRAIN_RATIO", "0.7"))

NUMERIC_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
    "amount_to_balance_ratio",
    "amount_zscore_account",
    "account_tx_count_sofar",
    "drains_account",
    "dest_was_empty",
    "hour_of_day",
    "is_merchant",
]


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------
def engineer_features(df: DataFrame) -> DataFrame:
    """
    Construit les variables explicatives.

    Les deux variables les plus discriminantes sont les erreurs de solde.
    Dans une transaction légitime, la comptabilité est équilibrée :
        newbalanceOrig = oldbalanceOrg - amount
    Un écart non nul trahit une incohérence, et c'est exactement la signature
    que laisse le scénario de fraude de PaySim.
    """
    # Fenêtre par compte, ordonnée dans le temps, bornée à la transaction
    # précédente : aucune information future n'entre dans le calcul.
    past_window = (
        Window.partitionBy("nameOrig")
        .orderBy("step")
        .rowsBetween(Window.unboundedPreceding, -1)
    )

    return (
        df
        # --- Cohérence comptable côté émetteur et destinataire ---------------
        .withColumn(
            "errorBalanceOrig",
            F.round(F.col("oldbalanceOrg") - F.col("amount") - F.col("newbalanceOrig"), 2),
        )
        .withColumn(
            "errorBalanceDest",
            F.round(F.col("oldbalanceDest") + F.col("amount") - F.col("newbalanceDest"), 2),
        )
        # --- Part du solde mobilisée ----------------------------------------
        # Le +1 évite la division par zéro sur les comptes vides.
        .withColumn(
            "amount_to_balance_ratio",
            F.round(F.col("amount") / (F.col("oldbalanceOrg") + F.lit(1.0)), 4),
        )
        # Signature directe du scénario de fraude : le compte est vidé.
        .withColumn(
            "drains_account",
            (
                (F.col("amount") >= F.col("oldbalanceOrg") * 0.99)
                & (F.col("oldbalanceOrg") > 0)
            ).cast("int"),
        )
        # Un destinataire au solde initial nul est souvent un compte fraîchement
        # créé, motif récurrent des comptes mules.
        .withColumn(
            "dest_was_empty",
            ((F.col("oldbalanceDest") == 0) & (F.col("is_merchant") == 0)).cast("int"),
        )
        # --- Écart à la moyenne des transactions du compte -------------------
        .withColumn("account_mean_amount", F.avg("amount").over(past_window))
        .withColumn("account_std_amount", F.stddev("amount").over(past_window))
        .withColumn("account_tx_count_sofar", F.count("amount").over(past_window))
        .withColumn(
            "amount_zscore_account",
            F.when(
                F.col("account_std_amount").isNotNull()
                & (F.col("account_std_amount") > 0),
                F.round(
                    (F.col("amount") - F.col("account_mean_amount"))
                    / F.col("account_std_amount"),
                    4,
                ),
            ).otherwise(F.lit(0.0)),
        )
        # Un compte vu pour la première fois n'a pas d'historique : on neutralise
        # plutôt que de propager des NULL dans le VectorAssembler.
        .fillna(0.0, subset=["account_mean_amount", "account_std_amount",
                             "amount_zscore_account"])
        .fillna(0, subset=["account_tx_count_sofar"])
    )


# -----------------------------------------------------------------------------
# Découpage temporel
# -----------------------------------------------------------------------------
def temporal_split(df: DataFrame, ratio: float) -> tuple[DataFrame, DataFrame]:
    """Coupe le jeu sur l'axe du temps (`step`) et non au hasard."""
    cutoff = df.approxQuantile("step", [ratio], 0.01)[0]
    train = df.filter(F.col("step") <= cutoff)
    test = df.filter(F.col("step") > cutoff)
    log.info("Découpage temporel sur step <= %.0f", cutoff)
    return train, test


# -----------------------------------------------------------------------------
# Pipelines
# -----------------------------------------------------------------------------
def build_stages(scale: bool) -> list:
    """
    Étapes communes de préparation.

    La mise à l'échelle n'est appliquée qu'à la Régression Logistique : elle
    est sensible à l'échelle des variables (descente de gradient), alors que
    les arbres du Random Forest sont invariants par transformation monotone et
    n'y gagnent rien.
    """
    stages = [
        StringIndexer(inputCol="type", outputCol="type_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["type_idx"], outputCols=["type_ohe"],
                      handleInvalid="keep"),
        VectorAssembler(
            inputCols=NUMERIC_FEATURES + ["type_ohe"],
            outputCol="features_raw",
            handleInvalid="skip",
        ),
    ]
    if scale:
        stages.append(
            StandardScaler(inputCol="features_raw", outputCol="features",
                           withMean=False, withStd=True)
        )
    else:
        stages.append(
            VectorAssembler(inputCols=["features_raw"], outputCol="features")
        )
    return stages


def add_class_weights(df: DataFrame) -> DataFrame:
    """
    Pondération des classes pour compenser le déséquilibre.

    Sans elle, la Régression Logistique minimise sa perte en prédisant
    systématiquement la classe majoritaire et son rappel s'effondre. On donne à
    chaque classe un poids inversement proportionnel à sa fréquence.
    """
    counts = df.groupBy("isFraud").count().collect()
    total = sum(r["count"] for r in counts)
    weights = {r["isFraud"]: total / (2.0 * r["count"]) for r in counts}
    log.info("Poids de classe : %s", {k: round(v, 2) for k, v in weights.items()})

    expr = F.when(F.col("isFraud") == 1, F.lit(weights.get(1, 1.0))) \
            .otherwise(F.lit(weights.get(0, 1.0)))
    return df.withColumn("class_weight", expr)


# -----------------------------------------------------------------------------
# Évaluation
# -----------------------------------------------------------------------------
def evaluate(predictions: DataFrame, model_name: str) -> dict:
    """Calcule AUC-ROC, AUC-PR, matrice de confusion, précision, rappel, F1."""
    auc_roc = BinaryClassificationEvaluator(
        labelCol="isFraud", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    ).evaluate(predictions)

    auc_pr = BinaryClassificationEvaluator(
        labelCol="isFraud", rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    ).evaluate(predictions)

    # Matrice de confusion calculée explicitement : c'est elle que le jury veut
    # voir, et elle rend lisible l'arbitrage faux positifs / faux négatifs.
    cm = (
        predictions
        .select(
            F.sum(((F.col("isFraud") == 1) & (F.col("prediction") == 1)).cast("int")).alias("tp"),
            F.sum(((F.col("isFraud") == 0) & (F.col("prediction") == 1)).cast("int")).alias("fp"),
            F.sum(((F.col("isFraud") == 0) & (F.col("prediction") == 0)).cast("int")).alias("tn"),
            F.sum(((F.col("isFraud") == 1) & (F.col("prediction") == 0)).cast("int")).alias("fn"),
        )
        .collect()[0]
    )
    tp, fp, tn, fn = (cm["tp"] or 0), (cm["fp"] or 0), (cm["tn"] or 0), (cm["fn"] or 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    metrics = {
        "model": model_name,
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 6),
        "confusion_matrix": {
            "true_positive": tp, "false_positive": fp,
            "true_negative": tn, "false_negative": fn,
        },
    }

    log.info("--- %s ---", model_name)
    log.info("AUC-ROC %.4f | AUC-PR %.4f", auc_roc, auc_pr)
    log.info("Précision %.4f | Rappel %.4f | F1 %.4f", precision, recall, f1)
    log.info("Matrice : VP=%d FP=%d VN=%d FN=%d", tp, fp, tn, fn)
    log.info(
        "Lecture métier : %d fraudes détectées, %d manquées, "
        "%d alertes injustifiées à traiter par un analyste.", tp, fn, fp,
    )
    return metrics


def extract_feature_importances(model: PipelineModel) -> list[dict]:
    """
    Extrait l'importance des variables du Random Forest.

    Ces valeurs ne servent pas qu'au rapport : elles sont transmises à l'agent
    GenAI (Partie 4) pour qu'il justifie une alerte à partir des variables
    réellement déterminantes, et non d'une explication inventée.
    """
    rf = model.stages[-1]
    if not hasattr(rf, "featureImportances"):
        return []
    importances = rf.featureImportances.toArray()
    # Les colonnes one-hot du type viennent après les variables numériques.
    names = NUMERIC_FEATURES + [f"type_ohe_{i}"
                                for i in range(len(importances) - len(NUMERIC_FEATURES))]
    pairs = [
        {"feature": n, "importance": round(float(v), 5)}
        for n, v in zip(names, importances)
    ]
    return sorted(pairs, key=lambda d: d["importance"], reverse=True)


# -----------------------------------------------------------------------------
# Programme principal
# -----------------------------------------------------------------------------
def main() -> int:
    spark = get_spark("FraudDetection-Training")

    log.info("Lecture du Data Lake : %s", PATH_TRANSACTIONS)
    df = spark.read.parquet(PATH_TRANSACTIONS).filter(F.col("type").isin(FRAUD_TYPES))

    total = df.count()
    frauds = df.filter(F.col("isFraud") == 1).count()
    if total == 0:
        log.error("Data Lake vide. Lancez d'abord le producteur et streaming_ingest.py.")
        return 1
    if frauds == 0:
        log.error(
            "Aucune fraude dans les données : impossible d'entraîner un "
            "classifieur binaire. Laissez tourner le producteur plus longtemps."
        )
        return 1
    log.info("%d transactions, dont %d fraudes (%.4f %%).",
             total, frauds, 100 * frauds / total)

    log.info("Feature engineering...")
    featured = engineer_features(df).cache()

    train_df, test_df = temporal_split(featured, TRAIN_RATIO)
    train_df = add_class_weights(train_df).cache()
    test_df = test_df.cache()
    log.info("Entraînement : %d lignes | Test : %d lignes",
             train_df.count(), test_df.count())

    results: list[dict] = []

    # --- Modèle 1 : Régression Logistique ------------------------------------
    log.info("Entraînement de la Régression Logistique...")
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="isFraud",
        weightCol="class_weight",
        maxIter=50,
        regParam=0.01,
        elasticNetParam=0.0,   # régularisation L2 pure
    )
    lr_model = Pipeline(stages=build_stages(scale=True) + [lr]).fit(train_df)
    results.append(evaluate(lr_model.transform(test_df), "LogisticRegression"))

    # --- Modèle 2 : Random Forest --------------------------------------------
    log.info("Entraînement du Random Forest...")
    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="isFraud",
        numTrees=100,
        maxDepth=12,
        minInstancesPerNode=5,
        subsamplingRate=0.8,
        featureSubsetStrategy="sqrt",
        seed=42,
    )
    rf_model = Pipeline(stages=build_stages(scale=False) + [rf]).fit(train_df)
    rf_metrics = evaluate(rf_model.transform(test_df), "RandomForest")
    results.append(rf_metrics)

    # --- Comparaison et sélection --------------------------------------------
    # L'arbitrage se fait sur l'AUC-PR, pas sur l'exactitude : sur une classe à
    # 0,13 %, l'exactitude n'informe sur rien.
    best = max(results, key=lambda m: m["auc_pr"])
    log.info("Meilleur modèle sur l'AUC-PR : %s (%.4f)", best["model"], best["auc_pr"])

    importances = extract_feature_importances(rf_model)
    log.info("Top 8 des variables les plus déterminantes :")
    for item in importances[:8]:
        log.info("   %-28s %.5f", item["feature"], item["importance"])

    # Le Random Forest est sauvegardé quel que soit le gagnant : c'est lui qui
    # alimente l'agent de la Partie 4, car lui seul fournit des importances de
    # variables exploitables pour justifier une alerte.
    Path(PATH_MODEL).parent.mkdir(parents=True, exist_ok=True)
    rf_model.write().overwrite().save(PATH_MODEL)
    log.info("Modèle Random Forest sauvegardé : %s", PATH_MODEL)

    payload = {
        "dataset": {
            "total_transactions": total,
            "fraud_transactions": frauds,
            "fraud_rate_pct": round(100 * frauds / total, 4),
            "types_included": FRAUD_TYPES,
        },
        "split": {"strategy": "temporal", "train_ratio": TRAIN_RATIO},
        "models": results,
        "best_model": best["model"],
        "feature_importances": importances,
        "features_used": NUMERIC_FEATURES + ["type (one-hot)"],
    }
    Path(PATH_MODEL_METRICS).parent.mkdir(parents=True, exist_ok=True)
    with open(PATH_MODEL_METRICS, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    log.info("Métriques écrites : %s", PATH_MODEL_METRICS)

    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Architecture Big Data et IA Générative pour la Détection de Fraude

**École Hexagone - Validation du Bloc 1 de compétences**
Module : Big Data et IA avec Spark et Hadoop
Titre RNCP : Expert en ingénierie des données

Plateforme complète de détection de fraude bancaire en temps réel : ingestion
Kafka, Data Lake HDFS, traitement Spark, analyse de réseau sous Gephi,
modélisation MLlib et agent d'IA générative pour la communication client.

---

## Sommaire

1. [Architecture](#1-architecture)
2. [Prérequis](#2-prérequis)
3. [Démarrage rapide](#3-démarrage-rapide)
4. [Exécution pas à pas](#4-exécution-pas-à-pas)
5. [Analyse sous Gephi](#5-analyse-sous-gephi)
6. [Interfaces web](#6-interfaces-web)
7. [Structure du dépôt](#7-structure-du-dépôt)
8. [Dépannage](#8-dépannage)

---

## 1. Architecture

```
┌──────────────┐    JSON     ┌─────────┐   Structured   ┌──────────────┐
│  Producteur  │ ──────────► │  Kafka  │ ─────────────► │    Spark     │
│   PaySim /   │  50 msg/s   │ Broker  │   Streaming    │  Streaming   │
│  synthétique │             └─────────┘                └──────┬───────┘
└──────────────┘                                               │
                                                     Parquet   │  métriques
                                                   partitionné │  temps réel
                                                               ▼
                                                      ┌──────────────────┐
                                                      │   HDFS Data Lake │
                                                      │  bronze / silver │
                                                      └────────┬─────────┘
                                   ┌───────────────────────────┼──────────────────┐
                                   ▼                           ▼                  ▼
                        ┌────────────────────┐    ┌─────────────────────┐  ┌─────────────┐
                        │  Spark batch       │    │  Spark MLlib        │  │  Métriques  │
                        │  modèle graphe     │    │  LogReg vs RForest  │  │  de flux    │
                        └─────────┬──────────┘    └──────────┬──────────┘  └─────────────┘
                                  ▼                          ▼
                        ┌────────────────────┐    ┌─────────────────────┐
                        │  MongoDB Data Lab  │    │  Scoring + alertes  │
                        │  nodes / edges     │    └──────────┬──────────┘
                        └─────────┬──────────┘               ▼
                                  ▼                 ┌─────────────────────┐
                        ┌────────────────────┐      │   Agent GenAI       │
                        │  Export CSV Gephi  │      │  Llama 3 / GPT-4o   │
                        │  modularité, degré │      │  explication + mail │
                        └────────────────────┘      └─────────────────────┘
```

| Couche | Technologie | Rôle |
|---|---|---|
| Ingestion | Apache Kafka 7.6 + Zookeeper | Bus de transactions, 3 partitions |
| Data Lake | HDFS 3.2 (Namenode + Datanode) | Stockage Parquet partitionné |
| Traitement | Apache Spark 3.5 (Master + Worker) | Streaming, SQL, MLlib |
| Data Lab | MongoDB 7.0 | Graphe, alertes de fraude |
| Visualisation | Gephi (client lourd) | Modularité, centralité de degré |
| GenAI | Ollama (Llama 3.1) ou API OpenAI | Explication et rédaction |

---

## 2. Prérequis

- **Docker Desktop** avec Docker Compose v2
- **8 Go de RAM minimum** alloués à Docker (Settings > Resources)
- **20 Go d'espace disque** libre
- **Gephi 0.10+** installé sur le poste ([gephi.org](https://gephi.org/))
- Optionnel : **Ollama** pour l'agent GenAI en local

> ### Note Apple Silicon (M1 à M4)
> Les images `bde2020/hadoop-*` ne sont publiées qu'en **amd64**. Le fichier
> `docker-compose.yml` contient déjà `platform: linux/amd64` pour forcer
> l'émulation. Le cluster démarre et fonctionne, mais HDFS est sensiblement
> plus lent. Activez **Rosetta** dans Docker Desktop
> (*Settings > General > Use Rosetta for x86/amd64 emulation*) pour limiter la
> pénalité.

---

## 3. Démarrage rapide

```bash
git clone <url-du-depot> && cd fraud-detection-bigdata

# 1. Configuration
cp .env.example .env
#    Éditez .env pour changer MONGO_PASSWORD (obligatoire avant toute démo)

# 2. Démarrage du cluster (compter 3 à 5 minutes au premier lancement)
docker compose up -d --build

# 3. Vérification : les 9 services doivent être "running" / "healthy"
docker compose ps
```

Le producteur démarre automatiquement en mode `synthetic` et alimente Kafka
dès que le broker est prêt. Aucun téléchargement de dataset n'est nécessaire.

---

## 4. Exécution pas à pas

### Partie 1 - Collecte, streaming et stockage

Le producteur tourne déjà. Vérifiez le flux :

```bash
docker compose logs -f producer
```

Lancez le job de streaming, qui écrit dans HDFS et affiche les métriques
temps réel :

```bash
docker exec -it spark-master spark-submit \
  --master spark://spark-master:7077 \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
  /opt/jobs/streaming_ingest.py
```

Laissez tourner **au moins 5 minutes** pour accumuler assez de données. La
console affiche toutes les 20 secondes le volume par minute et le montant
total par type : c'est la séquence à filmer pour la démonstration.

Vérifiez l'écriture dans le Data Lake :

```bash
docker exec -it namenode hdfs dfs -du -h /datalake/bronze/transactions
docker exec -it namenode hdfs dfs -ls /datalake/bronze/transactions
```

Arrêtez le streaming avec `Ctrl+C` quand vous avez assez de volume.

### Utiliser le vrai dataset PaySim (optionnel)

```bash
# Téléchargez PS_20174392719_1491204439457_log.csv depuis
# https://www.kaggle.com/datasets/ealaxi/paysim1
mv ~/Downloads/PS_*.csv ./data/

# Puis dans .env :  PRODUCER_MODE=paysim
docker compose up -d --force-recreate producer
```

> **Sur le taux de fraude.** PaySim contient 0,13 % de fraudes. Le générateur
> synthétique est réglé plus haut (`FRAUD_RATE=0.012`, soit environ 2 % des
> messages une fois le CASH_OUT associé compté) afin qu'une démonstration de
> quelques minutes produise assez d'exemples positifs pour entraîner un
> classifieur. Pour reproduire les conditions réelles, passez en mode `paysim`
> ou abaissez `FRAUD_RATE` à `0.0007`.

### Partie 2 - Graphe et Data Lab

```bash
docker exec -it spark-master spark-submit \
  --master spark://spark-master:7077 \
  --packages org.mongodb.spark:mongo-spark-connector_2.12:10.3.0 \
  /opt/jobs/batch_graph_export.py
```

Produit :
- les collections MongoDB `graph_nodes` et `graph_edges` ;
- les fichiers `gephi_export/nodes.csv` et `gephi_export/edges.csv` ;
- la liste des comptes collecteurs candidats, à reprendre dans le rapport.

### Partie 3 - Modélisation MLlib

```bash
docker exec -it spark-master spark-submit \
  --master spark://spark-master:7077 \
  /opt/jobs/train_fraud_model.py
```

Affiche pour chaque modèle l'AUC-ROC, l'AUC-PR, la matrice de confusion, la
précision, le rappel et le F1. Écrit le modèle dans `models/fraud_rf` et les
métriques dans `models/metrics.json`.

### Liaison : scoring et alertes

```bash
docker exec -it spark-master spark-submit \
  --master spark://spark-master:7077 \
  --packages org.mongodb.spark:mongo-spark-connector_2.12:10.3.0 \
  /opt/jobs/score_and_alert.py
```

Remplit la collection MongoDB `fraud_alerts`, que l'agent consomme.

### Partie 4 - Agent GenAI

Avec un modèle local (recommandé, aucune donnée ne sort de la machine) :

```bash
ollama serve &
ollama pull llama3.1:8b

pip install -r agent/requirements.txt
python agent/fraud_agent.py --top 3
```

Avec une API compatible OpenAI, renseignez `OPENAI_API_KEY` et
`LLM_PROVIDER=openai` dans `.env`, puis exportez les variables.

Démonstration autonome, sans cluster ni LLM, utile pour répéter la soutenance :

```bash
python agent/fraud_agent.py --demo --no-llm
```

---

## 5. Analyse sous Gephi

1. **Fichier > Importer un classeur** → `gephi_export/nodes.csv`
   Type de table : **Table de nœuds**. Les colonnes `Id` et `Label` sont
   reconnues automatiquement.
2. Même opération pour `edges.csv`, type **Table de liens**.
   Cochez **Graphe orienté**.
3. **Statistiques** (panneau de droite) :
   - *Modularité* → détecte les communautés. Résolution 1.0.
   - *Degré moyen* → calcule le degré entrant et sortant.
   - *Centralité d'intermédiarité* → identifie les comptes pivots.
4. **Apparence** :
   - Nœuds > Couleur > Partition > **Modularity Class**
   - Nœuds > Taille > Classement > **In-Degree**, de 10 à 100
5. **Disposition** : *ForceAtlas 2*, cochez « Dissuader les hubs » et
   « Empêcher le recouvrement ». Laissez converger 30 à 60 secondes.
6. **Lecture** : les comptes mules apparaissent comme de gros nœuds au centre
   d'une étoile de petits nœuds. Un réseau organisé se reconnaît à une
   communauté dense et fortement connectée vers un ou deux collecteurs.

Exportez les captures d'écran dans `docs/` pour le rapport.

---

## 6. Interfaces web

| Service | URL | Usage |
|---|---|---|
| HDFS Namenode | http://localhost:9870 | Parcourir le Data Lake |
| Spark Master | http://localhost:8080 | Workers et applications |
| Spark Application | http://localhost:4040 | Jobs, stages, requêtes streaming |
| Kafka UI | http://localhost:8085 | Topics, partitions, messages |
| Mongo Express | http://localhost:8086 | Collections du Data Lab |

---

## 7. Structure du dépôt

```
fraud-detection-bigdata/
├── docker-compose.yml          Cluster complet (9 services)
├── .env.example                Variables à copier en .env
├── hadoop/
│   ├── hadoop.env              Configuration Namenode et Datanode
│   └── conf/core-site.xml      Configuration cliente Spark vers HDFS
├── producer/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── kafka_producer.py       Partie 1 - collecte
├── spark/
│   ├── common.py               Schéma, chemins, session Spark
│   ├── streaming_ingest.py     Partie 1 - streaming, stockage, métriques
│   ├── batch_graph_export.py   Partie 2 - graphe, MongoDB, Gephi
│   ├── train_fraud_model.py    Partie 3 - MLlib
│   └── score_and_alert.py      Liaison Partie 3 vers Partie 4
├── agent/
│   ├── requirements.txt
│   ├── risk_analysis.py        Diagnostic déterministe
│   ├── llm_client.py           Client Ollama / OpenAI
│   └── fraud_agent.py          Partie 4 - agent GenAI
├── docs/
│   └── RAPPORT_TECHNIQUE.md    Livrable 2
└── gephi_export/               nodes.csv et edges.csv générés
```

---

## 8. Dépannage

| Symptôme | Cause et correction |
|---|---|
| `Connection refused` sur Kafka | Le broker met 30 à 60 s à démarrer. `docker compose logs kafka` |
| Namenode en `safe mode` | `docker exec namenode hdfs dfsadmin -safemode leave` |
| `UnknownHostException: namenode` | Les conteneurs Spark n'ont pas `core-site.xml`. Vérifier le montage `./hadoop/conf` |
| Téléchargement Maven très long | Normal au premier lancement. Le volume `spark_ivy` met les JAR en cache |
| Data Lake vide | `streaming_ingest.py` n'a pas tourné assez longtemps. Compter au moins 2 min |
| `Aucune fraude dans les données` | Laisser tourner le producteur plus longtemps, ou augmenter `FRAUD_RATE` |
| Agent : `LLM indisponible` | `ollama serve` n'est pas lancé. L'agent bascule sur les gabarits |
| Conteneurs tués sur Mac | Augmenter la RAM Docker à 8 Go minimum |

Réinitialisation complète (efface HDFS et MongoDB) :

```bash
docker compose down -v
docker compose up -d --build
```

---

## Livrables

1. **Dépôt GitHub** : ce dépôt, `docker-compose.yml` et scripts Spark compris.
2. **Rapport technique** : [`docs/RAPPORT_TECHNIQUE.md`](docs/RAPPORT_TECHNIQUE.md)
3. **Démonstration** : vidéo du flux complet, de l'ingestion Kafka jusqu'à
   l'email généré par l'agent.

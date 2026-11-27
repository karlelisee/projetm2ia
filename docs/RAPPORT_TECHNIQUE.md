# Rapport technique

**Projet** : Architecture Big Data et IA Générative pour la Détection de Fraude
et l'Analyse de Réseaux Financiers
**Module** : Big Data et IA avec Spark et Hadoop
**Titre RNCP** : Expert en ingénierie des données, Bloc 1
**École Hexagone, Versailles**

| | |
|---|---|
| Binôme | *(à compléter : nom 1, nom 2)* |
| Date | *(à compléter)* |
| Dépôt | *(à compléter : URL GitHub)* |

> **À compléter avant remise.** Les sections marquées *(résultats à compléter)*
> attendent les chiffres de votre propre exécution. Les valeurs dépendent du
> volume ingéré, du mode de production retenu et de la durée du streaming :
> elles ne peuvent pas être connues à l'avance et doivent être relevées dans
> les sorties console de `train_fraud_model.py` et `batch_graph_export.py`.

---

## 1. Contexte et objectifs

La fraude aux moyens de paiement impose aux établissements financiers une
contrainte double : détecter en quelques secondes une opération anormale parmi
des millions, et justifier chaque blocage auprès d'un client et d'un régulateur.
Ces deux exigences relèvent de technologies différentes, ce que l'architecture
retenue reflète.

Le projet répond à quatre objectifs :

1. ingérer et persister un flux transactionnel continu ;
2. mettre au jour les structures de blanchiment par l'analyse de réseau ;
3. prédire le caractère frauduleux d'une transaction par apprentissage ;
4. produire automatiquement une communication intelligible, pour l'analyste
   comme pour le client.

### Jeu de données

Le dataset de référence est **PaySim** (Kaggle), simulation de 6,3 millions de
transactions de mobile money calquée sur un opérateur africain réel.

| Caractéristique | Valeur |
|---|---|
| Volume | 6 362 620 transactions |
| Période simulée | 744 pas horaires, soit 31 jours |
| Taux de fraude | environ 0,13 % |
| Types d'opération | PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT |
| Types porteurs de fraude | **TRANSFER et CASH_OUT uniquement** |

Un générateur synthétique équivalent est fourni (`PRODUCER_MODE=synthetic`),
reproduisant la cohérence comptable, la convention des comptes marchands et le
scénario de fraude en deux temps. Il rend le projet reproductible sans
téléchargement et permet de régler le taux de fraude pour des démonstrations
courtes.

---

## 2. Justification des choix d'architecture

### 2.1 Pourquoi Kafka en entrée

Un flux transactionnel est par nature non borné et irrégulier. Écrire
directement depuis le producteur vers HDFS poserait trois problèmes : le
couplage fort entre producteur et consommateur, l'absence de tampon en cas de
pic, et la perte des messages si le traitement est indisponible.

Kafka apporte le **découplage** et la **relecture**. Les offsets conservés
permettent de rejouer un historique après correction d'un bug de traitement,
sans redemander les données à la source. C'est une propriété décisive en
environnement bancaire, où l'on doit pouvoir recalculer un historique pour un
audit.

Le partitionnement est fait sur `nameOrig` : toutes les transactions d'un même
compte atterrissent dans la même partition et conservent donc leur ordre
relatif. Cet ordre est nécessaire aux variables d'historique de la Partie 3.

### 2.2 Pourquoi HDFS et Parquet

HDFS joue le rôle de Data Lake : stockage brut, peu coûteux, à schéma souple.

Le choix du format est plus structurant que celui du système de fichiers.
**Parquet** est un format colonne compressé, retenu pour trois raisons :

- **Lecture sélective.** Le job d'entraînement n'utilise qu'une douzaine de
  colonnes. En CSV ou en JSON, Spark devrait lire chaque ligne intégralement ;
  en Parquet il ne lit que les colonnes demandées.
- **Compression.** Snappy divise le volume par un facteur 5 à 10 face au JSON
  brut, pour un coût CPU de décompression faible.
- **Schéma embarqué.** Le typage est porté par le fichier, ce qui supprime
  l'inférence de schéma et ses dérives silencieuses.

Le partitionnement retenu est `ingest_date` puis `type`. Il exploite le
*partition pruning* : les Parties 2 et 3 ne s'intéressent qu'aux TRANSFER et
CASH_OUT et ignorent physiquement les répertoires des trois autres types.

### 2.3 Pourquoi Spark Structured Streaming

Spark offre un moteur unique pour le streaming, le SQL et le machine learning.
Cette unicité est le véritable argument : le même code de nettoyage sert au
flux temps réel et au traitement batch, ce qui supprime la divergence entre
chemin chaud et chemin froid caractéristique des architectures Lambda.

Le micro-batch introduit une latence de l'ordre de la seconde, acceptable ici :
une alerte de fraude se mesure en secondes, pas en microsecondes.

Deux réglages méritent d'être défendus :

- **Watermark de 2 minutes.** Sans lui, l'état des fenêtres d'agrégation croît
  sans borne jusqu'à saturer la mémoire du driver. Le watermark autorise Spark
  à clore et libérer les fenêtres anciennes.
- **Trigger de 30 secondes sur le sink Parquet.** Un trigger plus court
  produirait une multitude de petits fichiers, qui dégradent à la fois le
  Namenode HDFS (chaque fichier consomme de la mémoire de métadonnées) et les
  lectures Spark ultérieures.

### 2.4 Pourquoi MongoDB comme Data Lab

Le modèle graphe produit en Partie 2 est constitué de documents hétérogènes :
un nœud marchand ne porte pas les mêmes attributs qu'un compte client. Un
schéma relationnel imposerait soit des colonnes majoritairement nulles, soit
une normalisation coûteuse en jointures.

MongoDB accepte cette hétérogénéité sans schéma préalable, ce qui est la
définition même d'un Data Lab : un espace d'exploration, distinct du Data Lake
qui conserve la donnée brute et du futur Data Warehouse qui la modélisera.

### 2.5 Séparation des responsabilités dans l'agent GenAI

C'est le choix d'architecture le plus important de la Partie 4.

Le diagnostic de risque est produit **en Python, de façon déterministe**
(`agent/risk_analysis.py`), à partir des valeurs réelles de la transaction et
des importances de variables apprises par le Random Forest. Le LLM n'intervient
qu'ensuite, pour reformuler ce diagnostic déjà constitué.

L'alternative, qui consisterait à envoyer la transaction brute au LLM en lui
demandant d'expliquer pourquoi elle est frauduleuse, produirait une
justification plausible mais sans rapport avec ce que le modèle a réellement
observé. Dans un contexte bancaire, une explication fabriquée est inacceptable :
elle serait présentée à un analyste et à un client comme le motif d'un blocage,
et serait indéfendable devant un régulateur.

La règle s'énonce simplement : **le LLM ne diagnostique pas, il rédige.**

---

## 3. Partie 1 - Collecte, streaming et stockage

### Traitement appliqué au fil de l'eau

| Transformation | Justification |
|---|---|
| `event_time` chaîne vers timestamp | Indispensable aux fenêtres temporelles |
| Filtrage des montants négatifs ou nuls | Absence de sens métier, signale un message corrompu |
| Filtrage des `transaction_id` nuls | Un message sans identifiant est inexploitable en aval |
| Dérivation de `is_merchant` | Convention PaySim : préfixe `M`, soldes non renseignés |
| Dérivation de `hour_of_day` | `step` est un index horaire, exploité comme variable |

Le drapeau `is_merchant` est plus important qu'il n'y paraît : sans lui, les
soldes nuls des marchands seraient interprétés comme des comptes vides, ce qui
fausserait les variables de solde destinataire de la Partie 3.

### Métriques temps réel produites

- volume de transactions par minute et par type ;
- montant total, moyen et maximum par type ;
- nombre d'expéditeurs distincts (cardinalité approchée par HyperLogLog) ;
- taux de fraude observé par fenêtre.

*(Résultats à compléter : joindre une capture de la console de métriques et
indiquer le débit soutenu observé, en messages par seconde.)*

---

## 4. Partie 2 - Analyse de réseau

### Modélisation

| Élément | Définition retenue |
|---|---|
| Nœud | Un compte, client ou marchand |
| Arête | Le couple (émetteur, destinataire) **agrégé** |
| Poids | Nombre de transactions du couple |
| Orientation | Orientée, de l'émetteur vers le destinataire |

Deux décisions analytiques structurent le graphe.

**Les arêtes vers les marchands sont exclues par défaut.** Tout PAYMENT dans
PaySim pointe vers un marchand ; les conserver crée des hubs de degré
gigantesque qui sont de purs artefacts commerciaux et qui écrasent le signal de
blanchiment. Le graphe pertinent est celui des transferts de compte à compte.

**Les arêtes sont agrégées par couple.** Deux comptes échangeant quarante
virements donnent une arête de poids 40, et non quarante arêtes parallèles que
Gephi afficherait mal et que les algorithmes de centralité compteraient mal.

Le poids est le **nombre** de transactions et non leur montant : le blanchiment
par fractionnement (*smurfing*) se caractérise par la répétition de petites
sommes, pas par de gros montants unitaires.

### Heuristique du compte collecteur

Un compte est marqué `mule_suspect` lorsqu'il reçoit de **cinq expéditeurs
distincts ou plus** et qu'il réexpédie **au moins 70 %** de ce qu'il a reçu.

Cette heuristique est volontairement indépendante du label `isFraud`, ce qui
permet de confronter visuellement une règle métier simple à la vérité terrain.

### Analyse sous Gephi

| Algorithme | Lecture métier |
|---|---|
| Modularité | Communautés de comptes ; une communauté dense et refermée sur elle-même signale un réseau organisé |
| Centralité de degré | Les comptes à fort degré entrant sont les collecteurs |
| Centralité d'intermédiarité | Les comptes pivots par lesquels transitent les fonds entre communautés |

*(Résultats à compléter : insérer les captures d'écran Gephi, indiquer le
nombre de nœuds, d'arêtes, le nombre de communautés détectées et la valeur de
modularité obtenue. Commenter une communauté suspecte identifiée.)*

```
Nœuds        : ____
Arêtes       : ____
Communautés  : ____
Modularité   : ____
```

---

## 5. Partie 3 - Analyse des performances du modèle

### 5.1 Variables construites

| Variable | Définition | Intuition métier |
|---|---|---|
| `errorBalanceOrig` | `oldbalanceOrg - amount - newbalanceOrig` | Rupture de cohérence comptable côté émetteur |
| `errorBalanceDest` | `oldbalanceDest + amount - newbalanceDest` | Idem côté destinataire |
| `amount_to_balance_ratio` | `amount / (oldbalanceOrg + 1)` | Part du solde mobilisée |
| `drains_account` | `amount >= 0,99 × oldbalanceOrg` | Signature du vidage de compte |
| `dest_was_empty` | Solde destinataire nul avant opération | Compte relais fraîchement créé |
| `amount_zscore_account` | Écart-type à la moyenne **passée** du compte | Rupture de comportement |
| `account_tx_count_sofar` | Nombre de transactions antérieures du compte | Ancienneté de la relation |
| `hour_of_day` | `step mod 24` | Les fraudes se concentrent la nuit |

Les deux erreurs de solde sont les variables les plus discriminantes. Dans une
transaction légitime, la comptabilité est équilibrée ; un écart non nul trahit
une incohérence, et c'est exactement la trace que laisse le scénario de fraude.

### 5.2 Trois précautions contre la fuite de données

**1. `isFlaggedFraud` est exclu des variables explicatives.** C'est un drapeau
produit par le système antifraude existant, donc postérieur à la transaction.
L'inclure donnerait un AUC quasi parfait obtenu en recopiant une décision qui
n'existe pas au moment de prédire.

**2. Le découpage train/test est temporel, pas aléatoire.** Les premiers 70 %
du temps servent à apprendre, les 30 % suivants à évaluer. Un `randomSplit`
placerait dans l'entraînement des transactions postérieures à celles du test,
ce qui gonfle artificiellement le score.

**3. Les agrégats par compte ne regardent que le passé.** La moyenne des
transactions du compte est calculée sur une fenêtre bornée à la transaction
précédente (`unboundedPreceding` à `-1`). Une moyenne calculée sur tout
l'historique, transaction courante incluse, serait une fuite bien plus discrète
que la première, et une erreur fréquente sur ce dataset.

### 5.3 Traitement du déséquilibre de classes

Avec 0,13 % de positifs, un modèle prédisant systématiquement « non
frauduleux » atteint 99,87 % d'exactitude tout en étant inutile.

Deux mesures sont prises :

- **Pondération des classes** pour la Régression Logistique, chaque classe
  recevant un poids inversement proportionnel à sa fréquence ;
- **Choix des métriques** : l'arbitrage se fait sur l'**AUC-PR** et le
  **rappel**, et non sur l'exactitude ni sur l'AUC-ROC, cette dernière étant
  trop optimiste quand la classe négative est écrasante.

### 5.4 Résultats comparés

*(Résultats à compléter depuis la sortie de `train_fraud_model.py`.)*

| Métrique | Régression Logistique | Random Forest |
|---|---|---|
| AUC-ROC | ____ | ____ |
| **AUC-PR** | ____ | ____ |
| Précision | ____ | ____ |
| **Rappel** | ____ | ____ |
| F1 | ____ | ____ |
| Exactitude | ____ | ____ |

**Matrices de confusion**

| | Prédit légitime | Prédit frauduleux |
|---|---|---|
| Réellement légitime | VN = ____ | FP = ____ |
| Réellement frauduleux | FN = ____ | VP = ____ |

**Importance des variables (Random Forest)**

| Rang | Variable | Importance |
|---|---|---|
| 1 | ____ | ____ |
| 2 | ____ | ____ |
| 3 | ____ | ____ |
| 4 | ____ | ____ |
| 5 | ____ | ____ |

### 5.5 Lecture économique de l'arbitrage

Les deux erreurs n'ont pas le même coût, et c'est ce déséquilibre qui doit
guider le réglage du seuil.

- Un **faux négatif** est une fraude non détectée : perte sèche du montant,
  plus le coût de la réclamation et le préjudice de réputation.
- Un **faux positif** est une opération légitime bloquée : quelques minutes
  d'analyste et un client mécontent.

Le second coûte deux ordres de grandeur de moins que le premier. Le seuil doit
donc être abaissé sous 0,5 pour privilégier le rappel, jusqu'au point où le
volume d'alertes dépasse la capacité de traitement de la cellule antifraude.
C'est un arbitrage de dimensionnement d'équipe, pas un paramètre technique, et
il revient à la conformité de l'arrêter.

*(À compléter : indiquer le seuil retenu et le volume d'alertes quotidien qu'il
implique à votre débit observé.)*

---

## 6. Partie 4 - Agent IA et génération de réponses

### Chaîne de traitement

```
Alerte MongoDB  ──►  Diagnostic déterministe  ──►  LLM  ──►  2 sorties
(score + données)    (risk_analysis.py)          (rédaction)   - note conseiller
                                                               - email client
```

### Garde-fous implémentés

| Garde-fou | Raison |
|---|---|
| Le LLM ne reçoit que des facteurs déjà constatés | Empêche la justification inventée |
| Température basse (0,3 et 0,4) | Une communication bancaire doit être reproductible, pas créative |
| Aucun lien ni pièce jointe dans l'email | Règle anti-hameçonnage, détaillée ci-dessous |
| Vérification automatique après génération | Le respect de la consigne est contrôlé, pas supposé |
| Interdiction de demander codes et identifiants | Un vrai message de banque ne les demande jamais |
| Mode dégradé par gabarit | La démonstration ne s'interrompt pas si le LLM est indisponible |

**Sur la règle anti-hameçonnage.** Un email de sécurité qui invite à cliquer
entraîne le client à faire exactement ce que les fraudeurs exploitent. L'agent
renvoie donc systématiquement le client vers son application, qu'il ouvre
lui-même. La consigne figure dans le prompt système, et une vérification
automatique signale toute URL que le modèle aurait produite malgré elle : sur
un LLM, une consigne énoncée n'est pas une consigne garantie.

**Sur le choix du modèle local.** Ollama est le fournisseur par défaut plutôt
qu'une API distante, afin qu'aucune métadonnée de transaction ne quitte
l'infrastructure. Sur des données bancaires, même pédagogiques, c'est le choix
par défaut raisonnable.

*(À compléter : joindre un exemple complet de sortie de l'agent sur une alerte
réelle, avec les trois blocs.)*

---

## 7. Limites et pistes d'amélioration

### Limites assumées

1. **Cluster mono-nœud.** Un seul Datanode et un seul Worker : la tolérance aux
   pannes n'est pas démontrée. `dfs.replication` est fixé à 1, ce qui serait
   inacceptable en production.
2. **Données simulées.** PaySim est une simulation. Les schémas de fraude
   réels sont plus variés et surtout **adversariaux** : ils évoluent en
   réaction à la détection, ce qu'un dataset figé ne capture pas.
3. **Pas de réentraînement automatique.** Le modèle est entraîné une fois.
   En production, la dérive conceptuelle imposerait un réentraînement
   périodique et un suivi des performances dans le temps.
4. **Gephi n'est pas automatisable.** C'est un client lourd ; l'analyse de
   graphe reste manuelle. Une version industrialisée utiliserait GraphFrames
   dans Spark, ou une base graphe dédiée.
5. **Seuil d'alerte fixe.** Un seuil unique pour tous les segments de clientèle
   est grossier : le comportement normal d'un compte professionnel diffère de
   celui d'un particulier.

### Pistes

- **GraphFrames** pour calculer PageRank et composantes connexes directement
  dans Spark, et traiter des graphes que Gephi ne peut pas afficher.
- **Gradient Boosted Trees** ou XGBoost, qui dominent généralement le Random
  Forest sur ce type de données tabulaires déséquilibrées.
- **Détection d'anomalies non supervisée** (Isolation Forest, autoencodeur)
  pour repérer les schémas de fraude inédits, que le supervisé ne peut pas
  connaître.
- **Feature store** pour garantir que les variables calculées à l'entraînement
  et à l'inférence sont strictement identiques.
- **Seuils par segment** de clientèle plutôt qu'un seuil global.

---

## 8. Conformité et éthique

Le sujet est financier et porte sur des personnes : deux cadres s'appliquent.

**RGPD.** Les données de transaction sont des données personnelles. Trois
exigences en découlent : la minimisation (ne traiter que les champs utiles à la
finalité antifraude), la limitation de conservation, et surtout le **droit à
l'explication** de l'article 22 sur les décisions automatisées. Un blocage de
paiement décidé par un modèle doit pouvoir être motivé auprès de la personne
concernée. C'est précisément la fonction de l'agent de la Partie 4, et c'est la
raison pour laquelle son explication doit être exacte et non reconstruite après
coup.

**Règlement européen sur l'IA.** Un système d'évaluation du risque appliqué à
l'accès aux services financiers relève des usages à haut risque. Les obligations
associées portent sur la documentation technique, la traçabilité, la
supervision humaine et la mesure des biais. L'architecture y répond
partiellement : les alertes sont tracées en base, et le pipeline prévoit une
revue humaine avant toute décision définitive.

**Biais.** Un modèle entraîné sur des fraudes historiques reproduit les biais de
la détection passée. Si certaines populations ont été davantage contrôlées, le
modèle apprend à les signaler plus souvent, indépendamment de leur
comportement réel. Une mise en production sérieuse exigerait une mesure des
taux de faux positifs par segment, ce que le périmètre de ce projet ne couvre
pas.

---

## 9. Annexes

### A. Versions logicielles

| Composant | Version |
|---|---|
| Apache Kafka | 7.6.1 (Confluent) |
| Apache Hadoop | 3.2.1 |
| Apache Spark | 3.5.1 |
| MongoDB | 7.0 |
| Python | 3.11 |
| Gephi | *(à compléter)* |
| Modèle LLM | *(à compléter : llama3.1:8b ou gpt-4o)* |

### B. Commandes de reproduction

Voir [`../README.md`](../README.md), section « Exécution pas à pas ».

### C. Répartition du travail en binôme

*(à compléter)*

| Partie | Membre 1 | Membre 2 |
|---|---|---|
| Partie 1 - Collecte et streaming | | |
| Partie 2 - Graphe et Gephi | | |
| Partie 3 - Modélisation | | |
| Partie 4 - Agent GenAI | | |
| Rapport et démonstration | | |

### D. Captures d'écran

*(à insérer)*

1. Console des métriques temps réel
2. Interface HDFS montrant le Data Lake partitionné
3. Spark UI pendant le streaming
4. Graphe Gephi coloré par modularité
5. Zoom sur une communauté suspecte
6. Sortie complète de l'agent GenAI

# TP de machine learning — pipeline multi-tâches

Pipeline en ligne de commande pour comparer des modèles de classification et
de régression, segmenter des données, détecter des anomalies et réduire leur
dimension. Le prétraitement prend en charge les colonnes numériques et
catégorielles, les valeurs manquantes et l'exclusion des identifiants.

La [documentation en anglais](README.en.md) conserve le guide du dépôt
GitHub.

## Données

Le jeu Iris `data/iris.csv` est fourni. Il provient du [dépôt UCI Machine
Learning Repository](https://archive.ics.uci.edu/dataset/53/iris). Les fichiers
dérivés Iris sont créés par `preprocess.py` et ne sont pas versionnés.

Le jeu Telco Customer Churn est un jeu d'exemple IBM. Le fichier source n'est
pas inclus dans ce dépôt ; une copie publique est disponible sur le [miroir
communautaire Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
Vérifiez les conditions d'utilisation du fournisseur avant toute
redistribution. Pour reproduire les exercices Telco, placez localement le
fichier sous
`data/telco-customer-churn.xls`. Les fichiers Telco locaux et leurs résultats
dérivés sont exclus de Git.

La licence MIT couvre le code du projet ; les jeux de données tiers restent
soumis aux conditions de leurs sources.

## Utilisation

Lancer les commandes depuis la racine du projet, dans PowerShell.

## Installation

**Question — Comment installer les bibliothèques nécessaires ?**

```powershell
python -m pip install -r requirements.txt
```

**Résultat attendu —** Les dépendances du projet sont installées, notamment
`matplotlib`, utilisé pour afficher les graphiques.

## Questions du TP

### 1. Séparer les données de la cible pour Iris

**Question — Comment créer un fichier d’attributs et un fichier de cible ?**

```powershell
python preprocess.py data/iris.csv --data_out iris_data.csv --label_out iris_label.csv
```

**Résultat attendu —** `data/iris_data.csv` contient les quatre mesures Iris ;
`data/iris_label.csv` contient `Species`. La colonne `Id` est reconnue comme
identifiant et retirée des attributs.

### 2. Comparer les modèles de classification avec recherche KNN

**Question — Quels modèles classifient les espèces Iris et lequel obtient les
meilleurs scores ?**

```powershell
python main.py --task classification --data_path data/iris.csv --target_col Species --model_name all --tune
```

**Résultat attendu —** Un tableau de métriques compare les classifieurs.
`--tune` recherche les meilleurs paramètres KNN sur les données d’entraînement.
Les scores affichés peuvent varier selon le modèle ; la recherche ne garantit
pas que KNN soit le meilleur.

**Résultat mesuré (5 décembre 2026) —** Dans l'environnement de vérification
(Python 3.13.16, scikit-learn 1.9.1), le KNN réglé a obtenu une accuracy de
`0.9667`, une précision pondérée de `0.9697`, un rappel pondéré de `0.9667`
et un F1 pondéré de `0.9666`. Le réglage a retenu `n_neighbors=19` et
`weights=distance`.
L'évaluation utilise un split stratifié avec 20 % des données en test et
`random_state=42` ; les résultats peuvent varier avec les versions des
dépendances.

### 3. Segmenter les Iris avec estimation dynamique de K

**Question — Quels groupes les algorithmes trouvent-ils sans utiliser
`Species` ?**

```powershell
python main.py --task segmentation --data_path data/iris_data.csv --model_name all --estimate_k
```

**Résultat attendu —** Le terminal affiche les résultats KMeans, DBSCAN et
du clustering hiérarchique. KMeans estime le nombre de groupes avec le score
silhouette. Aucun label d’espèce n’est fourni aux algorithmes.

### 4. Comparer les détecteurs d’anomalies

**Question — Quelles observations sont signalées comme inhabituelles par les
différents détecteurs ?**

```powershell
python main.py --task anomaly_detection --data_path data/iris_data.csv --model_name all
```

**Important —** Utiliser `iris_data.csv`, qui contient les attributs. Le fichier
`iris_label.csv` ne contient que la cible `Species` ; il ne convient pas à cette
détection.

**Résultat attendu —** Le terminal liste les lignes repérées par chaque modèle
et affiche un tableau récapitulatif. Une seule fenêtre graphique contient les
nuages de points des cinq modèles, chacun avec son nom et son nombre/ratio
d’anomalies. Les observations normales sont en **bleu**, les anomalies en
**rouge**. Fermer la fenêtre pour terminer la commande.

**Pour afficher ce graphique, exécuter exactement la commande ci-dessus** après
l’installation des dépendances. Elle ouvre une seule fenêtre avec les cinq
graphiques côte à côte.

## Exercice

### 1. Calculer la sortie pour l’objet fourni

**Question — Quelle classe le modèle prédit-il pour la fleur d’ID `17`, dont
les mesures sont `5.4, 3.9, 1.3, 0.4` ?**

```powershell
python main.py --task classification --data_path data/iris.csv --target_col Species --model_name knn --predict_sample "17,5.4,3.9,1.3,0.4"
```

**Précision —** `17` est bien l’ID, pas une mesure. La commande prend les
valeurs dans l’ordre des colonnes du fichier (`Id`, puis les quatre mesures).
Le programme retire automatiquement l’ID ; seules les quatre mesures sont
utilisées pour prédire.

**Résultat attendu —** Le programme affiche la prédiction du KNN :
`Iris-setosa`.

**Résultat vérifié —** La commande ci-dessus prédit `Iris-setosa`. Comme la
ligne de l'échantillon est présente dans le fichier, elle est retirée de
l'entraînement avant la prédiction.

### 2. Séparer les données Telco de la cible

**Question — Comment séparer les attributs de `Churn` ?**

```powershell
python preprocess.py data/telco-customer-churn.xls --target_col Churn --data_out telco_data.csv --label_out telco_label.csv
```

**Résultat attendu —** Les attributs sont dans `data/telco_data.csv` et la
cible dans `data/telco_label.csv`. L’identifiant `customerID` est retiré des
attributs.

### 3. Normaliser et convertir les données Telco

**Question — Comment préparer les valeurs numériques et catégorielles pour un
modèle ?**

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name random_forest
```

**Résultat attendu —** Le programme convertit `TotalCharges` en numérique,
impute les valeurs manquantes, encode les catégories et standardise les
attributs numériques. En classification, les transformations sont ajustées sur
le jeu d’entraînement seulement. `Churn` reste la cible et n’est pas transformée
en attribut.

**Résultat mesuré (5 décembre 2026) —** Sur le jeu Telco local, le Random
Forest a obtenu une accuracy de `0.7800`, un F1 pondéré de `0.7712` et un
Recall Yes de `0.4813`. La matrice de confusion (lignes/colonnes `No`, `Yes`)
était `[[919, 116], [194, 180]]`. Le jeu source n'est pas versionné ; ces
résultats dépendent de la version des données et des bibliothèques.

### 4. Régler epochs et learning rate depuis la console

**Question — Comment choisir le nombre d’époques et le taux d’apprentissage ?**

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name mlp_pytorch --epochs 30 --learning_rate 0.001
```

**Résultat attendu —** Le MLP PyTorch utilise 30 époques et un taux
d’apprentissage de `0.001`. Ces options sont des arguments de la commande ;
elles ne s’appliquent pas à tous les modèles.

### 5. Afficher les anomalies en rouge

**Question — Quelle commande ouvre le nuage de points des anomalies Iris ?**

```powershell
python main.py --task anomaly_detection --data_path data/iris_data.csv --model_name all
```

**Résultat attendu —** Cette commande compare les cinq détecteurs et ouvre une
seule fenêtre contenant leurs cinq graphiques. Les points normaux sont en bleu,
les anomalies en rouge ; le nom du détecteur et le nombre d’anomalies sont
indiqués sur chaque graphique. Le terminal affiche aussi les lignes détectées.

### 6. Exécuter la détection sur Telco

**Question — Quelle commande ouvre le nuage de points des anomalies Telco ?**

```powershell
python main.py --task anomaly_detection --data_path data/telco_data.csv --model_name isolation_forest
```

**Résultat attendu —** Une fenêtre affiche les points normaux en bleu et les
anomalies en rouge ; le terminal affiche également les observations repérées.
Exécuter d’abord la commande de séparation de l’exercice 2 pour créer
`telco_data.csv`. Ne pas donner `telco_label.csv` ni le fichier complet avec
`Churn` à la détection.

### 7. Adapter la détection à une tâche de classification

**Question — Comment prédire une classe connue plutôt que détecter des
observations inhabituelles ?**

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name random_forest
```

**Résultat attendu —** Le modèle apprend à prédire `Churn` avec les étiquettes
connues, puis affiche ses métriques sur le jeu de test. La détection
d’anomalies, elle, est non supervisée et n’utilise pas `Churn`.

### 8. Prédire si le client fourni est churnable

**Question — Le modèle prédit-il `Yes` ou `No` pour ce client ?**

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name random_forest --predict_sample "7469-LKBCI,Male,0,No,No,16,Yes,No,No,No internet service,No internet service,No internet service,No internet service,No internet service,No internet service,Two year,No,Credit card (automatic),18.95,326.8"
```

**Résultat attendu —** Le terminal affiche `Sample Prediction` avec la classe
prédite (`Yes` ou `No`). Il s’agit d’une estimation du modèle, pas d’une
certitude sur le comportement futur.

**À propos de l’ID —** `7469-LKBCI` est un
identifiant : il distingue le client mais ne décrit pas son comportement. Le
programme le détecte et le retire des attributs pour éviter que le modèle ne
le mémorise. La ligne fournie est également retirée de l’entraînement si elle
est présente dans les données.

## À retenir

- En classification, séparer les attributs `X` de la cible `y`.
- Pour segmentation et détection d’anomalies, ne pas fournir la cible.
- Une anomalie ne signifie pas automatiquement qu’un client va résilier.
- Pour Telco, examiner `Recall Yes` et la matrice de confusion : l’accuracy
  seule peut masquer les clients churners manqués.

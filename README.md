# ml-pipeline-cli — pipeline de machine learning

Outil open source en ligne de commande pour exécuter des flux de travail de
classification, régression, segmentation, détection d'anomalies et réduction de
dimension. Le pipeline prend en charge les données numériques et
catégorielles, les valeurs manquantes, l'exclusion des identifiants et
l'évaluation sur un jeu de test distinct pour les tâches supervisées.

La [documentation en anglais](README.en.md) présente également les
fonctionnalités, l'architecture et les options de la CLI.

## Données

Le jeu Iris `data/iris.csv` est fourni. Il provient du [dépôt UCI Machine
Learning Repository](https://archive.ics.uci.edu/dataset/53/iris). Les fichiers
dérivés Iris sont créés par `preprocess.py` et ne sont pas versionnés.

Le jeu Telco Customer Churn est un jeu d'exemple IBM. Le fichier source n'est
pas inclus dans ce dépôt ; une copie publique est disponible sur le [miroir
communautaire Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
Vérifiez les conditions d'utilisation du fournisseur avant toute
redistribution. Pour utiliser l'exemple Telco, placez localement le fichier sous
`data/telco-customer-churn.xls`. Les fichiers Telco locaux et leurs résultats
dérivés sont exclus de Git.

La licence MIT couvre le code du projet ; les jeux de données tiers restent
soumis aux conditions de leurs sources.

## Utilisation

Lancer les commandes depuis la racine du projet, dans PowerShell.

## Installation

Installez les dépendances du projet :

```powershell
python -m pip install -r requirements.txt
```

`matplotlib` est utilisé pour les graphiques. TensorFlow est facultatif.

## Exemples d'utilisation

### Préparer Iris : séparation des attributs et de la cible

Cette commande sépare les quatre mesures Iris de la cible `Species` :

```powershell
python preprocess.py data/iris.csv --data_out iris_data.csv --label_out iris_label.csv
```

**Sortie —** `data/iris_data.csv` contient les quatre mesures Iris ;
`data/iris_label.csv` contient `Species`. La colonne `Id` est reconnue comme
identifiant et retirée des attributs.

### Classification Iris et réglage KNN

Comparez les classifieurs et activez la recherche d'hyperparamètres KNN :

```powershell
python main.py --task classification --data_path data/iris.csv --target_col Species --model_name all --tune
```

**Sortie —** Un tableau de métriques compare les classifieurs.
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

### Segmentation Iris sans labels

Estimez le nombre de groupes pour KMeans et comparez les algorithmes de
segmentation sans fournir `Species` :

```powershell
python main.py --task segmentation --data_path data/iris_data.csv --model_name all --estimate_k
```

**Sortie —** Le terminal affiche les résultats KMeans, DBSCAN et
du clustering hiérarchique. KMeans estime le nombre de groupes avec le score
silhouette. Aucun label d’espèce n’est fourni aux algorithmes.

### Détection d'anomalies sur Iris

Comparez les détecteurs d'anomalies sur les attributs Iris :

```powershell
python main.py --task anomaly_detection --data_path data/iris_data.csv --model_name all
```

**Important —** Utiliser `iris_data.csv`, qui contient les attributs. Le fichier
`iris_label.csv` ne contient que la cible `Species` ; il ne convient pas à cette
détection.

**Sortie —** Le terminal liste les lignes repérées par chaque modèle
et affiche un tableau récapitulatif. Une seule fenêtre graphique contient les
nuages de points des cinq modèles, chacun avec son nom et son nombre/ratio
d’anomalies. Les observations normales sont en **bleu**, les anomalies en
**rouge**. Fermer la fenêtre pour terminer la commande.

La commande ouvre une fenêtre avec les cinq graphiques côte à côte.

## Exemples avancés

### Prédiction d'une observation Iris

Prédisez la classe d'une observation Iris fournie sous la forme
`Id,sepal length,sepal width,petal length,petal width` :

```powershell
python main.py --task classification --data_path data/iris.csv --target_col Species --model_name knn --predict_sample "17,5.4,3.9,1.3,0.4"
```

**Format d'entrée —** `17` est l’ID, pas une mesure. La commande prend les
valeurs dans l’ordre des colonnes du fichier (`Id`, puis les quatre mesures).
Le programme retire automatiquement l’ID ; seules les quatre mesures sont
utilisées pour prédire.

**Sortie vérifiée —** La commande prédit `Iris-setosa`. Comme la
ligne de l'échantillon est présente dans le fichier, elle est retirée de
l'entraînement avant la prédiction.

### Préparer les données Telco

Séparez les attributs de la cible `Churn` :

```powershell
python preprocess.py data/telco-customer-churn.xls --target_col Churn --data_out telco_data.csv --label_out telco_label.csv
```

**Sortie —** Les attributs sont dans `data/telco_data.csv` et la
cible dans `data/telco_label.csv`. L’identifiant `customerID` est retiré des
attributs.

### Classification Telco

La commande convertit et encode les colonnes nécessaires, puis compare les
prédictions du Random Forest :

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name random_forest
```

**Prétraitement —** Le programme convertit `TotalCharges` en numérique,
impute les valeurs manquantes, encode les catégories et standardise les
attributs numériques. En classification, les transformations sont ajustées sur
le jeu d’entraînement seulement. `Churn` reste la cible et n’est pas transformée
en attribut.

**Résultat mesuré (5 décembre 2026) —** Sur le jeu Telco local, le Random
Forest a obtenu une accuracy de `0.7800`, un F1 pondéré de `0.7712` et un
Recall Yes de `0.4813`. La matrice de confusion (lignes/colonnes `No`, `Yes`)
était `[[919, 116], [194, 180]]`. Le jeu source n'est pas versionné ; ces
résultats dépendent de la version des données et des bibliothèques.

### Configurer le MLP PyTorch

Définissez le nombre d'époques et le taux d'apprentissage du réseau :

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name mlp_pytorch --epochs 30 --learning_rate 0.001
```

**Configuration —** Le MLP PyTorch utilise 30 époques et un taux
d’apprentissage de `0.001`. Ces options sont des arguments de la commande ;
elles ne s’appliquent pas à tous les modèles.

### Détection d'anomalies Telco

```powershell
python main.py --task anomaly_detection --data_path data/telco_data.csv --model_name isolation_forest
```

Une fenêtre affiche les points normaux en bleu et les
anomalies en rouge ; le terminal affiche également les observations repérées.
Exécutez d'abord la commande de préparation Telco pour créer `telco_data.csv`.
Ne fournissez pas `telco_label.csv` ni le fichier complet avec
`Churn` à la détection.

### Prédire une observation Telco

```powershell
python main.py --task classification --data_path data/telco-customer-churn.xls --target_col Churn --model_name random_forest --predict_sample "7469-LKBCI,Male,0,No,No,16,Yes,No,No,No internet service,No internet service,No internet service,No internet service,No internet service,No internet service,Two year,No,Credit card (automatic),18.95,326.8"
```

Le terminal affiche `Sample Prediction` avec la classe prédite (`Yes` ou `No`).
Il s’agit d’une estimation du modèle, pas d’une certitude sur le comportement
futur.

**Identifiant —** `7469-LKBCI` distingue le client mais ne décrit pas son
comportement. Le
programme le détecte et le retire des attributs pour éviter que le modèle ne
le mémorise. La ligne fournie est également retirée de l’entraînement si elle
est présente dans les données.

## Bonnes pratiques

- En classification, séparer les attributs `X` de la cible `y`.
- Pour segmentation et détection d’anomalies, ne pas fournir la cible.
- Une anomalie ne signifie pas automatiquement qu’un client va résilier.
- Pour Telco, examiner `Recall Yes` et la matrice de confusion : l’accuracy
  seule peut masquer les clients churners manqués.

## Remerciements

La mise en ligne initiale du dépôt sur GitHub a été réalisée avec l’aide de
GitHub Copilot.

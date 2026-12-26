# ContextLeaf – Classification multimodale des maladies végétales

## 1. Présentation du projet

Les maladies végétales représentent un problème majeur dans le domaine agricole. Leur identification automatique à partir d'images constitue une application importante de l'intelligence artificielle.

L'objectif de ce projet est d'étudier l'intérêt de combiner deux sources d'information pour la classification des maladies des plantes :

- Les caractéristiques visuelles extraites des images de feuilles.
- Les informations environnementales et agro-écologiques.

Cette étude repose sur une adaptation simplifiée de l'approche ContextLeafXAI, présentée dans les travaux de Nagur Zakeeya et Swarna Latha Sugali.

Le modèle développé utilise une stratégie de fusion adaptative appelée Gated Fusion, permettant d'ajuster automatiquement la contribution de chaque source d'information.

## 2. Architecture proposée

L'approche retenue s'inspire de LeafContextReasonNet tout en privilégiant une architecture moins complexe et moins coûteuse en ressources de calcul.

![Architecture multimodale](docs/gated_fusion_multimodal_architecture.png)

### 2.1. Principaux composants

| Module | Architecture | Fonction |
|---|---|---|
| Branche visuelle | ResNet-18 pré-entraîné sur ImageNet | Extraction d'un vecteur de 512 caractéristiques visuelles |
| Branche contextuelle | MLP : 5 → 64 → 32 | Transformation des données environnementales |
| Porte adaptative | Couche linéaire 544 → 1 et Sigmoïde | Calcul de l'importance relative des deux modalités |
| Fusion multimodale | Concaténation pondérée | Construction d'une représentation commune |
| Classification | Couche linéaire 544 → num_classes | Identification de la classe de maladie |

### 2.2. Principe de la fusion adaptative

Le réseau traite séparément les données visuelles et contextuelles avant de procéder à leur combinaison.

On considère :

- `v` : le vecteur de caractéristiques visuelles.
- `c` : le vecteur de caractéristiques contextuelles.
- `g` : le coefficient de pondération compris entre 0 et 1.

La représentation finale est obtenue selon la formule suivante :

$$
F = [g \cdot v,\; (1-g) \cdot c]
$$

Lorsque la valeur de `g` est proche de 1, le modèle accorde davantage d'importance à l'image. À l'inverse, une valeur proche de 0 favorise les informations contextuelles.

Ce mécanisme permet au réseau d'apprendre une stratégie de fusion adaptée aux différentes observations.

### 2.3. Adaptation de l'approche scientifique

| Approche de l'article | Approche implémentée |
|---|---|
| EfficientNet-B3 et ViT-B/16 | ResNet-18 |
| Métadonnées environnementales étendues | Cinq variables contextuelles synthétiques |
| Architecture avancée LeafContextReasonNet | Architecture Gated Fusion simplifiée |
| Grad-CAM et attribution contextuelle | Classification multimodale |

Ces simplifications permettent de concentrer l'étude sur le mécanisme de fusion et son influence sur les performances de classification.

## 3. Données expérimentales

### 3.1. Sources des données

Trois jeux de données sont exploités dans le cadre de cette étude.

| Jeu de données | Description | Utilisation |
|---|---|---|
| PlantDoc-OD | Images annotées au format XML | Entraînement |
| PlantDoc-Dataset | Images réparties par catégories | Entraînement |
| AD | Images appartenant à quatre catégories | Évaluation externe |

Les données PlantDoc sont utilisées pour l'apprentissage et la validation du modèle.

Le dataset AD permet d'évaluer sa capacité de généralisation sur des données provenant d'une autre source, selon une stratégie Cross-Dataset.

### 3.2. Catégories étudiées

Le problème de classification comporte huit catégories :

1. Healthy
2. Bacterial Spot
3. Early Blight
4. Late Blight
5. Leaf Mold
6. Mosaic Virus
7. Septoria Leaf Spot
8. Yellow Leaf Curl

L'évaluation externe concerne uniquement quatre classes communes avec le dataset AD.

### 3.3. Variables contextuelles

En complément des images, cinq caractéristiques agro-écologiques sont utilisées :

- Température.
- Humidité.
- Précipitations.
- pH du sol.
- Carbone organique du sol.

Ces variables sont générées synthétiquement avec une corrélation aux classes de maladies.

La normalisation est réalisée à partir des statistiques du jeu d'entraînement uniquement.

> Les datasets ne sont pas inclus dans le dépôt Git. Ils doivent être téléchargés séparément et placés dans le répertoire `raw_data/`. Les chemins peuvent également être modifiés dans `prepare_data1.py`.

## 4. Organisation du projet

| Fichier ou dossier | Responsabilité |
|---|---|
| `prepare_data1.py` | Collecte, réorganisation et harmonisation des classes provenant des différents datasets. |
| `prepare_data2.py` | Génération des variables contextuelles, normalisation et création des DataLoaders PyTorch. |
| `model.py` | Implémentation de GatedFusionModel, ImageOnlyModel et de la fonction build_model(). |
| `train.py` | Entraînement, validation, gestion du déséquilibre des classes et sauvegarde des meilleurs modèles. |
| `evaluate.py` | Calcul des métriques, génération des rapports de classification et matrices de confusion. |
| `contextLeaf_reduit.ipynb` | Exécution interactive des différentes étapes expérimentales. |
| `checkpoints/` | Sauvegarde des modèles et des résultats expérimentaux. |
| `docs/` | Illustrations de l'architecture et résultats graphiques. |

## 5. Méthodologie expérimentale

Le processus expérimental comporte les étapes suivantes :

1. Préparation et harmonisation des images.
2. Génération des caractéristiques contextuelles.
3. Séparation stratifiée des données d'entraînement et de validation.
4. Entraînement des modèles.
5. Sélection du meilleur modèle selon le Macro-F1.
6. Évaluation sur un jeu de données externe.
7. Analyse et comparaison des performances.

Une pondération des classes est également appliquée afin de limiter les effets du déséquilibre des données.

### 5.1. Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Nombre maximal d'époques | 20 |
| Taux d'apprentissage | 0.0001 |
| Weight Decay | 0.0001 |
| Niveau de bruit contextuel | 1.5 |
| Taille du batch | 32 |
| Critère d'Early Stopping | Macro-F1 |

## 6. Évaluation des modèles

Afin de mesurer l'apport des informations contextuelles, trois configurations expérimentales sont comparées.

### 6.1. Expérience A – Classification multimodale

Cette première configuration exploite simultanément les images des feuilles et les cinq variables environnementales.

La meilleure performance de validation est obtenue à la huitième époque.

| Indicateur | Validation PlantDoc | Test AD |
|---|---:|---:|
| Accuracy | 0.6403 | 0.7072 |
| Balanced Accuracy | 0.6445 | 0.5075 |
| Macro-F1 | 0.6548 | 0.5362 |
| Weighted-F1 | 0.6397 | 0.6667 |

#### Résultats par catégorie sur le dataset AD

| Catégorie | Précision | Rappel | F1-score | Effectif |
|---|---:|---:|---:|---:|
| Bacterial Spot | 0.7636 | 0.4375 | 0.5563 | 96 |
| Early Blight | 0.4000 | 0.3636 | 0.3810 | 11 |
| Healthy | 0.8438 | 0.2596 | 0.3971 | 104 |
| Mosaic Virus | 0.6963 | 0.9691 | 0.8103 | 291 |
| Accuracy | — | — | 0.7072 | 502 |
| Macro avg | 0.6759 | 0.5075 | 0.5362 | 502 |
| Weighted avg | 0.7332 | 0.7072 | 0.6667 | 502 |

Fichiers associés :

- `args1.json`
- `best_val_metrics1.json`
- `test_metrics1.json`
- `classifiction_report1.txt`

### 6.2. Expérience B – Désactivation du contexte

Cette deuxième expérience consiste à réutiliser le modèle multimodal précédemment entraîné en désactivant les informations contextuelles pendant l'inférence.

Le même checkpoint est utilisé avec le paramètre `use_context: false`.

| Indicateur | Test AD |
|---|---:|
| Accuracy | 0.7072 |
| Balanced Accuracy | 0.5075 |
| Macro-F1 | 0.5362 |
| Weighted-F1 | 0.6667 |

Les résultats détaillés par catégorie sont également identiques à ceux de l'expérience A.

Cette expérience permet d'analyser l'influence effective de la branche contextuelle sur les performances du modèle.

Fichiers associés :

- `test_metrics_images_only.json`
- `classification_report_images_only.txt`

### 6.3. Expérience C – Modèle visuel de référence

Un modèle ResNet-18 indépendant est entraîné uniquement à partir des images.

Cette configuration constitue la baseline utilisée pour mesurer les éventuels avantages de l'approche multimodale.

Le meilleur résultat de validation est atteint à la septième époque.

| Indicateur | Validation PlantDoc | Test AD |
|---|---:|---:|
| Accuracy | 0.6491 | 0.7052 |
| Balanced Accuracy | 0.6594 | 0.5212 |
| Macro-F1 | 0.6681 | 0.5660 |
| Weighted-F1 | 0.6473 | 0.6781 |

#### Résultats par catégorie sur le dataset AD

| Catégorie | Précision | Rappel | F1-score | Effectif |
|---|---:|---:|---:|---:|
| Bacterial Spot | 0.6230 | 0.3958 | 0.4841 | 96 |
| Early Blight | 0.5714 | 0.3636 | 0.4444 | 11 |
| Healthy | 0.8200 | 0.3942 | 0.5325 | 104 |
| Mosaic Virus | 0.7057 | 0.9313 | 0.8030 | 291 |
| Accuracy | — | — | 0.7052 | 502 |
| Macro avg | 0.6800 | 0.5212 | 0.5660 | 502 |
| Weighted avg | 0.7106 | 0.7052 | 0.6781 | 502 |

Fichiers associés :

- `args_baseline.json`
- `best_val_metrics_baseline.json`
- `test_metrics_baseline.json`
- `classification_report_baseline.txt`

## 7. Comparaison et interprétation des résultats

### 7.1. Synthèse des performances

| Configuration | Accuracy | Balanced Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Fusion Image + Contexte | **70.72 %** | 50.75 % | 53.62 % | 66.67 % |
| Fusion sans contexte | **70.72 %** | 50.75 % | 53.62 % | 66.67 % |
| ResNet-18 de référence | 70.52 % | **52.12 %** | **56.60 %** | **67.81 %** |

### 7.2. Analyse des observations

Les résultats expérimentaux permettent de dégager plusieurs observations :

- L'approche multimodale obtient une légère amélioration de l'Accuracy, avec un gain de 0.20 point de pourcentage par rapport à la baseline.
- Le modèle ResNet-18 présente de meilleurs résultats en matière de Macro-F1, de Balanced Accuracy et de Weighted-F1.
- La désactivation du contexte ne produit aucune variation des métriques mesurées sur le dataset AD.
- La catégorie Mosaic Virus est la mieux reconnue par les deux modèles.
- Les performances restent limitées pour certaines catégories moins représentées.

Ainsi, l'intégration des données contextuelles ne démontre pas une amélioration significative et systématique des performances dans les conditions expérimentales retenues.

### 7.3. Matrice de confusion

La matrice de confusion permet d'identifier les erreurs de classification et les confusions entre les différentes catégories du dataset AD.

Les lignes correspondent aux classes réelles et les colonnes aux classes prédites.

![Matrice de confusion du modèle multimodal](docs/confusion_matrix1.png)

## 8. Limites et perspectives

Les principales limites de cette implémentation sont :

- L'utilisation de données environnementales synthétiques plutôt que de mesures réelles.
- Le risque de biais lié à la génération des variables contextuelles à partir des classes.
- Le déséquilibre entre les différentes catégories.
- La différence de distribution entre les données d'entraînement et de test.
- L'absence de mécanismes avancés d'explicabilité.

Plusieurs pistes d'amélioration peuvent être envisagées :

- Intégrer de véritables données météorologiques et pédologiques.
- Tester d'autres architectures d'extraction des caractéristiques visuelles.
- Étudier les coefficients produits par le mécanisme de porte.
- Intégrer Grad-CAM pour améliorer l'interprétabilité des prédictions.
- Évaluer le modèle sur des datasets plus diversifiés et équilibrés.

## 9. Conclusion

Ce projet présente une adaptation simplifiée d'une architecture multimodale destinée à la reconnaissance automatique des maladies végétales.

L'expérimentation met en évidence la faisabilité d'une fusion entre les caractéristiques visuelles et les informations agro-écologiques.

Cependant, les résultats obtenus montrent que l'ajout du contexte synthétique ne garantit pas une amélioration des performances par rapport à une approche exclusivement visuelle.

L'exploitation de données environnementales réelles constitue donc une perspective importante pour mieux évaluer l'intérêt de cette approche.

## 10. Référence bibliographique

Zakeeya, N., & Sugali, S. L. (2026).

*Context aware multimodal plant disease diagnosis using agro ecological metadata and explainable inference.*

Discover Computing, 29(734).

DOI : https://doi.org/10.1007/s10791-026-10536-9

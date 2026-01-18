# 📊 Prédiction de succès des campagnes marketing

## 📌 Description du projet
Ce projet a pour objectif de prédire le **succès des campagnes marketing** à partir du *Marketing Campaign Dataset*.  
Il met en œuvre des techniques de **machine learning** et d’**analyse de données**, avec une comparaison entre des implémentations manuelles et celles fournies par **Scikit-Learn**.

Les algorithmes utilisés sont :
- **Naive Bayes**
- **K-Nearest Neighbors (KNN)**

Des visualisations sont réalisées afin d’analyser les performances des modèles selon différents segments.

---

## 🗂️ Dataset
- **Nom** : Marketing Campaign Dataset  
- **Contenu** : Données clients, caractéristiques socio-démographiques, historiques d’achats et réponses aux campagnes marketing.
- **Objectif** : Prédire si une campagne marketing est un succès ou non.

---

## 🧪 Méthodologie

### 1. Analyse exploratoire des données (EDA)
- Étude de la distribution des variables
- Analyse des corrélations
- Identification des valeurs aberrantes
- Visualisation des segments clients

### 2. Traitement des valeurs manquantes
- Détection des *missing values*
- Suppression ou imputation selon le contexte des variables

### 3. Normalisation / Standardisation
- Mise à l’échelle des variables numériques
- Amélioration des performances des algorithmes basés sur la distance (KNN)

### 4. Gestion du déséquilibre des classes
- Analyse de la répartition des classes
- Application de techniques adaptées pour réduire le biais des modèles

### 5. Entraînement et comparaison des modèles
- Implémentation des algorithmes :
  - Naive Bayes
  - KNN
- Comparaison avec les versions Scikit-Learn
- Ajustement des hyperparamètres

### 6. Évaluation des modèles
Utilisation de métriques adaptées au problème :
- Accuracy
- Precision
- Recall
- F1-score
- Matrice de confusion

### 7. Visualisation des performances
- Graphiques comparatifs des performances
- Analyse des résultats par segment de clients

---

## 📈 Résultats et discussion
- Comparaison des performances entre Naive Bayes et KNN
- Analyse de l’impact de la normalisation et du déséquilibre des classes
- Discussion des avantages et limites de chaque algorithme
- Comparaison entre implémentations manuelles et Scikit-Learn

---

## 🛠️ Technologies utilisées
- **Python**
- **NumPy**
- **Pandas**
- **Matplotlib / Seaborn**
- **Scikit-Learn**

---

## 🚀 Améliorations possibles
- Test d’autres algorithmes (Logistic Regression, Random Forest, SVM)
- Optimisation avancée des hyperparamètres
- Utilisation de techniques de sélection de variables
- Déploiement du modèle

---

## 👤 Auteur
**Abarra Saad**

---

## 📄 Licence
Ce projet est réalisé dans un cadre académique.

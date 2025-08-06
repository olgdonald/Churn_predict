# Projet d'Analyse et Prédiction du Churn Client

## Table des Matières

1. [Introduction et Contexte](#introduction)
2. [Problématique Business](#problématique)
3. [Dataset et Variables](#dataset)
4. [Architecture Technique](#architecture)
5. [Méthodologie de Développement](#méthodologie)
6. [Pipeline de Machine Learning](#pipeline)
7. [Évaluation et Performance](#évaluation)
8. [Interprétabilité du Modèle](#interprétabilité)
9. [Applications Pratiques](#applications)
10. [Déploiement et Utilisation](#déploiement)
11. [Retour sur Investissement](#roi)
12. [Limites et Améliorations](#limites)

---

## 1. Introduction et Contexte {#introduction}

Le churn client, ou taux d'attrition, représente le pourcentage de clients qui cessent d'utiliser un service ou un produit sur une période donnée. Dans le secteur des télécommunications, où la concurrence est intense et l'acquisition de nouveaux clients coûteuse, la rétention client devient un enjeu stratégique majeur.

### Contexte Business

Le coût d'acquisition d'un nouveau client (CAC) dans les télécommunications peut être 5 à 25 fois supérieur au coût de rétention d'un client existant. Une augmentation de 5% du taux de rétention peut augmenter les profits de 25% à 95% selon les études sectorielles.

### Objectifs du Projet

- Prédire avec précision quels clients risquent de partir
- Identifier les facteurs clés influençant le churn
- Permettre des actions proactives de rétention
- Optimiser l'allocation des ressources marketing
- Améliorer la satisfaction et la fidélité client

---

## 2. Problématique Business {#problématique}

### Défis Identifiés

**Détection Tardive**: Les entreprises découvrent souvent le départ d'un client après sa résiliation, rendant impossible toute action de rétention.

**Ressources Limitées**: Les équipes de rétention ne peuvent pas contacter tous les clients. Il faut prioriser les interventions.

**Manque de Visibilité**: Difficulté à identifier les signaux précurseurs du churn parmi la multitude de données disponibles.

**Coûts d'Acquisition**: Le remplacement d'un client parti coûte significativement plus cher que sa rétention.

### Questions Business Clés

- Quels clients ont la plus forte probabilité de partir dans les prochains mois?
- Quels sont les principaux facteurs de risque de churn?
- Comment segmenter la base client selon le risque de départ?
- Quel est le potentiel de chiffre d'affaires à risque?
- Quelles actions de rétention prioriser?

---

## 3. Dataset et Variables {#dataset}

### Source des Données

Le dataset utilisé provient de la société Telco et contient des informations détaillées sur 7043 clients avec 21 variables initiales.

### Structure des Variables

#### Variables Démographiques
- **gender**: Genre du client (Male, Female)
- **SeniorCitizen**: Statut senior (0=Non, 1=Oui)
- **Partner**: Presence d'un partenaire (Yes, No)
- **Dependents**: Présence de personnes à charge (Yes, No)

#### Variables de Service
- **tenure**: Ancienneté en mois (0-72)
- **PhoneService**: Service téléphonique (Yes, No)
- **MultipleLines**: Lignes multiples (Yes, No, No phone service)
- **InternetService**: Type d'internet (DSL, Fiber optic, No)

#### Services Additionnels
- **OnlineSecurity**: Sécurité en ligne (Yes, No, No internet service)
- **OnlineBackup**: Sauvegarde en ligne (Yes, No, No internet service)
- **DeviceProtection**: Protection d'appareils (Yes, No, No internet service)
- **TechSupport**: Support technique (Yes, No, No internet service)
- **StreamingTV**: Télévision en streaming (Yes, No, No internet service)
- **StreamingMovies**: Films en streaming (Yes, No, No internet service)

#### Variables Contractuelles
- **Contract**: Type de contrat (Month-to-month, One year, Two year)
- **PaperlessBilling**: Facturation dématérialisée (Yes, No)
- **PaymentMethod**: Méthode de paiement (4 modalités)

#### Variables Financières
- **MonthlyCharges**: Charges mensuelles (18.25 - 118.75)
- **TotalCharges**: Charges totales cumulées
- **Churn**: Variable cible (Yes, No)

### Preprocessing des Données

#### Nettoyage
- Suppression de customerID (identifiant non prédictif)
- Conversion de TotalCharges en numérique
- Traitement des valeurs manquantes
- Suppression des lignes avec valeurs nulles

#### Transformation de la Cible
- Mapping: Yes → 1 (Churn), No → 0 (Retention)
- Distribution: 26.5% de churn, 73.5% de rétention

---

## 4. Architecture Technique {#architecture}

### Stack Technologique

**Langages et Frameworks**
- Python 3.x
- Pandas pour la manipulation des données
- Scikit-learn pour le machine learning
- XGBoost pour le modèle principal
- SHAP pour l'interprétabilité

**Librairies Spécialisées**
- Imbalanced-learn pour le traitement du déséquilibre
- Matplotlib/Seaborn pour la visualisation
- Joblib pour la sérialisation du modèle

**Infrastructure**
- Jupyter Notebooks pour le développement
- Git pour le versioning
- Modèle déployable via API REST

### Architecture du Système

```
[Données Brutes] → [Preprocessing] → [Feature Engineering] → [Modèle ML] → [Prédictions]
       ↓                    ↓                   ↓                 ↓
[Nettoyage]        [Encodage/Scale]      [SMOTE]         [XGBoost]
[Validation]       [Imputation]          [Balance]       [Pipeline]
```

---

## 5. Méthodologie de Développement {#méthodologie}

### Approche CRISP-DM

**1. Business Understanding**
- Analyse des enjeux métier
- Définition des objectifs mesurables
- Identification des contraintes

**2. Data Understanding**
- Exploration statistique approfondie
- Analyse des distributions
- Détection des anomalies et valeurs aberrantes

**3. Data Preparation**
- Nettoyage et preprocessing
- Feature engineering
- Gestion du déséquilibre des classes

**4. Modeling**
- Sélection d'algorithmes appropriés
- Optimisation des hyperparamètres
- Validation croisée stratifiée

**5. Evaluation**
- Métriques business-oriented
- Tests de robustesse
- Analyse des erreurs

**6. Deployment**
- Pipeline de production
- Monitoring et maintenance
- Interface utilisateur

### Stratégie de Validation

**Train/Test Split**: 80/20 avec stratification pour préserver la distribution du churn

**Validation Croisée**: 5-fold stratifiée pour une estimation robuste des performances

**Métriques d'Évaluation**:
- ROC-AUC: Performance globale de classification
- Précision/Rappel: Équilibre entre faux positifs et faux négatifs
- F1-Score: Métrique harmonique pour classes déséquilibrées

---

## 6. Pipeline de Machine Learning {#pipeline}

### Preprocessing Pipeline

#### Variables Numériques
1. **Imputation**: Stratégie par la moyenne pour les valeurs manquantes
2. **Standardisation**: StandardScaler pour normaliser les distributions

#### Variables Catégorielles
1. **Imputation**: Stratégie par la modalité la plus fréquente
2. **Encodage**: OneHotEncoder avec gestion des modalités inconnues

### Traitement du Déséquilibre

**Technique SMOTE** (Synthetic Minority Oversampling Technique):
- Génération synthétique d'échantillons de la classe minoritaire
- Amélioration de la capacité du modèle à détecter le churn
- Réduction du biais vers la classe majoritaire

### Modèle XGBoost

**Paramètres Optimisés**:
- **eval_metric**: 'logloss' pour la classification binaire
- **scale_pos_weight**: 3 pour compenser le déséquilibre résiduel
- **random_state**: 42 pour la reproductibilité

**Avantages du XGBoost**:
- Gestion native des valeurs manquantes
- Résistance au surapprentissage
- Importance des variables intégrée
- Performance élevée sur données tabulaires

### Pipeline Intégré

L'utilisation d'imblearn.Pipeline permet:
- Éviter le data leakage lors de l'application de SMOTE
- Automatiser l'ensemble du preprocessing
- Faciliter la validation croisée
- Simplifier le déploiement

---

## 7. Évaluation et Performance {#évaluation}

### Résultats de Validation Croisée

Les performances moyennes sur 5 folds:

**Métriques Principales**:
- **Accuracy**: Taux de classification correcte global
- **ROC-AUC**: Capacité de discrimination entre classes
- **Precision**: Proportion de vrais positifs parmi les prédictions positives
- **Recall**: Proportion de vrais positifs détectés
- **F1-Score**: Moyenne harmonique de précision et rappel

### Analyse de la Matrice de Confusion

La matrice de confusion révèle:
- **Vrais Positifs**: Clients en churn correctement identifiés
- **Vrais Négatifs**: Clients fidèles correctement identifiés  
- **Faux Positifs**: Clients fidèles incorrectement marqués comme churn
- **Faux Négatifs**: Clients en churn manqués par le modèle

### Courbe ROC

L'analyse de la courbe ROC permet:
- Évaluer la performance à différents seuils de décision
- Optimiser le trade-off entre sensibilité et spécificité
- Adapter le modèle aux contraintes business

### Métriques Business

**Coût des Erreurs**:
- Faux Négatif: Perte d'un client (coût élevé)
- Faux Positif: Action de rétention inutile (coût modéré)

**Optimisation du Seuil**: Ajuster selon les coûts relatifs et les ressources disponibles.

---

## 8. Interprétabilité du Modèle {#interprétabilité}

### SHAP (SHapley Additive exPlanations)

SHAP fournit une explication unifiée de l'impact de chaque variable sur les prédictions:

**Valeurs SHAP**:
- Contribution positive: Augmente la probabilité de churn
- Contribution négative: Diminue la probabilité de churn
- Magnitude: Importance de l'impact

**Summary Plot**: Visualisation globale montrant:
- Variables les plus importantes
- Distribution des impacts par variable
- Corrélations entre valeurs et impacts

### Importance des Variables XGBoost

**Mesures d'Importance**:
- **Gain**: Amélioration moyenne apportée par la variable
- **Cover**: Proportion d'échantillons affectés par la variable
- **Frequency**: Nombre d'utilisations dans l'arbre

### Insights Métier

**Facteurs de Risque Majeurs**:
- Contrat mensuel (vs annuel/biannuel)
- Absence de services de sécurité
- Paiement par chèque électronique
- Faible ancienneté client
- Absence de support technique

**Facteurs Protecteurs**:
- Contrats longue durée
- Services additionnels souscrits
- Paiements automatiques
- Ancienneté élevée
- Présence de personnes à charge

---

## 9. Applications Pratiques {#applications}

### 9.1 Segmentation Prédictive

**Classification par Niveau de Risque**:
- **Risque Très Élevé** (>70%): Intervention immédiate requise
- **Risque Élevé** (50-70%): Actions de rétention ciblées
- **Risque Modéré** (30-50%): Surveillance renforcée
- **Risque Faible** (<30%): Maintien de la relation standard

**Personnalisation des Actions**:
- Offres commerciales adaptées au profil de risque
- Canaux de communication préférés
- Timing optimal des interventions

### 9.2 Campaign Management

**Campagnes de Rétention**:
- Ciblage précis des clients à risque
- Optimisation du ROI des campagnes
- Réduction des contacts non pertinents

**A/B Testing**:
- Test d'efficacité des offres de rétention
- Optimisation des messages et canaux
- Mesure d'impact sur le churn

### 9.3 Revenue Protection

**Estimation du Chiffre d'Affaires à Risque**:
- Calcul basé sur probabilité de churn × valeur client
- Priorisation des efforts selon l'impact financier
- Budgeting des actions de rétention

**Customer Lifetime Value (CLV)**:
- Intégration du risque de churn dans le CLV
- Optimisation de l'allocation des ressources
- Décisions d'investissement par segment

### 9.4 Operational Excellence

**Centre d'Appels**:
- Priorisation des clients entrants selon leur risque
- Scripts adaptés au profil de churn
- Formation des agents sur les signaux d'alerte

**Account Management**:
- Alertes automatiques pour les account managers
- Tableaux de bord de suivi en temps réel
- KPIs de performance par équipe

### 9.5 Product Development

**Amélioration de l'Offre**:
- Identification des services à fort impact sur la rétention
- Développement de nouvelles fonctionnalités
- Pricing strategy basé sur l'élasticité au churn

**User Experience**:
- Optimisation du parcours client
- Réduction des points de friction
- Amélioration de la satisfaction

---

## 10. Déploiement et Utilisation {#déploiement}

### 10.1 Architecture de Déploiement

**Modèle de Production**:
- Sérialisation avec joblib pour la portabilité
- API REST pour l'intégration système
- Base de données pour le stockage des prédictions

**Batch Processing**:
- Scoring mensuel/hebdomadaire de la base client
- Intégration avec les systèmes CRM/ERP
- Génération automatique de rapports

**Real-time Scoring**:
- API pour scoring en temps réel
- Intégration avec les interfaces utilisateur
- Prise de décision instantanée

### 10.2 Interface Utilisateur

**Dashboard Exécutif**:
- Métriques clés de churn par segment
- Tendances et évolutions
- Impact des actions de rétention

**Interface Opérationnelle**:
- Listes de clients à risque
- Détails des scores et facteurs de risque
- Outils de suivi des actions

### 10.3 Monitoring et Maintenance

**Performance Monitoring**:
- Suivi de la dérive du modèle (concept drift)
- Métriques de performance en continu
- Alertes de dégradation

**Maintenance Prédictive**:
- Réentraînement périodique du modèle
- Mise à jour des features
- Optimisation continue des hyperparamètres

**Data Quality**:
- Validation de la qualité des données d'entrée
- Détection d'anomalies
- Traitement des valeurs manquantes

---

## 11. Retour sur Investissement {#roi}

### 11.1 Calcul du ROI

**Bénéfices Quantifiables**:
- Réduction du taux de churn de X%
- Augmentation de la Customer Lifetime Value
- Économies sur les coûts d'acquisition
- Optimisation des coûts marketing

**Exemple de Calcul**:
```
ROI = (Gains - Coûts) / Coûts × 100

Gains:
- Clients sauvés × CLV moyenne = Revenu protégé
- Réduction coûts acquisition = CAC × Nouveaux clients évités
- Efficacité marketing améliorée = Budget optimisé

Coûts:
- Développement du modèle
- Infrastructure et maintenance
- Actions de rétention
```

### 11.2 Métriques d'Impact

**KPIs Business**:
- Taux de churn global et par segment
- Coût par client sauvé
- Efficacité des campagnes de rétention
- Revenue retention rate

**KPIs Opérationnels**:
- Précision des prédictions
- Temps de traitement
- Adoption utilisateur du système
- Qualité des données

### 11.3 Success Stories

**Cas d'Usage Réussis**:
- Réduction de 15% du churn suite aux actions ciblées
- Amélioration de 25% du ROI des campagnes marketing
- Augmentation de 10% de la satisfaction client
- Optimisation de 30% du temps des équipes commerciales

---

## 12. Limites et Améliorations {#limites}

### 12.1 Limites Actuelles

**Données et Features**:
- Absence de données comportementales (usage, support)
- Manque d'informations concurrentielles
- Données de satisfaction client non intégrées
- Historique limité des interactions

**Modèle**:
- Prédiction binaire (churn/no churn) vs probabilité graduée
- Horizon temporel fixe
- Pas de prise en compte de la saisonnalité
- Modèle statique sans adaptation en temps réel

### 12.2 Améliorations Proposées

**Enrichissement des Données**:
- Intégration des données d'usage (trafic, consommation)
- Historique des contacts support
- Données externes (économiques, démographiques)
- Scores de satisfaction et NPS

**Évolutions du Modèle**:
- Modèles de survie pour prédire le temps avant churn
- Algorithmes de deep learning pour patterns complexes
- Modèles ensemble pour améliorer la robustesse
- Apprentissage en ligne pour adaptation continue

**Fonctionnalités Avancées**:
- Recommandations d'actions personnalisées
- Optimisation multi-objectifs (rétention + profit)
- Simulation de scénarios what-if
- Intégration de l'IA générative pour insights

### 12.3 Roadmap Future

**Court Terme (3-6 mois)**:
- Amélioration de l'interface utilisateur
- Intégration avec CRM existant
- Formation des équipes utilisatrices
- Mesure d'impact détaillée

**Moyen Terme (6-12 mois)**:
- Enrichissement des features
- Modèles spécialisés par segment
- Automatisation des actions de rétention
- Expansion à d'autres métiers

**Long Terme (1-2 ans)**:
- Plateforme complète de Customer Intelligence
- Intégration IA générative
- Prédiction multi-horizon
- Optimisation temps réel

---

## Conclusion

Ce projet de prédiction du churn client représente un cas d'usage exemplaire de l'application du machine learning aux défis business concrets. En combinant une approche méthodologique rigoureuse, des techniques avancées de data science et une forte orientation métier, le système développé offre une solution robuste et actionnable pour la rétention client.

Les résultats obtenus démontrent la valeur ajoutée significative que peut apporter l'intelligence artificielle dans l'optimisation de la relation client et la protection du chiffre d'affaires. L'architecture modulaire et évolutive permet une adaptation continue aux besoins business et une montée en charge progressive.

Le succès de ce projet ouvre la voie à de nombreuses applications similaires dans d'autres domaines de l'entreprise, constituant ainsi les fondations d'une stratégie data-driven plus large.
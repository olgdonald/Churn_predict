
"""
Script de test pour le modèle de prédiction de churn
Permet de prédire si un client va partir ou non
"""

import joblib
import pandas as pd
import numpy as np
from typing import Dict, Union, List

class ChurnPredictor:
    """Classe pour faire des prédictions de churn avec le modèle entraîné"""
    
    def __init__(self, model_path: str = 'telco_churn_model.joblib'):
        """
        Initialise le prédicteur en chargeant le modèle
        
        Args:
            model_path (str): Chemin vers le fichier .joblib du modèle
        """
        try:
            self.model = joblib.load(model_path)
            print(f" Modèle chargé avec succès depuis {model_path}")
        except FileNotFoundError:
            raise FileNotFoundError(f" Modèle non trouvé : {model_path}")
        except Exception as e:
            raise Exception(f" Erreur lors du chargement : {str(e)}")
    
    def prepare_single_customer(self, customer_data: Dict) -> pd.DataFrame:
        """
        Prépare les données d'un seul client pour la prédiction
        
        Args:
            customer_data (Dict): Dictionnaire avec les données du client
            
        Returns:
            pd.DataFrame: DataFrame formaté pour le modèle
        """
        # Colonnes attendues (sans customerID et Churn)
        expected_columns = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges'
        ]
        
        # Créer DataFrame avec une seule ligne
        df = pd.DataFrame([customer_data])
        
        # Vérifier que toutes les colonnes sont présentes
        missing_cols = set(expected_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f" Colonnes manquantes : {missing_cols}")
        
        # Réorganiser les colonnes dans le bon ordre
        df = df[expected_columns]
        
        # Convertir TotalCharges en numérique (comme dans l'entraînement)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        return df
    
    def predict_single_customer(self, customer_data: Dict) -> Dict:
        """
        Fait une prédiction pour un seul client
        
        Args:
            customer_data (Dict): Données du client
            
        Returns:
            Dict: Résultat de la prédiction avec probabilités
        """
        # Préparer les données
        df = self.prepare_single_customer(customer_data)
        
        # Faire la prédiction
        prediction = self.model.predict(df)[0]
        probabilities = self.model.predict_proba(df)[0]
        
        # Formater le résultat
        result = {
            'prediction': 'CHURN' if prediction == 1 else 'STAY',
            'churn_probability': probabilities[1],
            'stay_probability': probabilities[0],
            'confidence': max(probabilities),
            'risk_level': self._get_risk_level(probabilities[1])
        }
        
        return result
    
    def predict_from_csv(self, csv_path: str, output_path: str = None) -> pd.DataFrame:
        """
        Fait des prédictions sur un fichier CSV
        
        Args:
            csv_path (str): Chemin vers le fichier CSV
            output_path (str, optional): Chemin pour sauvegarder les résultats
            
        Returns:
            pd.DataFrame: DataFrame avec les prédictions
        """
        # Charger les données
        df = pd.read_csv(csv_path)
        
        # Supprimer customerID si présent et garder pour les résultats
        customer_ids = None
        if 'customerID' in df.columns:
            customer_ids = df['customerID'].copy()
            df = df.drop(columns=['customerID'])
        
        # Supprimer Churn si présent (pour les tests sur données étiquetées)
        actual_churn = None
        if 'Churn' in df.columns:
            actual_churn = df['Churn'].copy()
            df = df.drop(columns=['Churn'])
        
        # Convertir TotalCharges
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Faire les prédictions
        predictions = self.model.predict(df)
        probabilities = self.model.predict_proba(df)
        
        # Créer DataFrame de résultats
        results = pd.DataFrame({
            'prediction': ['CHURN' if p == 1 else 'STAY' for p in predictions],
            'churn_probability': probabilities[:, 1],
            'stay_probability': probabilities[:, 0],
            'risk_level': [self._get_risk_level(prob) for prob in probabilities[:, 1]]
        })
        
        # Ajouter customerID si disponible
        if customer_ids is not None:
            results.insert(0, 'customerID', customer_ids)
        
        # Ajouter churn réel si disponible (pour comparaison)
        if actual_churn is not None:
            results['actual_churn'] = actual_churn
            results['correct_prediction'] = (
                (results['prediction'] == 'CHURN') == (actual_churn == 'Yes')
            )
        
        # Sauvegarder si demandé
        if output_path:
            results.to_csv(output_path, index=False)
            print(f" Résultats sauvegardés dans {output_path}")
        
        return results
    
    def _get_risk_level(self, churn_prob: float) -> str:
        """Détermine le niveau de risque basé sur la probabilité de churn"""
        if churn_prob >= 0.7:
            return "TRÈS ÉLEVÉ"
        elif churn_prob >= 0.5:
            return "ÉLEVÉ"
        elif churn_prob >= 0.3:
            return "MODÉRÉ"
        else:
            return "FAIBLE"
    
    def print_prediction_summary(self, result: Dict, customer_name: str = "Client"):
        """Affiche un résumé formaté de la prédiction"""
        print(f"\n{'='*50}")
        print(f" ANALYSE DE CHURN - {customer_name}")
        print(f"{'='*50}")
        print(f" Prédiction: {result['prediction']}")
        print(f" Probabilité de churn: {result['churn_probability']:.2%}")
        print(f" Probabilité de rester: {result['stay_probability']:.2%}")
        print(f" Niveau de risque: {result['risk_level']}")
        print(f" Confiance: {result['confidence']:.2%}")
        
        if result['prediction'] == 'CHURN':
            print(f"  ATTENTION: Ce client risque de partir !")
        else:
            print(f" Ce client devrait rester fidèle.")


def exemple_utilisation():
    """Exemple d'utilisation du prédicteur"""
    
    # Initialiser le prédicteur
    predictor = ChurnPredictor()
    
    # Exemple de données client
    client_exemple = {
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 1,
        'PhoneService': 'No',
        'MultipleLines': 'No phone service',
        'InternetService': 'DSL',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 29.85,
        'TotalCharges': 29.85
    }
    
    # Faire la prédiction
    resultat = predictor.predict_single_customer(client_exemple)
    predictor.print_prediction_summary(resultat, "Client Exemple")
    
    return resultat


if __name__ == "__main__":
    """Script principal"""
    
    print(" Script de Test du Modèle de Churn")
    print("=" * 40)
    print("vous pouvez modifer les parametre de l'exemple dans le code (client exemple)")
    print(" Regarder liste de variables si vous voulez voir toutes les variables")
    print("=" * 40)
    resultat = exemple_utilisation()
    
    # try:
    #     # Exemple d'utilisation
    #     resultat = exemple_utilisation()
        
    #     # Instructions pour l'utilisateur
    #     print(f"\n{'='*50}")
    #     print("📋 INSTRUCTIONS D'UTILISATION:")
    #     print("=" * 50)
    #     print("1. Pour un client unique:")
    #     print("   predictor = ChurnPredictor()")
    #     print("   resultat = predictor.predict_single_customer(donnees_client)")
    #     print()
    #     print("2. Pour un fichier CSV:")
    #     print("   resultats = predictor.predict_from_csv('donnees.csv')")
    #     print()
    #     print("3. Assurer-vous que le fichier 'telco_churn_model.joblib' est présent")
        
    # except Exception as e:
    #     print(f" Erreur: {str(e)}")
    #     print("Vérifiez que le fichier modèle existe et est accessible.")
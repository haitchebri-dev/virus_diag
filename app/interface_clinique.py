import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork  # <-- On ajoute le nouveau modèle
from pipeline.trainer import Trainer
from app.api import get_patient_data

def main():
    # 1. Le nouveau patient à diagnostiquer (le même pour tous les modèles)
    nouveau_patient = get_patient_data()
    print(f"Données du nouveau patient (Age, Temp, Toux, Fatigue) : {nouveau_patient}\n")

    # 2. Polymorphisme : n'importe quel modèle héritant de BaseModel
    modeles_a_tester = [LogisticRegression(), NeuralNetwork()]

    # 3. Le Trainer s'appuie sur VirusModelBuilder pour assembler le système
    entraineur = Trainer()
    for modele in modeles_a_tester:
        print(f"TEST AVEC LE MODÈLE : {modele.__class__.__name__}")
        try:
            systeme = entraineur.run_training(modele)
        except FileNotFoundError as e:
            print(f"Erreur : impossible de trouver le fichier de données ({e})")
            return

        # 4. Phase de prédiction via l'objet final VirusDiagnosisSystem
        print(f"Diagnostic final : {systeme.diagnose(nouveau_patient)}\n")


if __name__ == "__main__":
    main()
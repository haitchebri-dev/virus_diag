"""
Point d'entrée de l'entraînement.

Le pipeline n'est plus écrit en procédural : trainer.py se contente de
décrire QUELLES étapes il veut, et délègue la construction à VirusModelBuilder.
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from pipeline.model_builder import VirusModelBuilder
from utils.preprocessing import normalize_data

DATA_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "Data", "patient_data.csv"))


class Trainer:
    """Utilise le Builder pour produire un VirusDiagnosisSystem prêt à l'emploi."""

    def __init__(self, builder=None):
        self.builder = builder or VirusModelBuilder()

    def run_training(self, model, data_path=DATA_PATH, test_ratio=0.2, seed=42):
        print("Démarrage du pipeline d'entraînement...")
        system = (
            self.builder
            .load_data(data_path)
            .preprocess(normalize_data)
            .split(test_ratio=test_ratio, seed=seed)
            .set_model(model)
            .train()
            .evaluate()
            .build()
        )
        print("Fin de l'entraînement.")
        return system


def main():
    trainer = Trainer()
    for model in (LogisticRegression(), NeuralNetwork()):
        print(f"\n=== {model.__class__.__name__} ===")
        system = trainer.run_training(model)
        print(system.summary())


if __name__ == "__main__":
    main()

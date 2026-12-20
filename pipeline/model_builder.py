"""
Design Pattern Builder : VirusModelBuilder.

Construit étape par étape un VirusDiagnosisSystem complet :

    load_data -> preprocess -> split -> set_model -> train -> evaluate -> build

Chaque méthode retourne `self` (interface fluide) et vérifie que l'étape
précédente a bien été faite, ce qui rend l'ordre explicite et testable.
"""
import random

from core.model import BaseModel
from core.diagnosis_system import VirusDiagnosisSystem
from pipeline.evaluator import Evaluator
from utils.preprocessing import load_data, normalize_data


class BuilderError(Exception):
    """Levée quand une étape est appelée dans le mauvais ordre."""


class VirusModelBuilder:
    def __init__(self):
        self.reset()

    def reset(self):
        """Remet le builder à zéro pour construire un nouveau système."""
        self._source = None
        self._X, self._y = None, None
        self._preprocessor = None
        self._X_train = self._y_train = None
        self._X_test = self._y_test = None
        self._model = None
        self._trained = False
        self._metrics = {}
        return self

    # ------------------------------------------------------------------
    # Étape 1 : données
    # ------------------------------------------------------------------
    def load_data(self, filepath=None, X=None, y=None):
        """Charge les données depuis un CSV, ou directement depuis X / y."""
        if filepath is not None:
            self._X, self._y = load_data(filepath)
            self._source = filepath
        elif X is not None and y is not None:
            self._X, self._y = list(X), list(y)
            self._source = "données en mémoire"
        else:
            raise BuilderError("load_data() attend un chemin de fichier ou X et y.")
        if not self._X:
            raise BuilderError("Le jeu de données est vide.")
        print(f"[Builder] Données chargées : {len(self._X)} patients.")
        return self

    # ------------------------------------------------------------------
    # Étape 2 : prétraitement
    # ------------------------------------------------------------------
    def preprocess(self, preprocessor=normalize_data):
        self._require(self._X is not None, "load_data()", "preprocess()")
        self._preprocessor = preprocessor
        self._X = preprocessor(self._X)
        print(f"[Builder] Prétraitement appliqué : {preprocessor.__name__}.")
        return self

    # ------------------------------------------------------------------
    # Étape 3 : découpage entraînement / test
    # ------------------------------------------------------------------
    def split(self, test_ratio=0.2, seed=42):
        self._require(self._preprocessor is not None, "preprocess()", "split()")
        if not 0 < test_ratio < 1:
            raise BuilderError("test_ratio doit être strictement entre 0 et 1.")
        indices = list(range(len(self._X)))
        random.Random(seed).shuffle(indices)
        n_test = max(1, int(len(indices) * test_ratio))
        test_idx, train_idx = indices[:n_test], indices[n_test:]
        self._X_train = [self._X[i] for i in train_idx]
        self._y_train = [self._y[i] for i in train_idx]
        self._X_test = [self._X[i] for i in test_idx]
        self._y_test = [self._y[i] for i in test_idx]
        print(f"[Builder] Découpage : {len(train_idx)} entraînement / {n_test} test.")
        return self

    # ------------------------------------------------------------------
    # Étape 4 : choix du modèle
    # ------------------------------------------------------------------
    def set_model(self, model):
        if not isinstance(model, BaseModel):
            raise BuilderError("Le modèle doit hériter de BaseModel.")
        self._model = model
        self._trained = False
        print(f"[Builder] Modèle choisi : {model.__class__.__name__}.")
        return self

    # ------------------------------------------------------------------
    # Étape 5 : entraînement
    # ------------------------------------------------------------------
    def train(self):
        self._require(self._X_train is not None, "split()", "train()")
        self._require(self._model is not None, "set_model()", "train()")
        print("[Builder] Entraînement...")
        self._model.train(self._X_train, self._y_train)
        self._trained = True
        return self

    # ------------------------------------------------------------------
    # Étape 6 : évaluation
    # ------------------------------------------------------------------
    def evaluate(self):
        self._require(self._trained, "train()", "evaluate()")
        accuracy = Evaluator(self._model).evaluate(self._X_test, self._y_test)
        self._metrics["accuracy"] = accuracy
        return self

    # ------------------------------------------------------------------
    # Produit final
    # ------------------------------------------------------------------
    def build(self):
        """Assemble et retourne le VirusDiagnosisSystem, puis réinitialise le builder."""
        self._require(self._trained, "train()", "build()")
        system = VirusDiagnosisSystem(
            model=self._model,
            preprocessor=self._preprocessor,
            metrics=self._metrics,
            data_info={
                "source": self._source,
                "n_train": len(self._X_train),
                "n_test": len(self._X_test),
            },
        )
        self.reset()
        return system

    # ------------------------------------------------------------------
    @staticmethod
    def _require(condition, etape_requise, etape_courante):
        if not condition:
            raise BuilderError(
                f"{etape_courante} doit être appelée après {etape_requise}."
            )

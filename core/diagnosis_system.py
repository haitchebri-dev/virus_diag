"""
Objet final (Produit) du Design Pattern Builder.

VirusDiagnosisSystem regroupe tous les éléments d'un pipeline IA complet
(données, prétraitement, modèle entraîné, métriques). Il n'est jamais
construit à la main : c'est VirusModelBuilder qui l'assemble étape par étape.
"""
from core.clinical_predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    def __init__(self, model, preprocessor, metrics, data_info):
        self.model = model                  # modèle entraîné (BaseModel)
        self.preprocessor = preprocessor    # fonction appliquée aux données
        self.metrics = dict(metrics)        # ex : {"accuracy": 0.92}
        self.data_info = dict(data_info)    # ex : {"source": ..., "n_train": ...}
        self._predictor = ClinicalPredictor(model=model)

    @property
    def model_name(self):
        return self.model.__class__.__name__

    def diagnose(self, patient_data):
        """Retourne 'Infecté' ou 'Sain' pour un nouveau patient."""
        patient = self.preprocessor([patient_data])[0]
        return self._predictor.diagnose(patient)

    def summary(self):
        lignes = [f"Système de diagnostic : {self.model_name}"]
        for cle, valeur in self.data_info.items():
            lignes.append(f"  - {cle} : {valeur}")
        for nom, valeur in self.metrics.items():
            lignes.append(f"  - {nom} : {valeur * 100:.2f}%")
        return "\n".join(lignes)

    def __repr__(self):
        return f"<VirusDiagnosisSystem model={self.model_name} metrics={self.metrics}>"

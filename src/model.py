"""Entraînement, validation temporelle et inférence du modèle 1N2.

Le modèle est un :class:`xgboost.XGBClassifier` multiclasse
(``objective="multi:softprob"``) entraîné sur les variables produites par
:mod:`src.features`.

Deux précautions méthodologiques structurent ce module :

1. **Validation croisée temporelle**
   (:class:`sklearn.model_selection.TimeSeriesSplit`) :
   on n'évalue jamais le modèle sur des matchs antérieurs à ceux qui ont servi
   à l'entraîner, ce qui évite une fuite temporelle et donne une estimation
   honnête de la performance en conditions réelles.
2. **Encodage des équipes tolérant aux inconnues** : le nom des équipes passe
   par un :class:`src.features.TeamEncoder` qui attribue le code ``-1`` à toute
   équipe absente de l'entraînement, plutôt que de lever une exception.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Final, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit

from .data_loader import PROJECT_ROOT, RESULT_LABELS, odds_to_probabilities
from .reliability import reliability_from_accuracy
from .features import (
    BASE_FEATURE_COLUMNS,
    DEFAULT_MIN_HISTORY,
    DEFAULT_WINDOW,
    ENCODED_FEATURES,
    FEATURE_COLUMNS,
    TeamEncoder,
    build_fixture_frame,
    build_training_matrix,
    class_distribution,
)

MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH: Final[Path] = MODELS_DIR / "xgb_1n2.joblib"
ARTIFACTS_PATH: Final[Path] = MODELS_DIR / "artifacts.joblib"


# --------------------------------------------------------------------------- #
# Configuration et rapports
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparamètres du classifieur XGBoost.

    Les valeurs par défaut sont volontairement très conservatrices (arbres de
    profondeur 2, feuilles lourdes, forte régularisation L2). Elles ont été
    retenues par recherche sur grille en validation temporelle sur près de
    4 000 matchs réels des cinq grands championnats : une configuration plus
    classique (300 à 400 arbres, profondeur 3 ou 4) sur-apprend et perd
    environ 1,8 point de précision.

    Attributes:
        n_estimators: Nombre d'arbres du gradient boosting.
        max_depth: Profondeur maximale d'un arbre.
        learning_rate: Pas d'apprentissage (``eta``).
        subsample: Fraction d'observations échantillonnées par arbre.
        colsample_bytree: Fraction de variables échantillonnées par arbre.
        min_child_weight: Poids minimal d'une feuille (régularisation).
        reg_lambda: Régularisation L2 sur les poids des feuilles.
        random_state: Graine aléatoire pour la reproductibilité.
    """

    n_estimators: int = 60
    max_depth: int = 2
    learning_rate: float = 0.08
    subsample: float = 0.8
    colsample_bytree: float = 0.6
    min_child_weight: float = 25.0
    reg_lambda: float = 10.0
    random_state: int = 42

    def to_params(self) -> Dict[str, object]:
        """Convertit la configuration en arguments pour ``XGBClassifier``.

        Returns:
            Le dictionnaire d'hyperparamètres complété des options fixes
            (objectif multiclasse, métrique, méthode de construction d'arbres).
        """
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "n_jobs": -1,
        }


@dataclass(frozen=True)
class FoldResult:
    """Résultat d'un pli de validation temporelle.

    Attributes:
        fold: Numéro du pli (à partir de 1).
        n_train: Nombre de matchs d'entraînement.
        n_test: Nombre de matchs de test.
        accuracy: Taux de bonnes prédictions sur le pli.
        log_loss: Log-loss multiclasse sur le pli.
    """

    fold: int
    n_train: int
    n_test: int
    accuracy: float
    log_loss: float


@dataclass(frozen=True)
class CVReport:
    """Synthèse de la validation croisée temporelle.

    Attributes:
        folds: Détail pli par pli.
        mean_accuracy: Précision moyenne sur les plis.
        std_accuracy: Écart-type de la précision.
        mean_log_loss: Log-loss moyenne.
        baseline_accuracy: Précision d'un modèle naïf prédisant toujours la
            classe majoritaire (référence basse à battre).
        bookmaker_accuracy: Précision des cotes du bookmaker sur les mêmes
            plis de test (référence haute), ``NaN`` si les cotes sont absentes.
        bookmaker_log_loss: Log-loss des cotes du bookmaker.
        temperature: Température de calibration ajustée hors échantillon.
            Une valeur supérieure à 1 aplatit les probabilités.
    """

    folds: List[FoldResult] = field(default_factory=list)
    mean_accuracy: float = float("nan")
    std_accuracy: float = float("nan")
    mean_log_loss: float = float("nan")
    baseline_accuracy: float = float("nan")
    bookmaker_accuracy: float = float("nan")
    bookmaker_log_loss: float = float("nan")
    temperature: float = 1.0

    @property
    def has_bookmaker_reference(self) -> bool:
        """Indique si une référence bookmaker a pu être calculée."""
        return bool(np.isfinite(self.bookmaker_accuracy))

    @property
    def reliability(self) -> float:
        """Fiabilité du modèle 1N2, entre 0 et 1."""
        return reliability_from_accuracy(
            self.mean_accuracy, self.baseline_accuracy, self.bookmaker_accuracy
        )

    def to_frame(self) -> pd.DataFrame:
        """Restitue le détail des plis sous forme de tableau.

        Returns:
            Un ``DataFrame`` prêt à être affiché dans l'interface.
        """
        return pd.DataFrame(
            [
                {
                    "Pli": fold.fold,
                    "Entraînement": fold.n_train,
                    "Test": fold.n_test,
                    "Précision": round(fold.accuracy, 4),
                    "Log-loss": round(fold.log_loss, 4),
                }
                for fold in self.folds
            ]
        )


# --------------------------------------------------------------------------- #
# Construction et validation du modèle
# --------------------------------------------------------------------------- #


def prepare_design(frame: pd.DataFrame, encoder: TeamEncoder) -> pd.DataFrame:
    """Aligne un tableau de variables sur le format attendu par les modèles.

    Centralise l'ordre des colonnes et l'encodage des équipes, afin que
    l'entraînement et l'inférence ne puissent jamais diverger, quel que soit
    le modèle concerné (issue 1N2 ou marchés dérivés).

    Args:
        frame: Tableau contenant au minimum les colonnes de
            ``BASE_FEATURE_COLUMNS`` ainsi que ``home_team`` et ``away_team``.
        encoder: Encodeur d'équipes ajusté sur les données d'entraînement.

    Returns:
        Un ``DataFrame`` ordonné selon :data:`FEATURE_COLUMNS`, avec les
        équipes encodées en entiers.
    """
    prepared = frame.reindex(columns=list(BASE_FEATURE_COLUMNS)).astype(float)
    prepared[ENCODED_FEATURES[0]] = encoder.transform(frame["home_team"])
    prepared[ENCODED_FEATURES[1]] = encoder.transform(frame["away_team"])
    return prepared[list(FEATURE_COLUMNS)]


def build_classifier(config: Optional[ModelConfig] = None) -> xgb.XGBClassifier:
    """Instancie un classifieur XGBoost multiclasse.

    Args:
        config: Hyperparamètres ; valeurs par défaut si ``None``.

    Returns:
        Un ``XGBClassifier`` non entraîné.
    """
    return xgb.XGBClassifier(**(config or ModelConfig()).to_params())


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Aplatit ou accentue un jeu de probabilités par température.

    Args:
        probabilities: Matrice ``(n, k)`` de probabilités.
        temperature: Facteur ``T``. ``T > 1`` rend le modèle plus prudent.

    Returns:
        Les probabilités renormalisées.
    """
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0)
    if abs(temperature - 1.0) < 1e-6:
        return clipped / clipped.sum(axis=1, keepdims=True)
    logits = np.log(clipped) / temperature
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    scaled = exp / exp.sum(axis=1, keepdims=True)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probabilities: np.ndarray, target: np.ndarray) -> float:
    """Choisit la température qui minimise la log-loss hors échantillon.

    Args:
        probabilities: Prédictions hors échantillon, forme ``(n, k)``.
        target: Issues réelles encodées en entiers.

    Returns:
        La température optimale, bornée entre 0,7 et 2,5. Vaut 1 si trop
        peu d'observations sont disponibles.
    """
    if len(target) < 80 or probabilities.ndim != 2:
        return 1.0
    labels = np.arange(probabilities.shape[1])
    grid = np.linspace(0.7, 2.5, 19)
    losses = [
        float(
            log_loss(
                target, apply_temperature(probabilities, temperature), labels=labels
            )
        )
        for temperature in grid
    ]
    return float(grid[int(np.argmin(losses))])


def time_series_cross_validate(
    features: pd.DataFrame,
    target: np.ndarray,
    config: Optional[ModelConfig] = None,
    n_splits: int = 5,
    reference_probabilities: Optional[np.ndarray] = None,
) -> CVReport:
    """Évalue le modèle par validation croisée temporelle.

    Chaque pli entraîne sur un préfixe chronologique des données et teste sur
    le bloc immédiatement postérieur : la séquence temporelle est donc
    respectée, contrairement à un ``KFold`` classique qui laisserait le modèle
    « voir le futur ».

    Args:
        features: Matrice de variables, triée chronologiquement.
        target: Vecteur d'issues encodées en entiers (0, 1, 2).
        config: Hyperparamètres du modèle.
        n_splits: Nombre de plis temporels.
        reference_probabilities: Probabilités d'une référence externe (cotes
            de bookmaker normalisées), alignées sur ``features``. Évaluées sur
            les mêmes plis de test pour situer le modèle.

    Returns:
        Le rapport :class:`CVReport` agrégeant les métriques des plis.
    """
    n_samples = len(features)
    usable_splits = max(2, min(n_splits, n_samples // 40)) if n_samples >= 80 else 2
    splitter = TimeSeriesSplit(n_splits=usable_splits)
    all_classes = np.arange(len(RESULT_LABELS))

    folds: List[FoldResult] = []
    reference_accuracies: List[float] = []
    reference_losses: List[float] = []
    oof = np.full((n_samples, len(all_classes)), np.nan)

    for index, (train_idx, test_idx) in enumerate(splitter.split(features), start=1):
        if reference_probabilities is not None:
            candidate = np.asarray(reference_probabilities, dtype=float)[test_idx]
            usable = np.isfinite(candidate).all(axis=1)
            if usable.sum() > 0:
                reference_accuracies.append(
                    float(
                        accuracy_score(
                            target[test_idx][usable], candidate[usable].argmax(axis=1)
                        )
                    )
                )
                reference_losses.append(
                    float(
                        log_loss(
                            target[test_idx][usable],
                            candidate[usable],
                            labels=all_classes,
                        )
                    )
                )

        model = build_classifier(config)
        model.fit(features.iloc[train_idx], target[train_idx], verbose=False)

        probabilities = model.predict_proba(features.iloc[test_idx])
        oof[test_idx] = probabilities
        predictions = probabilities.argmax(axis=1)
        folds.append(
            FoldResult(
                fold=index,
                n_train=len(train_idx),
                n_test=len(test_idx),
                accuracy=float(accuracy_score(target[test_idx], predictions)),
                log_loss=float(
                    log_loss(target[test_idx], probabilities, labels=all_classes)
                ),
            )
        )

    accuracies = np.array([fold.accuracy for fold in folds], dtype=float)
    losses = np.array([fold.log_loss for fold in folds], dtype=float)
    class_counts = np.bincount(target, minlength=len(all_classes))
    majority_share = float(class_counts.max()) / len(target)
    usable_oof = np.isfinite(oof).all(axis=1)

    return CVReport(
        folds=folds,
        mean_accuracy=float(accuracies.mean()),
        std_accuracy=float(accuracies.std()),
        mean_log_loss=float(losses.mean()),
        baseline_accuracy=majority_share,
        bookmaker_accuracy=(
            float(np.mean(reference_accuracies))
            if reference_accuracies
            else float("nan")
        ),
        bookmaker_log_loss=(
            float(np.mean(reference_losses)) if reference_losses else float("nan")
        ),
        temperature=fit_temperature(oof[usable_oof], target[usable_oof]),
    )


# --------------------------------------------------------------------------- #
# Prédicteur
# --------------------------------------------------------------------------- #


class MatchPredictor:
    """Modèle entraîné prêt à prédire l'issue d'une rencontre.

    L'objet encapsule le classifieur, l'encodeur d'équipes et l'ordre des
    variables, de sorte que l'inférence ne puisse pas diverger de
    l'entraînement (même colonnes, même ordre, même encodage).

    Attributes:
        model: Le classifieur XGBoost entraîné.
        encoder: L'encodeur d'équipes utilisé à l'entraînement.
        window: Taille de la fenêtre glissante des variables.
        labels: Ordre canonique des classes (``"1"``, ``"N"``, ``"2"``).
        temperature: Température de calibration appliquée à l'inférence.
    """

    def __init__(
        self,
        model: xgb.XGBClassifier,
        encoder: TeamEncoder,
        window: int = DEFAULT_WINDOW,
        labels: Tuple[str, ...] = RESULT_LABELS,
        temperature: float = 1.0,
    ) -> None:
        self.model = model
        self.encoder = encoder
        self.window = window
        self.labels = tuple(labels)
        self.temperature = float(temperature)
        self.feature_names: List[str] = list(FEATURE_COLUMNS)

    # ---------------------------- préparation ----------------------------- #

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Aligne un tableau de variables sur le format attendu par le modèle.

        Args:
            frame: Tableau contenant au minimum les colonnes de
                ``BASE_FEATURE_COLUMNS`` ainsi que ``home_team`` et
                ``away_team``.

        Returns:
            Un ``DataFrame`` ordonné selon :data:`FEATURE_COLUMNS`, avec les
            équipes encodées en entiers.
        """
        return prepare_design(frame, self.encoder)

    # ------------------------------ inférence ----------------------------- #

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Calcule les probabilités des trois issues.

        Args:
            frame: Tableau de variables (une ligne par match à prédire).

        Returns:
            Une matrice ``(n_matchs, 3)`` de probabilités, dans l'ordre
            ``("1", "N", "2")``.
        """
        raw = self.model.predict_proba(self.prepare(frame))
        return apply_temperature(raw, self.temperature)

    def predict_fixture(
        self, matches: pd.DataFrame, home_team: str, away_team: str
    ) -> Tuple[Dict[str, float], pd.Series]:
        """Prédit une rencontre à partir de l'historique brut.

        Args:
            matches: Historique complet des matchs terminés.
            home_team: Équipe recevante.
            away_team: Équipe visiteuse.

        Returns:
            Un couple ``(probabilités, variables)`` où les probabilités sont un
            dictionnaire ``{"1": p1, "N": pN, "2": p2}`` (somme = 1) et où les
            variables sont la ligne de features utilisée pour la prédiction.
        """
        fixture = build_fixture_frame(matches, home_team, away_team, window=self.window)
        probabilities = self.predict_proba(fixture)[0]
        return (
            {label: float(prob) for label, prob in zip(self.labels, probabilities)},
            fixture.iloc[0],
        )

    def unknown_teams(self, *teams: str) -> List[str]:
        """Identifie les équipes absentes du jeu d'entraînement.

        Args:
            *teams: Noms d'équipes à contrôler.

        Returns:
            La liste des équipes inconnues du modèle (encodées en ``-1``).
        """
        return [team for team in teams if not self.encoder.is_known(team)]

    # --------------------------- interprétabilité -------------------------- #

    def global_importance(self, top_n: Optional[int] = None) -> pd.DataFrame:
        """Renvoie l'importance globale des variables (gain moyen).

        Args:
            top_n: Nombre de variables à conserver ; toutes si ``None``.

        Returns:
            Un ``DataFrame`` trié par importance décroissante avec les colonnes
            ``feature``, ``importance`` et ``importance_pct``.
        """
        scores = np.asarray(self.model.feature_importances_, dtype=float)
        frame = pd.DataFrame({"feature": self.feature_names, "importance": scores})
        total = float(frame["importance"].sum()) or 1.0
        frame["importance_pct"] = 100.0 * frame["importance"] / total
        frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
        return frame.head(top_n) if top_n else frame

    def local_contributions(
        self, frame: pd.DataFrame, outcome: str, top_n: Optional[int] = 10
    ) -> pd.DataFrame:
        """Décompose une prédiction en contributions par variable.

        Utilise les valeurs SHAP exactes calculées par XGBoost
        (``pred_contribs=True``) : chaque contribution s'exprime en log-odds et
        indique de combien la variable a poussé la prédiction vers l'issue
        demandée, au-delà du niveau de base.

        Args:
            frame: Ligne(s) de variables ; seule la première est expliquée.
            outcome: Issue à expliquer (``"1"``, ``"N"`` ou ``"2"``).
            top_n: Nombre de variables les plus influentes à conserver.

        Returns:
            Un ``DataFrame`` avec ``feature``, ``value`` (valeur de la variable)
            et ``contribution`` (impact signé en log-odds), trié par impact
            absolu décroissant.

        Raises:
            ValueError: Si ``outcome`` n'est pas une issue valide.
        """
        if outcome not in self.labels:
            raise ValueError(
                f"Issue inconnue : {outcome!r}. Valeurs possibles : {self.labels}."
            )

        prepared = self.prepare(frame).iloc[[0]]
        matrix = xgb.DMatrix(prepared, feature_names=self.feature_names)
        contributions = self.model.get_booster().predict(matrix, pred_contribs=True)

        # Forme attendue en multiclasse : (n_lignes, n_classes, n_variables + 1).
        contributions = np.asarray(contributions)
        if contributions.ndim == 2:  # garde-fou pour les cas binaires
            contributions = contributions[:, np.newaxis, :]
        class_index = self.labels.index(outcome)
        values = contributions[0, class_index, :-1]  # on retire le terme de biais

        result = pd.DataFrame(
            {
                "feature": self.feature_names,
                "value": prepared.iloc[0].to_numpy(dtype=float),
                "contribution": values.astype(float),
            }
        )
        result["abs_contribution"] = result["contribution"].abs()
        result = result.sort_values("abs_contribution", ascending=False).reset_index(
            drop=True
        )
        return result.head(top_n) if top_n else result

    # ------------------------------ persistance ---------------------------- #

    def save(self, path: Optional[Path] = None) -> Path:
        """Sérialise le prédicteur sur disque.

        Args:
            path: Destination ; ``models/xgb_1n2.joblib`` par défaut.

        Returns:
            Le chemin effectivement utilisé.
        """
        import joblib

        target_path = Path(path) if path is not None else DEFAULT_MODEL_PATH
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)
        return target_path

    @staticmethod
    def load(path: Optional[Path] = None) -> "MatchPredictor":
        """Recharge un prédicteur sérialisé.

        Args:
            path: Fichier à charger ; ``models/xgb_1n2.joblib`` par défaut.

        Returns:
            L'instance :class:`MatchPredictor` désérialisée.

        Raises:
            FileNotFoundError: Si le fichier n'existe pas.
        """
        import joblib

        source = Path(path) if path is not None else DEFAULT_MODEL_PATH
        if not source.exists():
            raise FileNotFoundError(f"Aucun modèle sérialisé à l'emplacement {source}.")
        return joblib.load(source)


# --------------------------------------------------------------------------- #
# Point d'entrée d'entraînement
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TrainingArtifacts:
    """Ensemble des objets produits par un entraînement complet.

    Attributes:
        predictor: Le modèle prêt à l'emploi.
        report: Le rapport de validation croisée temporelle.
        training_frame: Le tableau de variables ayant servi à l'entraînement.
        class_shares: Répartition observée des issues dans l'historique.
        markets: Modèles des marchés dérivés (``None`` s'ils sont désactivés).
    """

    predictor: MatchPredictor
    report: CVReport
    training_frame: pd.DataFrame
    class_shares: Dict[str, float]
    markets: Optional[object] = None


def save_training_artifacts(
    artifacts: TrainingArtifacts, path: Optional[Path] = None
) -> Path:
    """Enregistre le modèle entraîné, sans le tableau d'apprentissage.

    Args:
        artifacts: Sortie de :func:`train_predictor`.
        path: Destination ; ``models/artifacts.joblib`` par défaut.

    Returns:
        Le chemin écrit.
    """
    import joblib

    target = Path(path) if path is not None else ARTIFACTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    slim = TrainingArtifacts(
        predictor=artifacts.predictor,
        report=artifacts.report,
        training_frame=pd.DataFrame(),
        class_shares=dict(artifacts.class_shares),
        markets=artifacts.markets,
    )
    joblib.dump(slim, target)
    return target


def load_training_artifacts(
    path: Optional[Path] = None,
) -> Optional[TrainingArtifacts]:
    """Recharge un modèle déjà entraîné, s'il est présent sur le disque.

    Args:
        path: Fichier à lire ; ``models/artifacts.joblib`` par défaut.

    Returns:
        Les artefacts, ou ``None`` s'ils sont absents ou illisibles.
    """
    import joblib

    source = Path(path) if path is not None else ARTIFACTS_PATH
    if not source.exists():
        return None
    try:
        loaded = joblib.load(source)
    except Exception:
        return None
    if not isinstance(loaded, TrainingArtifacts):
        return None
    return loaded


def train_predictor(
    matches: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    min_history: int = DEFAULT_MIN_HISTORY,
    config: Optional[ModelConfig] = None,
    n_splits: int = 5,
    with_markets: bool = True,
) -> TrainingArtifacts:
    """Entraîne le modèle complet à partir de l'historique brut.

    Le déroulé est le suivant : construction des variables sans fuite,
    encodage des équipes, validation croisée temporelle pour estimer la
    performance, puis réentraînement final sur la totalité de l'historique.

    Args:
        matches: Historique des matchs terminés.
        window: Taille de la fenêtre glissante des moyennes.
        min_history: Nombre minimal de matchs disputés par équipe pour qu'une
            rencontre entre dans l'apprentissage.
        config: Hyperparamètres du classifieur.
        n_splits: Nombre de plis de validation temporelle.
        with_markets: Entraîne également les modèles des marchés dérivés
            (« les deux équipes marquent », nombre de buts, etc.).

    Returns:
        Les artefacts d'entraînement (:class:`TrainingArtifacts`).
    """
    features, target, frame = build_training_matrix(
        matches, window=window, min_history=min_history
    )

    encoder = TeamEncoder().fit(
        pd.concat([matches["home_team"], matches["away_team"]], ignore_index=True)
    )

    design = prepare_design(frame, encoder)

    label_to_index = {label: index for index, label in enumerate(RESULT_LABELS)}
    encoded_target = target.map(label_to_index).to_numpy(dtype=int)

    odds_columns = ["odds_home", "odds_draw", "odds_away"]
    reference = (
        odds_to_probabilities(frame[odds_columns].to_numpy(dtype=float))
        if all(column in frame.columns for column in odds_columns)
        else None
    )

    report = time_series_cross_validate(
        design,
        encoded_target,
        config=config,
        n_splits=n_splits,
        reference_probabilities=reference,
    )

    model = build_classifier(config)
    model.fit(design, encoded_target, verbose=False)

    predictor = MatchPredictor(
        model=model,
        encoder=encoder,
        window=window,
        temperature=report.temperature,
    )

    markets = None
    if with_markets:
        # Import local : `src.markets` dépend de ce module, un import en tête
        # de fichier créerait un cycle.
        from .markets import build_market_targets, train_market_models

        markets = train_market_models(
            design=design,
            targets=build_market_targets(matches, frame),
            encoder=encoder,
            config=config,
            n_splits=n_splits,
        )

    return TrainingArtifacts(
        predictor=predictor,
        report=report,
        training_frame=frame,
        class_shares=class_distribution(target),
        markets=markets,
    )

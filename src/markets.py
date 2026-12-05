"""Marchés de paris dérivés : buts, « les deux marquent », double chance.

Au-delà de l'issue 1N2, un match se prête à de nombreux autres paris. Ce
module en couvre deux familles :

1. **Marchés modélisés** : un classifieur binaire XGBoost est entraîné par
   marché (« les deux équipes marquent », « plus de 2,5 buts », « l'équipe à
   domicile marque »...), sur exactement les mêmes variables et la même
   validation temporelle que le modèle 1N2.
2. **Marchés déduits** : la double chance (1X, 12, X2) se calcule exactement
   en sommant les probabilités 1N2. Aucun modèle supplémentaire n'est
   nécessaire, et la cohérence avec l'issue principale est garantie.

Le module fournit enfin de quoi **comparer les marchés entre eux** :
probabilité, cote minimale nécessaire pour que le pari soit rentable, et —
si l'utilisateur saisit les cotes réellement proposées — l'espérance de gain.

Avertissement méthodologique : une probabilité élevée ne fait pas un bon
pari. Un pari n'a de valeur que si la cote offerte dépasse la cote minimale
calculée ici. C'est la raison pour laquelle le module distingue
systématiquement le pari *le plus probable* du pari *le plus rentable*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit

from .data_loader import RESULT_AWAY_WIN, RESULT_DRAW, RESULT_HOME_WIN
from .features import TeamEncoder, fixture_form_signals, head_to_head_market_rates
from .model import ModelConfig, build_classifier, prepare_design
from .reliability import adjust_probability, reliability_from_skill

# --------------------------------------------------------------------------- #
# Définition des marchés
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MarketDefinition:
    """Description d'un marché binaire.

    Attributes:
        key: Identifiant technique du marché.
        label: Libellé affiché à l'utilisateur.
        family: Regroupement thématique (« Buts », « Équipes »...).
        description: Explication courte de la condition de gain.
        resolve: Fonction calculant l'issue réelle à partir des scores.
    """

    key: str
    label: str
    family: str
    description: str
    resolve: Callable[[pd.Series, pd.Series], pd.Series]


def _total_over(threshold: float) -> Callable[[pd.Series, pd.Series], pd.Series]:
    """Construit la règle « total de buts supérieur à un seuil ».

    Args:
        threshold: Seuil de buts (par exemple ``2.5``).

    Returns:
        Une fonction prenant les buts domicile et extérieur et renvoyant
        l'issue booléenne du marché.
    """

    def rule(home_goals: pd.Series, away_goals: pd.Series) -> pd.Series:
        return (home_goals + away_goals) > threshold

    return rule


#: Marchés binaires appris par un modèle dédié.
BINARY_MARKETS: Final[Tuple[MarketDefinition, ...]] = (
    MarketDefinition(
        key="btts",
        label="Les deux équipes marquent",
        family="Buts",
        description="Chaque équipe inscrit au moins un but.",
        resolve=lambda home, away: (home > 0) & (away > 0),
    ),
    MarketDefinition(
        key="over_1_5",
        label="Plus de 1,5 but",
        family="Buts",
        description="Au moins 2 buts dans la rencontre.",
        resolve=_total_over(1.5),
    ),
    MarketDefinition(
        key="over_2_5",
        label="Plus de 2,5 buts",
        family="Buts",
        description="Au moins 3 buts dans la rencontre.",
        resolve=_total_over(2.5),
    ),
    MarketDefinition(
        key="over_3_5",
        label="Plus de 3,5 buts",
        family="Buts",
        description="Au moins 4 buts dans la rencontre.",
        resolve=_total_over(3.5),
    ),
    MarketDefinition(
        key="home_scores",
        label="L'équipe à domicile marque",
        family="Équipes",
        description="L'équipe qui reçoit inscrit au moins un but.",
        resolve=lambda home, away: home > 0,
    ),
    MarketDefinition(
        key="away_scores",
        label="L'équipe à l'extérieur marque",
        family="Équipes",
        description="L'équipe qui se déplace inscrit au moins un but.",
        resolve=lambda home, away: away > 0,
    ),
)

#: Marchés complémentaires, affichés comme l'inverse d'un marché modélisé.
COMPLEMENT_MARKETS: Final[Dict[str, Tuple[str, str]]] = {
    "over_1_5": ("Moins de 1,5 but", "Au plus 1 but dans la rencontre."),
    "over_2_5": ("Moins de 2,5 buts", "Au plus 2 buts dans la rencontre."),
    "over_3_5": ("Moins de 3,5 buts", "Au plus 3 buts dans la rencontre."),
    "btts": ("Une équipe au moins ne marque pas", "Au moins un camp reste muet."),
}

#: Combinaisons de double chance, déduites exactement des probabilités 1N2.
DOUBLE_CHANCE: Final[Tuple[Tuple[str, str, Tuple[str, ...]], ...]] = (
    ("1X", "Domicile ou nul", (RESULT_HOME_WIN, RESULT_DRAW)),
    ("12", "Pas de match nul", (RESULT_HOME_WIN, RESULT_AWAY_WIN)),
    ("X2", "Nul ou extérieur", (RESULT_DRAW, RESULT_AWAY_WIN)),
)

#: Probabilité en deçà de laquelle un marché n'est pas recommandé.
MIN_CONFIDENCE: Final[float] = 0.60

#: Marchés retenus pour désigner « le plus probable ».
HEADLINE_KEYS: Final[Tuple[str, ...]] = (
    "result_1",
    "result_N",
    "result_2",
    "home_scores",
    "away_scores",
    "btts",
    "over_2_5",
)

#: Relais plus couvrant d'un marché (pour le pari le plus sûr).
SAFER_KEYS: Final[Dict[str, str]] = {
    "result_1": "dc_1X",
    "result_2": "dc_X2",
    "over_3_5": "over_2_5",
    "over_2_5": "over_1_5",
    "btts": "home_scores",
}


# --------------------------------------------------------------------------- #
# Rapports de validation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MarketReport:
    """Qualité mesurée d'un marché binaire en validation temporelle.

    Attributes:
        key: Identifiant du marché.
        label: Libellé affiché.
        base_rate: Fréquence observée de l'événement dans l'historique.
        accuracy: Taux de bonnes prédictions du modèle.
        baseline_accuracy: Taux obtenu en prédisant toujours l'issue la plus
            fréquente (référence à battre).
        log_loss: Log-loss binaire.
        brier: Score de Brier du modèle (plus bas = mieux calibré).
        baseline_brier: Score de Brier obtenu en prédisant toujours la
            fréquence de base observée sur la période d'entraînement.
    """

    key: str
    label: str
    base_rate: float = float("nan")
    accuracy: float = float("nan")
    baseline_accuracy: float = float("nan")
    log_loss: float = float("nan")
    brier: float = float("nan")
    baseline_brier: float = float("nan")

    @property
    def lift(self) -> float:
        """Gain de précision par rapport à la référence, en points."""
        return 100.0 * (self.accuracy - self.baseline_accuracy)

    @property
    def brier_skill(self) -> float:
        """Gain de calibration relatif à la référence (*Brier skill score*).

        La précision brute est trompeuse pour un marché déséquilibré : un
        événement qui survient dans 77 % des cas est « prédit » à 77 % par une
        constante. Ce score compare au contraire la qualité des probabilités :
        une valeur positive signifie que le modèle apporte réellement de
        l'information, une valeur nulle ou négative qu'il n'en apporte pas.
        """
        if not np.isfinite(self.baseline_brier) or self.baseline_brier <= 0:
            return float("nan")
        return 1.0 - (self.brier / self.baseline_brier)

    @property
    def is_informative(self) -> bool:
        """Indique si le modèle fait mieux que la fréquence de base."""
        skill = self.brier_skill
        return bool(np.isfinite(skill) and skill > 0)

    @property
    def reliability(self) -> float:
        """Fiabilité du marché, entre 0 et 1."""
        return reliability_from_skill(self.brier_skill)


def reports_to_frame(reports: Sequence[MarketReport]) -> pd.DataFrame:
    """Met en forme les rapports de marchés pour l'affichage.

    Args:
        reports: Rapports produits par :func:`train_market_models`.

    Returns:
        Un ``DataFrame`` lisible, trié par apport décroissant.
    """
    frame = pd.DataFrame(
        [
            {
                "Marché": report.label,
                "Fréquence observée": f"{100.0 * report.base_rate:.1f} %",
                "Précision": f"{100.0 * report.accuracy:.1f} %",
                "Apport en calibration": f"{100.0 * report.brier_skill:+.1f} %",
                "Fiabilité": f"{100.0 * report.reliability:.0f} %",
                "Verdict": (
                    "Informatif"
                    if report.is_informative
                    else "Pas mieux que la fréquence de base"
                ),
                "_skill": report.brier_skill,
            }
            for report in reports
        ]
    )
    if frame.empty:
        return frame
    return frame.sort_values("_skill", ascending=False).drop(columns=["_skill"])


# --------------------------------------------------------------------------- #
# Entraînement
# --------------------------------------------------------------------------- #


def build_market_targets(
    matches: pd.DataFrame, frame: pd.DataFrame
) -> pd.DataFrame:
    """Calcule l'issue réelle de chaque marché pour les matchs d'entraînement.

    Args:
        matches: Historique complet, source des scores.
        frame: Tableau de variables aligné sur les matchs exploitables.

    Returns:
        Un ``DataFrame`` d'entiers 0/1, une colonne par marché binaire, indexé
        comme ``frame``.
    """
    scores = matches.set_index("match_id").loc[
        frame["match_id"], ["home_goals", "away_goals"]
    ]
    home_goals = pd.to_numeric(scores["home_goals"], errors="coerce").astype(float)
    away_goals = pd.to_numeric(scores["away_goals"], errors="coerce").astype(float)

    targets = pd.DataFrame(index=frame.index)
    for market in BINARY_MARKETS:
        outcome = market.resolve(home_goals, away_goals)
        targets[market.key] = np.asarray(outcome, dtype=float)
    return targets


class MarketModels:
    """Ensemble des modèles binaires, un par marché.

    Attributes:
        models: Classifieurs entraînés, indexés par identifiant de marché.
        encoder: Encodeur d'équipes partagé avec le modèle 1N2.
        reports: Qualité mesurée de chaque marché.
        calibrators: Régressions isotoniques ajustées hors échantillon.
    """

    def __init__(
        self,
        models: Dict[str, object],
        encoder: TeamEncoder,
        reports: Sequence[MarketReport] = (),
        calibrators: Optional[Dict[str, IsotonicRegression]] = None,
    ) -> None:
        self.models = dict(models)
        self.encoder = encoder
        self.reports: List[MarketReport] = list(reports)
        self.calibrators: Dict[str, IsotonicRegression] = dict(calibrators or {})

    def predict(self, fixture_frame: pd.DataFrame) -> Dict[str, float]:
        """Prédit la probabilité de chaque marché pour une rencontre.

        Args:
            fixture_frame: Ligne de variables de la rencontre à venir.

        Returns:
            Un dictionnaire ``{identifiant de marché: probabilité}``.
        """
        design = prepare_design(fixture_frame, self.encoder)
        predicted: Dict[str, float] = {}
        for key, model in self.models.items():
            raw = float(model.predict_proba(design)[0, 1])
            calibrator = self.calibrators.get(key)
            if calibrator is not None:
                raw = float(calibrator.predict(np.asarray([raw]))[0])
            predicted[key] = float(np.clip(raw, 0.01, 0.99))
        return predicted

    def report_by_key(self, key: str) -> Optional[MarketReport]:
        """Retrouve le rapport de validation d'un marché.

        Args:
            key: Identifiant du marché.

        Returns:
            Le rapport correspondant, ou ``None`` s'il est absent.
        """
        for report in self.reports:
            if report.key == key:
                return report
        return None


def train_market_models(
    design: pd.DataFrame,
    targets: pd.DataFrame,
    encoder: TeamEncoder,
    config: Optional[ModelConfig] = None,
    n_splits: int = 5,
) -> MarketModels:
    """Entraîne et valide un classifieur binaire par marché.

    Chaque marché suit la même procédure que le modèle 1N2 : validation
    croisée temporelle pour estimer la performance, puis réentraînement final
    sur l'ensemble de l'historique.

    Args:
        design: Matrice de variables déjà encodée, triée chronologiquement.
        targets: Issues réelles des marchés (0/1), alignées sur ``design``.
        encoder: Encodeur d'équipes ajusté.
        config: Hyperparamètres du classifieur.
        n_splits: Nombre de plis temporels.

    Returns:
        Un objet :class:`MarketModels` prêt pour l'inférence.
    """
    splitter = TimeSeriesSplit(n_splits=max(2, n_splits))
    folds = list(splitter.split(design))

    models: Dict[str, object] = {}
    reports: List[MarketReport] = []
    calibrators: Dict[str, IsotonicRegression] = {}

    for market in BINARY_MARKETS:
        y = targets[market.key].to_numpy(dtype=float)
        observed = np.isfinite(y)
        if observed.sum() < len(y) * 0.5 or len(np.unique(y[observed])) < 2:
            continue  # marché inexploitable sur cet historique

        y_int = np.nan_to_num(y, nan=0.0).astype(int)
        oof = np.full(len(y_int), np.nan)

        accuracies, losses, briers = [], [], []
        baseline_accuracies, baseline_briers = [], []
        for train_idx, test_idx in folds:
            model = build_classifier(config)
            model.set_params(objective="binary:logistic", eval_metric="logloss")
            model.fit(design.iloc[train_idx], y_int[train_idx], verbose=False)

            probabilities = model.predict_proba(design.iloc[test_idx])[:, 1]
            oof[test_idx] = probabilities
            truth = y_int[test_idx]
            accuracies.append(
                float(accuracy_score(truth, (probabilities >= 0.5).astype(int)))
            )
            losses.append(float(log_loss(truth, probabilities, labels=[0, 1])))
            briers.append(float(brier_score_loss(truth, probabilities)))

            # Référence : prédire systématiquement la fréquence observée sur
            # la période d'entraînement, sans aucune variable explicative.
            base_rate = float(y_int[train_idx].mean())
            baseline_accuracies.append(
                float(
                    accuracy_score(
                        truth, np.full(len(truth), int(round(base_rate)))
                    )
                )
            )
            baseline_briers.append(
                float(brier_score_loss(truth, np.full(len(truth), base_rate)))
            )

        final_model = build_classifier(config)
        final_model.set_params(objective="binary:logistic", eval_metric="logloss")
        final_model.fit(design, y_int, verbose=False)
        models[market.key] = final_model

        usable = np.isfinite(oof)
        if usable.sum() >= 80 and len(np.unique(y_int[usable])) == 2:
            calibrator = IsotonicRegression(
                y_min=0.02, y_max=0.98, out_of_bounds="clip"
            )
            calibrator.fit(oof[usable], y_int[usable])
            calibrators[market.key] = calibrator

        reports.append(
            MarketReport(
                key=market.key,
                label=market.label,
                base_rate=float(np.mean(y_int)),
                accuracy=float(np.mean(accuracies)),
                baseline_accuracy=float(np.mean(baseline_accuracies)),
                log_loss=float(np.mean(losses)),
                brier=float(np.mean(briers)),
                baseline_brier=float(np.mean(baseline_briers)),
            )
        )

    return MarketModels(
        models=models,
        encoder=encoder,
        reports=reports,
        calibrators=calibrators,
    )


# --------------------------------------------------------------------------- #
# Agrégation et recommandation
# --------------------------------------------------------------------------- #


def build_market_table(
    outcome_probabilities: Dict[str, float],
    market_probabilities: Dict[str, float],
    home_team: str,
    away_team: str,
    models: Optional["MarketModels"] = None,
    outcome_reliability: float = 0.65,
) -> pd.DataFrame:
    """Rassemble tous les marchés dans un tableau comparable.

    Args:
        outcome_probabilities: Probabilités 1N2 du modèle principal.
        market_probabilities: Probabilités des marchés binaires.
        home_team: Nom de l'équipe recevante.
        away_team: Nom de l'équipe visiteuse.
        models: Modèles entraînés, utilisés pour reporter la fiabilité mesurée
            de chaque marché.
        outcome_reliability: Fiabilité du modèle 1N2, appliquée aux issues
            et à la double chance.

    Returns:
        Un ``DataFrame`` trié par probabilité prudente décroissante.
    """
    rows: List[Dict[str, object]] = []

    def market_reliability(key: str) -> Tuple[bool, float]:
        """Renvoie ``(informatif, score de fiabilité)`` pour un marché."""
        if models is None:
            return True, float(outcome_reliability)
        report = models.report_by_key(key)
        if report is None:
            return True, float(outcome_reliability)
        return report.is_informative, report.reliability

    def add_row(
        key: str,
        market: str,
        family: str,
        probability: float,
        informative: bool,
        reliability: float,
    ) -> None:
        """Ajoute une ligne déjà corrigée de l'aléa."""
        forecast = adjust_probability(probability, reliability)
        rows.append(
            {
                "key": key,
                "market": market,
                "family": family,
                "probability": forecast.raw,
                "conservative": forecast.conservative,
                "haircut": forecast.haircut,
                "reliability": forecast.reliability,
                "reliability_label": forecast.reliability_label,
                "informative": informative,
            }
        )

    labels_1n2 = {
        RESULT_HOME_WIN: f"Victoire {home_team}",
        RESULT_DRAW: "Match nul",
        RESULT_AWAY_WIN: f"Victoire {away_team}",
    }
    for label, probability in outcome_probabilities.items():
        add_row(
            f"result_{label}",
            f"{label} · {labels_1n2[label]}",
            "Issue du match",
            float(probability),
            True,
            float(outcome_reliability),
        )

    for code, label, components in DOUBLE_CHANCE:
        probability = sum(outcome_probabilities.get(part, 0.0) for part in components)
        add_row(
            f"dc_{code}",
            f"{code} · {label}",
            "Double chance",
            float(probability),
            True,
            float(outcome_reliability),
        )

    definitions = {market.key: market for market in BINARY_MARKETS}
    for key, probability in market_probabilities.items():
        market = definitions[key]
        label = market.label
        if key == "home_scores":
            label = f"{home_team} marque"
        elif key == "away_scores":
            label = f"{away_team} marque"
        informative, reliability = market_reliability(key)
        add_row(key, label, market.family, float(probability), informative, reliability)
        if key in COMPLEMENT_MARKETS:
            complement_label, _ = COMPLEMENT_MARKETS[key]
            add_row(
                f"not_{key}",
                complement_label,
                market.family,
                1.0 - float(probability),
                informative,
                reliability,
            )

    table = pd.DataFrame(rows)
    table["fair_odds"] = np.where(
        table["conservative"] > 0, 1.0 / table["conservative"], np.nan
    )
    return table.sort_values("conservative", ascending=False).reset_index(drop=True)


def add_expected_value(table: pd.DataFrame, odds: Dict[str, float]) -> pd.DataFrame:
    """Ajoute l'espérance de gain à partir des cotes réellement proposées.

    L'espérance d'une mise unitaire vaut ``probabilité × cote − 1``. Une
    valeur positive signifie que le pari est rentable à long terme *si* la
    probabilité estimée est juste.

    Args:
        table: Tableau produit par :func:`build_market_table`.
        odds: Cotes saisies, indexées par identifiant de marché. Les marchés
            absents ou dont la cote est nulle sont ignorés.

    Returns:
        Une copie du tableau enrichie des colonnes ``offered_odds`` et
        ``expected_value``.
    """
    enriched = table.copy()
    enriched["offered_odds"] = enriched["key"].map(
        {key: value for key, value in odds.items() if value and value > 1.0}
    )
    stake = (
        enriched["conservative"]
        if "conservative" in enriched.columns
        else enriched["probability"]
    )
    enriched["expected_value"] = stake * enriched["offered_odds"] - 1.0
    return enriched


def _row_by_key(table: pd.DataFrame, key: str) -> Optional[pd.Series]:
    """Retrouve une ligne de marché par identifiant.

    Args:
        table: Tableau de marchés.
        key: Identifiant recherché.

    Returns:
        La ligne, ou ``None``.
    """
    matched = table[table["key"] == key]
    if matched.empty:
        return None
    return matched.iloc[0]


def pick_headline(table: pd.DataFrame) -> Optional[pd.Series]:
    """Désigne le marché le plus probable parmi les paris utiles.

    Args:
        table: Tableau produit par :func:`build_market_table`.

    Returns:
        La ligne du marché retenu, ou ``None``.
    """
    if table.empty:
        return None
    subset = table[table["key"].isin(HEADLINE_KEYS)]
    if subset.empty:
        subset = table
    ranked = subset.sort_values("conservative", ascending=False)
    return ranked.iloc[0]


def pick_safer(table: pd.DataFrame, headline: pd.Series) -> pd.Series:
    """Propose un pari plus couvrant à partir du plus probable.

    Une victoire devient une double chance, un « plus de 2,5 » devient
    un « plus de 1,5 ». Si le marché est déjà le plus sûr, il est renvoyé
    tel quel.

    Args:
        table: Tableau de marchés.
        headline: Ligne du marché le plus probable.

    Returns:
        La ligne du pari le plus sûr.
    """
    key = str(headline["key"])
    if key == "result_N":
        candidates = table[table["key"].isin(("dc_1X", "dc_X2"))]
        if not candidates.empty:
            return candidates.sort_values("conservative", ascending=False).iloc[0]
    if key == "btts":
        candidates = table[table["key"].isin(("home_scores", "away_scores"))]
        if not candidates.empty:
            return candidates.sort_values("conservative", ascending=False).iloc[0]

    safer_key = SAFER_KEYS.get(key)
    if safer_key:
        safer = _row_by_key(table, safer_key)
        if safer is not None and safer["key"] != key:
            return safer

    home = _row_by_key(table, "result_1")
    away = _row_by_key(table, "result_2")
    if home is not None and away is not None:
        cover = "dc_1X" if home["conservative"] >= away["conservative"] else "dc_X2"
        alternative = _row_by_key(table, cover)
        if alternative is not None and alternative["key"] != key:
            return alternative
    return headline


def recommend(table: pd.DataFrame) -> Dict[str, object]:
    """Désigne le pari le plus probable et, si possible, le plus rentable.

    Args:
        table: Tableau de marchés, éventuellement enrichi par
            :func:`add_expected_value`.

    Returns:
        Un dictionnaire contenant ``safest`` (le marché le plus probable
        au-dessus du seuil de confiance), ``best_value`` (le marché à
        l'espérance de gain la plus élevée, si des cotes ont été saisies) et
        ``confident`` (booléen indiquant si le seuil de confiance est atteint).
    """
    recommendation: Dict[str, object] = {
        "safest": None,
        "best_value": None,
        "confident": False,
    }
    if table.empty:
        return recommendation

    # On ne recommande que des marchés dont le modèle a démontré l'apport.
    reliable = table[table.get("informative", True)]
    candidates = reliable if not reliable.empty else table
    ranked = (
        candidates.sort_values("conservative", ascending=False)
        if "conservative" in candidates.columns
        else candidates
    )

    safest = ranked.iloc[0]
    recommendation["safest"] = safest
    score = (
        safest["conservative"]
        if "conservative" in safest.index
        else safest["probability"]
    )
    recommendation["confident"] = bool(score >= MIN_CONFIDENCE)

    if "expected_value" in table.columns:
        valued = candidates.dropna(subset=["expected_value"])
        if not valued.empty:
            best = valued.sort_values("expected_value", ascending=False).iloc[0]
            if best["expected_value"] > 0:
                recommendation["best_value"] = best

    return recommendation


#: Marchés mis en avant dans le tableau « forme / confrontations / modèle ».
HIGHLIGHT_MARKETS: Final[Tuple[str, ...]] = (
    "home_scores",
    "away_scores",
    "btts",
    "over_2_5",
    "over_1_5",
    "over_3_5",
)


def build_signal_table(
    matches: pd.DataFrame,
    market_probabilities: Dict[str, float],
    home_team: str,
    away_team: str,
    limit: int = 5,
) -> pd.DataFrame:
    """Croise forme récente, confrontations directes et prédiction du modèle.

    Args:
        matches: Historique complet des matchs.
        market_probabilities: Probabilités des marchés binaires.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        limit: Nombre de matchs récents retenus par équipe.

    Returns:
        Un ``DataFrame`` formaté, une ligne par marché mis en avant.
    """
    form = fixture_form_signals(matches, home_team, away_team, limit=limit)
    h2h = head_to_head_market_rates(matches, home_team, away_team)
    n_h2h = int(h2h.get("n_matches", 0) or 0)

    labels = {
        "home_scores": f"{home_team} marque au moins un but",
        "away_scores": f"{away_team} marque au moins un but",
        "btts": "Les deux équipes marquent",
        "over_1_5": "Plus de 1,5 but",
        "over_2_5": "Plus de 2,5 buts",
        "over_3_5": "Plus de 3,5 buts",
    }
    n_home = int(form.get("n_home", 0) or 0)
    n_away = int(form.get("n_away", 0) or 0)
    form_header = f"Forme ({n_home}+{n_away} matchs)"
    h2h_header = f"Confrontations ({n_h2h})" if n_h2h else "Confrontations"

    rows: List[Dict[str, str]] = []
    for key in HIGHLIGHT_MARKETS:
        model_prob = market_probabilities.get(key, np.nan)
        rows.append(
            {
                "Marché": labels[key],
                form_header: _format_rate(form.get(key, np.nan)),
                h2h_header: _format_rate(h2h.get(key, np.nan)),
                "Modèle": _format_rate(model_prob),
            }
        )
    return pd.DataFrame(rows)


def _format_rate(value: float) -> str:
    """Met en forme un taux en pourcentage.

    Args:
        value: Taux compris entre 0 et 1.

    Returns:
        Le pourcentage, ou ``"—"`` si la valeur est manquante.
    """
    return "—" if pd.isna(value) else f"{100.0 * float(value):.0f} %"


def format_market_table(table: pd.DataFrame) -> pd.DataFrame:
    """Met en forme le tableau des marchés pour l'affichage.

    Args:
        table: Tableau produit par :func:`build_market_table`, éventuellement
            enrichi des cotes et espérances.

    Returns:
        Un ``DataFrame`` entièrement formaté en chaînes de caractères.
    """
    formatted = pd.DataFrame(
        {
            "Catégorie": table["family"],
            "Pari": table["market"],
            "Chance retenue": (100.0 * table["conservative"]).map("{:.0f} %".format),
            "Le modèle disait": (100.0 * table["probability"]).map("{:.0f} %".format),
        }
    )
    return formatted

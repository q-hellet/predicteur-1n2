"""Ingénierie des variables (feature engineering) pour la prédiction 1N2.

Principes retenus :

* **Aucune fuite de données** : toutes les variables d'un match sont calculées
  exclusivement à partir des rencontres *antérieures* (décalage ``shift(1)``
  avant toute moyenne glissante).
* **Format long intermédiaire** : chaque match est éclaté en deux lignes
  (une par équipe), ce qui permet de calculer les formes glissantes une seule
  fois, puis de recomposer une ligne par match.
* **Symétrie stricte** entre l'entraînement et l'inférence : une rencontre à
  venir est simplement ajoutée à l'historique comme une ligne supplémentaire,
  puis traitée par le même pipeline.

Variables produites, pour chaque camp (``home_`` / ``away_``) :

* moyenne glissante des buts marqués / encaissés sur les ``window`` derniers matchs ;
* moyenne glissante des tirs cadrés pour / contre ;
* indice de domination récent (part des tirs et des corners du match) ;
* forme récente (points par match sur la fenêtre) ;
* rendement spécifique au lieu (domicile ou extérieur selon le camp) ;
* ratio domicile/extérieur des buts marqués.

S'y ajoutent les écarts (différentiels) entre les deux équipes, qui sont
généralement les variables les plus discriminantes pour un modèle d'arbres.
"""

from __future__ import annotations

from typing import Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .data_loader import RESULT_AWAY_WIN, RESULT_DRAW, RESULT_HOME_WIN, validate_matches

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #

DEFAULT_WINDOW: Final[int] = 5
DEFAULT_MIN_HISTORY: Final[int] = 5
FIXTURE_MATCH_ID: Final[int] = -1

#: Statistiques brutes sur lesquelles on applique une moyenne glissante.
_ROLLING_SOURCES: Final[Tuple[str, ...]] = (
    "goals_for",
    "goals_against",
    "sot_for",
    "sot_against",
    "dominance",
    "points",
)

#: Statistiques agrégées sur tout le passé de l'équipe (target encoding temporel).
_STRENGTH_SOURCES: Final[Tuple[str, ...]] = (
    "goals_for",
    "goals_against",
    "points",
)

#: Poids du prior de ligue dans le lissage des forces, en nombre de matchs.
_STRENGTH_SMOOTHING: Final[float] = 6.0

#: Variables numériques calculées pour chacun des deux camps.
_SIDE_FEATURES: Final[Tuple[str, ...]] = (
    "avg_goals_for",
    "avg_goals_against",
    "avg_sot_for",
    "avg_sot_against",
    "avg_dominance",
    "form_points",
    "venue_goals",
    "venue_points",
    "venue_ratio",
    "strength_goals_for",
    "strength_goals_against",
    "strength_points",
)

#: Variables de différentiel entre l'équipe à domicile et l'équipe à l'extérieur.
DIFF_FEATURES: Final[Tuple[str, ...]] = (
    "diff_avg_goals_for",
    "diff_avg_goals_against",
    "diff_avg_sot_for",
    "diff_avg_dominance",
    "diff_form_points",
    "diff_venue_goals",
    "diff_strength_points",
    "diff_strength_goals_for",
    "diff_strength_goals_against",
    "diff_expected_margin",
)

#: Variables issues des confrontations directes entre les deux équipes.
#:
#: Elles sont calculées et affichées, mais **volontairement exclues** des
#: variables du modèle : mesurées en validation temporelle sur près de
#: 4 000 matchs, elles n'apportent aucun gain (52,05 % de précision avec,
#: 52,08 % sans). Sur trois saisons, un quart des affiches n'a aucun
#: précédent et la médiane n'est que d'une à deux confrontations, ce qui est
#: trop peu pour porter un signal exploitable.
H2H_FEATURES: Final[Tuple[str, ...]] = (
    "h2h_matches",
    "h2h_home_win_rate",
    "h2h_draw_rate",
    "h2h_avg_goals",
    "h2h_btts_rate",
)

#: Colonnes catégorielles encodées (ajoutées par :mod:`src.model`).
ENCODED_FEATURES: Final[Tuple[str, str]] = ("home_team_id", "away_team_id")

#: Variables numériques du modèle, hors encodage des équipes.
BASE_FEATURE_COLUMNS: Final[Tuple[str, ...]] = tuple(
    [f"home_{name}" for name in _SIDE_FEATURES]
    + [f"away_{name}" for name in _SIDE_FEATURES]
    + list(DIFF_FEATURES)
)

#: Ensemble complet des variables attendues par le modèle, dans l'ordre.
FEATURE_COLUMNS: Final[Tuple[str, ...]] = BASE_FEATURE_COLUMNS + ENCODED_FEATURES

#: Libellés lisibles utilisés dans les graphiques de l'interface.
FEATURE_LABELS: Final[Dict[str, str]] = {
    "home_avg_goals_for": "Domicile · buts marqués (moy. glissante)",
    "home_avg_goals_against": "Domicile · buts encaissés (moy. glissante)",
    "home_avg_sot_for": "Domicile · tirs cadrés (moy. glissante)",
    "home_avg_sot_against": "Domicile · tirs cadrés concédés",
    "home_avg_dominance": "Domicile · indice de domination",
    "home_form_points": "Domicile · forme (pts/match)",
    "home_venue_goals": "Domicile · buts marqués à domicile",
    "home_venue_points": "Domicile · points pris à domicile",
    "home_venue_ratio": "Domicile · ratio dom./ext.",
    "home_strength_goals_for": "Domicile · force offensive (tout le passé)",
    "home_strength_goals_against": "Domicile · fragilité défensive (tout le passé)",
    "home_strength_points": "Domicile · niveau général (pts/match)",
    "away_avg_goals_for": "Extérieur · buts marqués (moy. glissante)",
    "away_avg_goals_against": "Extérieur · buts encaissés (moy. glissante)",
    "away_avg_sot_for": "Extérieur · tirs cadrés (moy. glissante)",
    "away_avg_sot_against": "Extérieur · tirs cadrés concédés",
    "away_avg_dominance": "Extérieur · indice de domination",
    "away_form_points": "Extérieur · forme (pts/match)",
    "away_venue_goals": "Extérieur · buts marqués à l'extérieur",
    "away_venue_points": "Extérieur · points pris à l'extérieur",
    "away_venue_ratio": "Extérieur · ratio dom./ext.",
    "away_strength_goals_for": "Extérieur · force offensive (tout le passé)",
    "away_strength_goals_against": "Extérieur · fragilité défensive (tout le passé)",
    "away_strength_points": "Extérieur · niveau général (pts/match)",
    "diff_avg_goals_for": "Écart de buts marqués",
    "diff_avg_goals_against": "Écart de buts encaissés",
    "diff_avg_sot_for": "Écart de tirs cadrés",
    "diff_avg_dominance": "Écart de domination",
    "diff_form_points": "Écart de forme",
    "diff_venue_goals": "Écart de rendement au lieu du match",
    "diff_strength_points": "Écart de niveau général",
    "diff_strength_goals_for": "Écart de force offensive",
    "diff_strength_goals_against": "Écart de fragilité défensive",
    "diff_expected_margin": "Écart de buts attendu (attaque vs défense)",
    "h2h_matches": "Confrontations directes connues",
    "h2h_home_win_rate": "Confrontations · taux de victoire du domicile",
    "h2h_draw_rate": "Confrontations · taux de nuls",
    "h2h_avg_goals": "Confrontations · buts par match",
    "h2h_btts_rate": "Confrontations · taux de « les deux marquent »",
    "home_team_id": "Identité de l'équipe à domicile",
    "away_team_id": "Identité de l'équipe à l'extérieur",
}

_RATIO_BOUNDS: Final[Tuple[float, float]] = (0.2, 5.0)
_RATIO_EPSILON: Final[float] = 0.05


# --------------------------------------------------------------------------- #
# Encodage des équipes
# --------------------------------------------------------------------------- #


class TeamEncoder:
    """Encodeur d'équipes robuste aux libellés inconnus.

    Enveloppe un :class:`sklearn.preprocessing.LabelEncoder` en réservant le
    code ``-1`` aux équipes absentes du jeu d'entraînement. Cela évite
    l'exception ``ValueError: y contains previously unseen labels`` levée par
    scikit-learn lorsqu'une nouvelle équipe (promue, sélection amicale, faute de
    frappe) apparaît à l'inférence.

    Attributes:
        unknown_code: Code renvoyé pour toute équipe inconnue.
    """

    unknown_code: int = -1

    def __init__(self) -> None:
        self._encoder: LabelEncoder = LabelEncoder()
        self._known: Dict[str, int] = {}
        self._fitted: bool = False

    @property
    def classes_(self) -> List[str]:
        """Liste des équipes connues, dans l'ordre de leur code."""
        return list(self._encoder.classes_) if self._fitted else []

    @property
    def is_fitted(self) -> bool:
        """Indique si l'encodeur a déjà été ajusté."""
        return self._fitted

    def fit(self, teams: Sequence[str]) -> "TeamEncoder":
        """Ajuste l'encodeur sur l'ensemble des équipes connues.

        Args:
            teams: Noms d'équipes observés à l'entraînement.

        Returns:
            L'instance elle-même, pour permettre le chaînage.
        """
        cleaned = pd.Series(list(teams), dtype="object").astype(str).str.strip()
        self._encoder.fit(cleaned.unique())
        self._known = {name: idx for idx, name in enumerate(self._encoder.classes_)}
        self._fitted = True
        return self

    def transform(self, teams: Sequence[str]) -> np.ndarray:
        """Transforme des noms d'équipes en codes entiers.

        Args:
            teams: Noms d'équipes à encoder.

        Returns:
            Un tableau d'entiers ; les équipes inconnues valent ``-1``.

        Raises:
            RuntimeError: Si l'encodeur n'a pas encore été ajusté.
        """
        if not self._fitted:
            raise RuntimeError("TeamEncoder doit être ajusté avant transformation.")
        cleaned = pd.Series(list(teams), dtype="object").astype(str).str.strip()
        return cleaned.map(self._known).fillna(self.unknown_code).astype(int).to_numpy()

    def fit_transform(self, teams: Sequence[str]) -> np.ndarray:
        """Ajuste l'encodeur puis transforme les données fournies.

        Args:
            teams: Noms d'équipes d'entraînement.

        Returns:
            Les codes entiers correspondants.
        """
        return self.fit(teams).transform(teams)

    def is_known(self, team: str) -> bool:
        """Indique si une équipe fait partie du vocabulaire appris.

        Args:
            team: Nom de l'équipe à tester.

        Returns:
            ``True`` si l'équipe est connue du modèle.
        """
        return str(team).strip() in self._known


# --------------------------------------------------------------------------- #
# Construction du format long
# --------------------------------------------------------------------------- #


def _as_float(column: pd.Series) -> np.ndarray:
    """Convertit une colonne en tableau de flottants, ``NaN`` pour les manquants.

    Args:
        column: Colonne potentiellement typée ``Int64`` ou ``object``.

    Returns:
        Un tableau NumPy de type ``float64``.
    """
    return pd.to_numeric(column, errors="coerce").astype("float64").to_numpy()


def _share(for_values: np.ndarray, against_values: np.ndarray) -> np.ndarray:
    """Calcule la part d'une équipe dans un total de match.

    Args:
        for_values: Volume réalisé par l'équipe.
        against_values: Volume réalisé par l'adversaire.

    Returns:
        Une part comprise entre 0 et 1 (0,5 si le total est nul), ``NaN`` si
        l'une des deux valeurs est manquante.
    """
    total = for_values + against_values
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, for_values / total, 0.5)
    missing = np.isnan(for_values) | np.isnan(against_values)
    return np.where(missing, np.nan, share)


def _dominance_index(
    shots_for: np.ndarray,
    shots_against: np.ndarray,
    corners_for: np.ndarray,
    corners_against: np.ndarray,
) -> np.ndarray:
    """Calcule un indice de domination territoriale, exprimé en pourcentage.

    Les sources publiques de résultats ne publient pas la possession de balle.
    Cet indice la remplace en moyennant la part des tirs et la part des corners
    du match : il mesure la même chose — la capacité à imposer son jeu — à
    partir de données systématiquement disponibles.

    Args:
        shots_for: Tirs tentés par l'équipe.
        shots_against: Tirs tentés par l'adversaire.
        corners_for: Corners obtenus par l'équipe.
        corners_against: Corners obtenus par l'adversaire.

    Returns:
        Un indice entre 0 et 100 ; 50 signifie un match parfaitement équilibré.
    """
    shot_share = _share(shots_for, shots_against)
    corner_share = _share(corners_for, corners_against)
    combined = np.where(
        np.isnan(corner_share),
        shot_share,
        np.where(
            np.isnan(shot_share), corner_share, 0.5 * (shot_share + corner_share)
        ),
    )
    return 100.0 * combined


def compute_head_to_head(matches: pd.DataFrame) -> pd.DataFrame:
    """Calcule l'historique des confrontations directes entre les deux équipes.

    Pour chaque rencontre, on agrège les **affrontements antérieurs** entre les
    mêmes adversaires, quel que soit le camp occupé à l'époque. Les paires sont
    identifiées par les deux noms triés alphabétiquement, de sorte qu'un
    aller et un retour appartiennent bien à la même série.

    Args:
        matches: Historique des matchs, rencontres à venir incluses.

    Returns:
        Un ``DataFrame`` indexé sur ``match_id`` contenant les colonnes de
        :data:`H2H_FEATURES`. Les taux valent ``NaN`` tant qu'aucune
        confrontation antérieure n'est connue.
    """
    frame = matches.sort_values(["date", "match_id"]).reset_index(drop=True)

    home = frame["home_team"].to_numpy(dtype=object)
    away = frame["away_team"].to_numpy(dtype=object)
    home_is_first = home <= away
    first = np.where(home_is_first, home, away)
    second = np.where(home_is_first, away, home)
    frame["_pair"] = pd.Series(first, dtype=object) + " ⟷ " + pd.Series(
        second, dtype=object
    )

    home_goals = _as_float(frame["home_goals"])
    away_goals = _as_float(frame["away_goals"])
    goals_first = np.where(home_is_first, home_goals, away_goals)
    goals_second = np.where(home_is_first, away_goals, home_goals)

    unplayed = np.isnan(home_goals) | np.isnan(away_goals)
    frame["_first_win"] = np.where(unplayed, np.nan, goals_first > goals_second)
    frame["_draw"] = np.where(unplayed, np.nan, goals_first == goals_second)
    frame["_total_goals"] = goals_first + goals_second
    frame["_btts"] = np.where(
        unplayed, np.nan, (goals_first > 0) & (goals_second > 0)
    )

    grouped = frame.groupby("_pair", sort=False)
    result = pd.DataFrame({"match_id": frame["match_id"].to_numpy()})
    result["h2h_matches"] = grouped.cumcount().astype(float)

    sources = {
        "_first_win": "_first_win_rate",
        "_draw": "h2h_draw_rate",
        "_total_goals": "h2h_avg_goals",
        "_btts": "h2h_btts_rate",
    }
    for source, target in sources.items():
        result[target] = grouped[source].transform(
            lambda series: series.shift(1).expanding(min_periods=1).mean()
        ).to_numpy()

    # Les taux sont stockés du point de vue de l'équipe « première » dans
    # l'ordre alphabétique : on les réoriente vers l'équipe qui reçoit.
    first_win_rate = result["_first_win_rate"].to_numpy()
    draw_rate = result["h2h_draw_rate"].to_numpy()
    result["h2h_home_win_rate"] = np.clip(
        np.where(home_is_first, first_win_rate, 1.0 - first_win_rate - draw_rate),
        0.0,
        1.0,
    )
    result = result.drop(columns=["_first_win_rate"])

    no_history = result["h2h_matches"] <= 0
    rate_columns = [column for column in H2H_FEATURES if column != "h2h_matches"]
    result.loc[no_history, rate_columns] = np.nan

    return result[["match_id", *H2H_FEATURES]]


def head_to_head_results(
    matches: pd.DataFrame, home_team: str, away_team: str, limit: int = 8
) -> pd.DataFrame:
    """Liste les confrontations directes passées entre deux équipes.

    Args:
        matches: Historique complet des matchs.
        home_team: Équipe qui reçoit lors de la rencontre à venir.
        away_team: Équipe qui se déplace.
        limit: Nombre maximal de confrontations renvoyées (les plus récentes).

    Returns:
        Un ``DataFrame`` lisible : date, championnat, score, et issue vue
        depuis l'équipe qui reçoit lors de la rencontre à venir.
    """
    pair = (
        (matches["home_team"] == home_team) & (matches["away_team"] == away_team)
    ) | ((matches["home_team"] == away_team) & (matches["away_team"] == home_team))
    played = matches.loc[pair].sort_values("date", ascending=False).head(limit)

    if played.empty:
        return pd.DataFrame(
            columns=["Date", "Championnat", "Rencontre", "Score", f"Issue {home_team}"]
        )

    reference_at_home = played["home_team"] == home_team
    goals_reference = played["home_goals"].where(
        reference_at_home, played["away_goals"]
    )
    goals_opponent = played["away_goals"].where(
        reference_at_home, played["home_goals"]
    )
    outcome = np.select(
        [goals_reference > goals_opponent, goals_reference == goals_opponent],
        ["Victoire", "Nul"],
        default="Défaite",
    )

    return pd.DataFrame(
        {
            "Date": played["date"].dt.strftime("%d/%m/%Y").to_numpy(),
            "Championnat": played.get(
                "league", pd.Series("—", index=played.index)
            ).to_numpy(),
            "Rencontre": (
                played["home_team"] + " - " + played["away_team"]
            ).to_numpy(),
            "Score": [
                f"{int(h)} - {int(a)}"
                for h, a in zip(played["home_goals"], played["away_goals"])
            ],
            f"Issue {home_team}": outcome,
        }
    )


def to_team_log(matches: pd.DataFrame) -> pd.DataFrame:
    """Éclate l'historique en une ligne par équipe et par match.

    Args:
        matches: Historique des matchs au format large.

    Returns:
        Un ``DataFrame`` trié par équipe puis par date, avec les statistiques
        exprimées du point de vue de l'équipe (``goals_for``, ``points``, ...).
    """
    def _side(is_home: bool) -> pd.DataFrame:
        prefix, other = ("home", "away") if is_home else ("away", "home")
        frame = pd.DataFrame(
            {
                "match_id": matches["match_id"].to_numpy(),
                "date": matches["date"].to_numpy(),
                "team": matches[f"{prefix}_team"].to_numpy(),
                "opponent": matches[f"{other}_team"].to_numpy(),
                "is_home": is_home,
                "goals_for": _as_float(matches[f"{prefix}_goals"]),
                "goals_against": _as_float(matches[f"{other}_goals"]),
                "sot_for": _as_float(matches[f"{prefix}_shots_on_target"]),
                "sot_against": _as_float(matches[f"{other}_shots_on_target"]),
                "dominance": _dominance_index(
                    shots_for=_as_float(matches[f"{prefix}_shots"]),
                    shots_against=_as_float(matches[f"{other}_shots"]),
                    corners_for=_as_float(matches[f"{prefix}_corners"]),
                    corners_against=_as_float(matches[f"{other}_corners"]),
                ),
            }
        )
        return frame

    log = pd.concat([_side(True), _side(False)], ignore_index=True)

    # Points au classement, du point de vue de l'équipe (NaN si match à venir).
    goal_margin = log["goals_for"] - log["goals_against"]
    log["points"] = np.select(
        [goal_margin > 0, goal_margin == 0, goal_margin < 0],
        [3.0, 1.0, 0.0],
        default=np.nan,
    )
    log.loc[goal_margin.isna(), "points"] = np.nan

    return log.sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def _add_rolling_features(log: pd.DataFrame, window: int) -> pd.DataFrame:
    """Ajoute les moyennes glissantes (globales et par lieu) au format long.

    Args:
        log: Journal long produit par :func:`to_team_log`.
        window: Nombre de matchs de la fenêtre glissante.

    Returns:
        Le journal enrichi des colonnes ``avg_*``, ``venue_*`` et ``played_before``.
    """
    frame = log.copy()
    frame["played_before"] = frame.groupby("team", sort=False).cumcount()

    # 1. Moyennes glissantes globales, décalées d'un match (anti-fuite).
    for source in _ROLLING_SOURCES:
        frame[f"avg_{source}"] = frame.groupby("team", sort=False)[source].transform(
            lambda series: series.shift(1).rolling(window, min_periods=1).mean()
        )

    # 2. Moyennes glissantes par lieu, match courant inclus (utilisées ensuite
    #    de manière strictement décalée, voir étape 3).
    for source in ("goals_for", "points"):
        frame[f"_venue_{source}"] = frame.groupby(
            ["team", "is_home"], sort=False
        )[source].transform(lambda series: series.rolling(window, min_periods=1).mean())

    # 3. Pour chaque ligne, dernier rendement connu à domicile ET à l'extérieur,
    #    en n'utilisant que des matchs antérieurs.
    for source in ("goals_for", "points"):
        for venue_flag, venue_name in ((True, "home"), (False, "away")):
            masked = frame[f"_venue_{source}"].where(frame["is_home"] == venue_flag)
            frame[f"{venue_name}_venue_{source}"] = masked.groupby(
                frame["team"], sort=False
            ).transform(lambda series: series.shift(1).ffill())
        frame.drop(columns=[f"_venue_{source}"], inplace=True)

    # 4. Rendement au lieu du match courant + ratio domicile / extérieur.
    frame["venue_goals"] = np.where(
        frame["is_home"], frame["home_venue_goals_for"], frame["away_venue_goals_for"]
    )
    frame["venue_points"] = np.where(
        frame["is_home"], frame["home_venue_points"], frame["away_venue_points"]
    )
    frame["venue_ratio"] = _safe_ratio(
        frame["home_venue_goals_for"], frame["away_venue_goals_for"]
    )

    frame["form_points"] = frame["avg_points"]
    return _add_strength_features(frame)


def _add_strength_features(
    frame: pd.DataFrame, smoothing: float = _STRENGTH_SMOOTHING
) -> pd.DataFrame:
    """Ajoute les variables de force « long terme » de chaque équipe.

    Il s'agit d'un *target encoding* temporel : pour chaque équipe et chaque
    date, on calcule la moyenne de ses performances sur **tout** son passé,
    lissée vers la moyenne de la ligue (elle-même calculée de façon strictement
    antérieure). Deux avantages sur la fenêtre glissante courte :

    * l'estimation de la force réelle est bien moins bruitée (une fenêtre de
      5 matchs de football a un rapport signal/bruit très faible) ;
    * une équipe peu représentée, voire inconnue, se voit attribuer la valeur
      moyenne de la ligue plutôt qu'une valeur aberrante.

    Args:
        frame: Journal long enrichi des moyennes glissantes.
        smoothing: Poids du prior de ligue, exprimé en nombre de matchs
            équivalents (plus la valeur est élevée, plus le lissage est fort).

    Returns:
        Le journal enrichi des colonnes ``strength_*``.
    """
    matches_played = frame["played_before"].astype(float)

    for source in _STRENGTH_SOURCES:
        # Prior : moyenne de la ligue sur les matchs strictement antérieurs.
        chronological = frame[["date", "match_id", source]].sort_values(
            ["date", "match_id"]
        )
        league_prior = (
            chronological[source].shift(1).expanding(min_periods=1).mean().bfill()
        )

        # Moyenne de l'équipe sur tout son passé (décalée d'un match).
        team_mean = frame.groupby("team", sort=False)[source].transform(
            lambda series: series.shift(1).expanding(min_periods=1).mean()
        )
        past_total = (team_mean * matches_played).fillna(0.0)

        frame[f"strength_{source}"] = (past_total + smoothing * league_prior) / (
            matches_played + smoothing
        )

    return frame


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Calcule un ratio borné, robuste aux dénominateurs nuls ou manquants.

    Args:
        numerator: Numérateur du ratio.
        denominator: Dénominateur du ratio.

    Returns:
        Le ratio borné à ``[0.2 ; 5.0]``; ``NaN`` si l'une des valeurs manque.
    """
    ratio = numerator / denominator.where(denominator.abs() > _RATIO_EPSILON)
    ratio = ratio.where(~denominator.abs().le(_RATIO_EPSILON), _RATIO_BOUNDS[1])
    ratio = ratio.clip(*_RATIO_BOUNDS)
    return ratio.where(numerator.notna() & denominator.notna())


# --------------------------------------------------------------------------- #
# Recomposition au format « un match = une ligne »
# --------------------------------------------------------------------------- #


def build_match_frame(
    matches: pd.DataFrame, window: int = DEFAULT_WINDOW
) -> pd.DataFrame:
    """Construit le tableau de variables, une ligne par match.

    Args:
        matches: Historique des matchs (les rencontres futures, sans score,
            sont acceptées et conservées).
        window: Taille de la fenêtre glissante, en nombre de matchs.

    Returns:
        Un ``DataFrame`` contenant les métadonnées du match
        (``match_id``, ``date``, ``home_team``, ``away_team``, ``result``),
        les colonnes de :data:`BASE_FEATURE_COLUMNS` et les compteurs
        d'historique ``home_played_before`` / ``away_played_before``.

    Raises:
        ValueError: Si ``window`` est inférieur à 1.
    """
    if window < 1:
        raise ValueError("`window` doit valoir au moins 1.")

    log = _add_rolling_features(to_team_log(matches), window=window)

    keep = ["match_id", *_SIDE_FEATURES, "played_before"]
    home_side = log.loc[log["is_home"], keep].add_prefix("home_")
    away_side = log.loc[~log["is_home"], keep].add_prefix("away_")

    meta_columns = [
        "match_id",
        "date",
        "league",
        "home_team",
        "away_team",
        "result",
        "odds_home",
        "odds_draw",
        "odds_away",
    ]
    meta = matches[[c for c in meta_columns if c in matches.columns]].copy()

    frame = (
        meta.merge(home_side, left_on="match_id", right_on="home_match_id", how="left")
        .merge(away_side, left_on="match_id", right_on="away_match_id", how="left")
        .drop(columns=["home_match_id", "away_match_id"])
    )

    # Différentiels domicile - extérieur.
    frame["diff_avg_goals_for"] = (
        frame["home_avg_goals_for"] - frame["away_avg_goals_for"]
    )
    frame["diff_avg_goals_against"] = (
        frame["home_avg_goals_against"] - frame["away_avg_goals_against"]
    )
    frame["diff_avg_sot_for"] = frame["home_avg_sot_for"] - frame["away_avg_sot_for"]
    frame["diff_avg_dominance"] = (
        frame["home_avg_dominance"] - frame["away_avg_dominance"]
    )
    frame["diff_form_points"] = frame["home_form_points"] - frame["away_form_points"]
    frame["diff_venue_goals"] = frame["home_venue_goals"] - frame["away_venue_goals"]
    frame["diff_strength_points"] = (
        frame["home_strength_points"] - frame["away_strength_points"]
    )
    frame["diff_strength_goals_for"] = (
        frame["home_strength_goals_for"] - frame["away_strength_goals_for"]
    )
    frame["diff_strength_goals_against"] = (
        frame["home_strength_goals_against"] - frame["away_strength_goals_against"]
    )

    # Écart de buts attendu : l'attaque de chaque camp est confrontée à la
    # défense adverse, ce qui résume en une seule variable le rapport de force.
    expected_home_goals = 0.5 * (
        frame["home_strength_goals_for"] + frame["away_strength_goals_against"]
    )
    expected_away_goals = 0.5 * (
        frame["away_strength_goals_for"] + frame["home_strength_goals_against"]
    )
    frame["diff_expected_margin"] = expected_home_goals - expected_away_goals

    frame = frame.merge(compute_head_to_head(matches), on="match_id", how="left")

    return frame.sort_values(["date", "match_id"]).reset_index(drop=True)


def build_training_matrix(
    matches: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    min_history: int = DEFAULT_MIN_HISTORY,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Prépare la matrice d'apprentissage à partir de l'historique.

    Args:
        matches: Historique des matchs terminés.
        window: Taille de la fenêtre glissante.
        min_history: Nombre minimal de matchs déjà disputés par *chacune* des
            deux équipes pour qu'une rencontre soit exploitable.

    Returns:
        Le triplet ``(X, y, frame)`` où ``X`` contient les variables numériques
        (sans encodage des équipes), ``y`` les issues ``"1"``/``"N"``/``"2"`` et
        ``frame`` le tableau complet (métadonnées incluses), trié par date.

    Raises:
        ValueError: Si aucune ligne exploitable ne subsiste après filtrage.
    """
    validated = validate_matches(matches)
    frame = build_match_frame(validated, window=window)

    usable = (
        frame["result"].notna()
        & (frame["home_played_before"] >= min_history)
        & (frame["away_played_before"] >= min_history)
    )
    frame = frame.loc[usable].reset_index(drop=True)

    if frame.empty:
        raise ValueError(
            "Aucun match exploitable : réduisez `min_history` ou fournissez "
            "un historique plus long."
        )

    features = frame[list(BASE_FEATURE_COLUMNS)].astype(float)
    target = frame["result"].astype(str)
    return features, target, frame


def build_fixture_frame(
    matches: pd.DataFrame,
    home_team: str,
    away_team: str,
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Calcule les variables d'une rencontre à venir.

    La rencontre est ajoutée à l'historique comme une ligne sans score, puis
    traitée par le pipeline d'entraînement : les variables sont donc calculées
    exactement de la même façon qu'à l'apprentissage.

    Args:
        matches: Historique des matchs terminés.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        window: Taille de la fenêtre glissante.

    Returns:
        Un ``DataFrame`` d'une seule ligne contenant les métadonnées et les
        colonnes de :data:`BASE_FEATURE_COLUMNS`.

    Raises:
        ValueError: Si les deux équipes sont identiques.
    """
    if str(home_team).strip() == str(away_team).strip():
        raise ValueError("Une équipe ne peut pas s'affronter elle-même.")

    validated = validate_matches(matches)
    kickoff = validated["date"].max() + pd.Timedelta(days=7)

    fixture = pd.DataFrame(
        [
            {
                "match_id": FIXTURE_MATCH_ID,
                "date": kickoff,
                "home_team": str(home_team).strip(),
                "away_team": str(away_team).strip(),
                "result": None,
            }
        ]
    )

    # On aligne colonnes et dtypes avant la concaténation : la ligne « à venir »
    # ne contient que des valeurs manquantes pour les statistiques du match.
    fixture = fixture.reindex(columns=validated.columns)
    for column in validated.columns:
        try:
            fixture[column] = fixture[column].astype(validated[column].dtype)
        except (TypeError, ValueError):
            continue

    extended = pd.concat([validated, fixture], ignore_index=True)
    frame = build_match_frame(extended, window=window)
    return frame.loc[frame["match_id"] == FIXTURE_MATCH_ID].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Restitution pour l'interface
# --------------------------------------------------------------------------- #

#: Correspondance (libellé affiché, suffixe de variable, format d'affichage).
_COMPARISON_ROWS: Final[Tuple[Tuple[str, str, str], ...]] = (
    ("Buts marqués / match", "avg_goals_for", "{:.2f}"),
    ("Buts encaissés / match", "avg_goals_against", "{:.2f}"),
    ("Tirs cadrés / match", "avg_sot_for", "{:.2f}"),
    ("Tirs cadrés concédés / match", "avg_sot_against", "{:.2f}"),
    ("Indice de domination (%)", "avg_dominance", "{:.1f}"),
    ("Forme récente (pts / match)", "form_points", "{:.2f}"),
    ("Rendement au lieu du match (buts)", "venue_goals", "{:.2f}"),
    ("Points pris au lieu du match", "venue_points", "{:.2f}"),
    ("Ratio buts domicile / extérieur", "venue_ratio", "{:.2f}"),
    ("Niveau général (pts / match, tout le passé)", "strength_points", "{:.2f}"),
    ("Force offensive (tout le passé)", "strength_goals_for", "{:.2f}"),
    ("Fragilité défensive (tout le passé)", "strength_goals_against", "{:.2f}"),
)


def recent_team_rates(
    matches: pd.DataFrame, team: str, limit: int = 5
) -> Dict[str, float]:
    """Calcule les fréquences de marché observées sur les derniers matchs.

    Args:
        matches: Historique complet des matchs.
        team: Équipe dont on mesure la forme.
        limit: Nombre de matchs récents retenus.

    Returns:
        Un dictionnaire de taux (``scored``, ``conceded``, ``btts``,
        ``over_1_5``, ``over_2_5``, ``over_3_5``, ``n_matches``).
    """
    played = matches[
        (matches["home_team"] == team) | (matches["away_team"] == team)
    ].sort_values("date", ascending=False)
    played = played.head(limit)
    empty = {
        "scored": np.nan,
        "conceded": np.nan,
        "btts": np.nan,
        "over_1_5": np.nan,
        "over_2_5": np.nan,
        "over_3_5": np.nan,
        "n_matches": 0.0,
    }
    if played.empty:
        return empty

    is_home = played["home_team"] == team
    goals_for = pd.to_numeric(
        played["home_goals"].where(is_home, played["away_goals"]), errors="coerce"
    )
    goals_against = pd.to_numeric(
        played["away_goals"].where(is_home, played["home_goals"]), errors="coerce"
    )
    total = goals_for + goals_against
    return {
        "scored": float((goals_for > 0).mean()),
        "conceded": float((goals_against > 0).mean()),
        "btts": float(((goals_for > 0) & (goals_against > 0)).mean()),
        "over_1_5": float((total > 1.5).mean()),
        "over_2_5": float((total > 2.5).mean()),
        "over_3_5": float((total > 3.5).mean()),
        "n_matches": float(len(played)),
    }


def fixture_form_signals(
    matches: pd.DataFrame,
    home_team: str,
    away_team: str,
    limit: int = 5,
) -> Dict[str, float]:
    """Combine les formes récentes des deux équipes en signaux de marché.

    Pour « les deux marquent » et les totaux de buts, on moyenne les taux
    observés chez chacune des deux équipes : c'est une lecture empirique de
    la forme, distincte de la prédiction du modèle.

    Args:
        matches: Historique complet des matchs.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        limit: Nombre de matchs récents retenus par équipe.

    Returns:
        Un dictionnaire aligné sur les identifiants de marchés.
    """
    home = recent_team_rates(matches, home_team, limit=limit)
    away = recent_team_rates(matches, away_team, limit=limit)
    return {
        "home_scores": home["scored"],
        "away_scores": away["scored"],
        "btts": _mean_or_nan(home["btts"], away["btts"]),
        "over_1_5": _mean_or_nan(home["over_1_5"], away["over_1_5"]),
        "over_2_5": _mean_or_nan(home["over_2_5"], away["over_2_5"]),
        "over_3_5": _mean_or_nan(home["over_3_5"], away["over_3_5"]),
        "n_home": home["n_matches"],
        "n_away": away["n_matches"],
    }


def _mean_or_nan(left: float, right: float) -> float:
    """Moyenne deux taux, en ignorant les valeurs manquantes.

    Args:
        left: Premier taux.
        right: Second taux.

    Returns:
        La moyenne, ou ``NaN`` si les deux valeurs manquent.
    """
    values = [value for value in (left, right) if pd.notna(value)]
    return float(np.mean(values)) if values else float("nan")


def head_to_head_market_rates(
    matches: pd.DataFrame, home_team: str, away_team: str
) -> Dict[str, float]:
    """Calcule les fréquences de marché observées en confrontations directes.

    L'équipe « domicile » est celle qui reçoit *cette* fois : un but marqué
    par elle lors d'un match précédent compte, qu'elle ait alors joué à
    domicile ou à l'extérieur.

    Args:
        matches: Historique complet des matchs.
        home_team: Équipe qui reçoit lors de la rencontre à venir.
        away_team: Équipe qui se déplace.

    Returns:
        Un dictionnaire de taux aligné sur les identifiants de marchés.
    """
    pair = (
        (matches["home_team"] == home_team) & (matches["away_team"] == away_team)
    ) | ((matches["home_team"] == away_team) & (matches["away_team"] == home_team))
    played = matches.loc[pair].dropna(subset=["home_goals", "away_goals"])
    empty = {
        "home_scores": np.nan,
        "away_scores": np.nan,
        "btts": np.nan,
        "over_1_5": np.nan,
        "over_2_5": np.nan,
        "over_3_5": np.nan,
        "n_matches": 0.0,
    }
    if played.empty:
        return empty

    reference_at_home = played["home_team"] == home_team
    goals_home = pd.to_numeric(
        played["home_goals"].where(reference_at_home, played["away_goals"]),
        errors="coerce",
    )
    goals_away = pd.to_numeric(
        played["away_goals"].where(reference_at_home, played["home_goals"]),
        errors="coerce",
    )
    total = goals_home + goals_away
    return {
        "home_scores": float((goals_home > 0).mean()),
        "away_scores": float((goals_away > 0).mean()),
        "btts": float(((goals_home > 0) & (goals_away > 0)).mean()),
        "over_1_5": float((total > 1.5).mean()),
        "over_2_5": float((total > 2.5).mean()),
        "over_3_5": float((total > 3.5).mean()),
        "n_matches": float(len(played)),
    }


def head_to_head_summary(fixture_row: pd.Series, home_team: str) -> pd.DataFrame:
    """Met en forme le bilan des confrontations directes.

    Args:
        fixture_row: Ligne de variables renvoyée par :func:`build_fixture_frame`.
        home_team: Équipe qui reçoit lors de la rencontre à venir.

    Returns:
        Un ``DataFrame`` à deux colonnes prêt pour l'affichage ; vide si
        aucune confrontation antérieure n'est connue.
    """
    played = fixture_row.get("h2h_matches", np.nan)
    if pd.isna(played) or played <= 0:
        return pd.DataFrame(columns=["Indicateur", "Valeur"])

    home_rate = fixture_row.get("h2h_home_win_rate", np.nan)
    draw_rate = fixture_row.get("h2h_draw_rate", np.nan)
    away_rate = (
        1.0 - home_rate - draw_rate
        if pd.notna(home_rate) and pd.notna(draw_rate)
        else np.nan
    )

    rows = [
        ("Confrontations connues", f"{int(played)}"),
        (f"Victoires {home_team}", _percent(home_rate)),
        ("Matchs nuls", _percent(draw_rate)),
        ("Victoires adverses", _percent(away_rate)),
        ("Buts par match", _decimal(fixture_row.get("h2h_avg_goals", np.nan))),
        (
            "Les deux équipes marquent",
            _percent(fixture_row.get("h2h_btts_rate", np.nan)),
        ),
    ]
    return pd.DataFrame(rows, columns=["Indicateur", "Valeur"])


def _percent(value: float) -> str:
    """Met en forme une proportion en pourcentage.

    Args:
        value: Proportion comprise entre 0 et 1.

    Returns:
        Le pourcentage formaté, ou ``"—"`` si la valeur est manquante.
    """
    return "—" if pd.isna(value) else f"{100.0 * float(value):.0f} %"


def _decimal(value: float) -> str:
    """Met en forme une valeur numérique à deux décimales.

    Args:
        value: Valeur à formater.

    Returns:
        La valeur formatée, ou ``"—"`` si elle est manquante.
    """
    return "—" if pd.isna(value) else f"{float(value):.2f}"


def comparison_table(
    fixture_row: pd.Series, home_team: str, away_team: str
) -> pd.DataFrame:
    """Construit le tableau croisé comparant les deux équipes.

    Args:
        fixture_row: Ligne de variables renvoyée par :func:`build_fixture_frame`.
        home_team: Nom de l'équipe recevante.
        away_team: Nom de l'équipe visiteuse.

    Returns:
        Un ``DataFrame`` à quatre colonnes : statistique, valeur domicile,
        valeur extérieur et écart (domicile − extérieur).
    """
    records: List[Dict[str, str]] = []
    for label, suffix, fmt in _COMPARISON_ROWS:
        home_value = fixture_row.get(f"home_{suffix}", np.nan)
        away_value = fixture_row.get(f"away_{suffix}", np.nan)
        delta = (
            home_value - away_value
            if pd.notna(home_value) and pd.notna(away_value)
            else np.nan
        )
        records.append(
            {
                "Statistique": label,
                home_team: "—" if pd.isna(home_value) else fmt.format(home_value),
                away_team: "—" if pd.isna(away_value) else fmt.format(away_value),
                "Écart": "—" if pd.isna(delta) else f"{delta:+.2f}",
            }
        )
    return pd.DataFrame.from_records(records)


def humanize(feature_name: str) -> str:
    """Traduit un nom technique de variable en libellé lisible.

    Args:
        feature_name: Nom de colonne du modèle.

    Returns:
        Le libellé français correspondant, ou le nom brut s'il est inconnu.
    """
    return FEATURE_LABELS.get(feature_name, feature_name)


def class_distribution(target: pd.Series) -> Dict[str, float]:
    """Calcule la répartition des issues observées dans l'historique.

    Args:
        target: Série d'issues ``"1"`` / ``"N"`` / ``"2"``.

    Returns:
        Un dictionnaire ``{issue: fréquence}`` couvrant les trois classes.
    """
    counts = target.value_counts(normalize=True)
    return {
        label: float(counts.get(label, 0.0))
        for label in (RESULT_HOME_WIN, RESULT_DRAW, RESULT_AWAY_WIN)
    }

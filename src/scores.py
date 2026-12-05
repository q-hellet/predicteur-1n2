"""Prévision de score à partir des statistiques de saison.

Le modèle 1N2 donne une issue, pas un score. Ici on estime les buts attendus
de chaque équipe avec un Poisson indépendant, calé sur le rythme offensif
et défensif **de la saison en cours**, au lieu concerné (domicile pour
l'équipe qui reçoit, extérieur pour l'équipe qui se déplace).

Ce n'est pas un second classifieur : c'est une lecture des moyennes
observées, lissée par la moyenne de ligue quand l'échantillon est court.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data_loader import current_season_matches

#: Nombre maximal de buts considérés pour une équipe.
_MAX_GOALS: int = 6

#: Nombre de matchs en deçà duquel on lisse fortement vers la ligue.
_MIN_SAMPLE: int = 4


def _poisson_pmf(count: int, rate: float) -> float:
    """Densité de Poisson en un point entier.

    Args:
        count: Nombre de buts.
        rate: Espérance ``λ``.

    Returns:
        ``P(X = count)``.
    """
    if rate <= 0:
        return 1.0 if count == 0 else 0.0
    return math.exp(-rate + count * math.log(rate) - math.lgamma(count + 1))


def _mean_or_nan(series: pd.Series) -> float:
    """Moyenne d'une série, ``NaN`` si elle est vide.

    Args:
        series: Série numérique.

    Returns:
        La moyenne, ou ``NaN``.
    """
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else float("nan")


def _venue_rates(
    matches: pd.DataFrame, team: str, at_home: bool
) -> Tuple[float, float, int]:
    """Buts marqués et encaissés par match, dans un lieu donné.

    Args:
        matches: Matchs de la saison (déjà filtrés).
        team: Équipe concernée.
        at_home: ``True`` pour les matchs à domicile.

    Returns:
        Le triplet ``(buts pour, buts contre, nombre de matchs)``.
    """
    if at_home:
        played = matches[matches["home_team"] == team]
        goals_for = played["home_goals"]
        goals_against = played["away_goals"]
    else:
        played = matches[matches["away_team"] == team]
        goals_for = played["away_goals"]
        goals_against = played["home_goals"]
    return _mean_or_nan(goals_for), _mean_or_nan(goals_against), int(len(played))


def _shrink(value: float, prior: float, sample: int) -> float:
    """Lisse une moyenne vers un prior de ligue.

    Args:
        value: Moyenne observée.
        prior: Moyenne de ligue.
        sample: Nombre de matchs derrière ``value``.

    Returns:
        La moyenne lissée.
    """
    if pd.isna(value) and pd.isna(prior):
        return 1.2
    if pd.isna(value):
        return float(prior)
    if pd.isna(prior):
        return float(value)
    weight = min(1.0, sample / float(_MIN_SAMPLE))
    return float(weight * value + (1.0 - weight) * prior)


def expected_goals(
    matches: pd.DataFrame,
    home_team: str,
    away_team: str,
    league: Optional[str] = None,
) -> Tuple[float, float]:
    """Estime les buts attendus de chaque équipe.

    ``λ`` domicile = moyenne entre l'attaque à domicile de l'équipe qui
    reçoit et la défense à l'extérieur de l'équipe qui se déplace.
    Symétriquement pour ``λ`` extérieur.

    Args:
        matches: Historique complet.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        league: Championnat, pour restreindre la saison.

    Returns:
        Le couple ``(λ domicile, λ extérieur)``.
    """
    season = current_season_matches(matches, league=league)
    if season.empty:
        season = matches

    home_for, _, home_n = _venue_rates(season, home_team, at_home=True)
    _, away_against, away_n = _venue_rates(season, away_team, at_home=False)
    _, home_against, _ = _venue_rates(season, home_team, at_home=True)
    away_for, _, _ = _venue_rates(season, away_team, at_home=False)

    league_home = _mean_or_nan(season["home_goals"])
    league_away = _mean_or_nan(season["away_goals"])

    attack_home = _shrink(home_for, league_home, home_n)
    defense_away = _shrink(away_against, league_home, away_n)
    attack_away = _shrink(away_for, league_away, away_n)
    defense_home = _shrink(home_against, league_away, home_n)

    lambda_home = max(0.15, 0.5 * attack_home + 0.5 * defense_away)
    lambda_away = max(0.15, 0.5 * attack_away + 0.5 * defense_home)
    return lambda_home, lambda_away


def predict_scoreline(
    matches: pd.DataFrame,
    home_team: str,
    away_team: str,
    league: Optional[str] = None,
    top_n: int = 5,
) -> Dict[str, object]:
    """Prévoit le score le plus probable et ses alternatives.

    Args:
        matches: Historique complet.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        league: Championnat de l'affiche.
        top_n: Nombre de scores alternatifs à renvoyer.

    Returns:
        Un dictionnaire contenant les buts attendus, le score favori, sa
        probabilité, et le tableau des ``top_n`` scores.
    """
    lambda_home, lambda_away = expected_goals(
        matches, home_team, away_team, league=league
    )
    home_pmf = np.array(
        [_poisson_pmf(count, lambda_home) for count in range(_MAX_GOALS + 1)]
    )
    away_pmf = np.array(
        [_poisson_pmf(count, lambda_away) for count in range(_MAX_GOALS + 1)]
    )
    grid = np.outer(home_pmf, away_pmf)
    # Le reste (7+ buts d'un côté) est ignoré : on renormalise.
    total = float(grid.sum()) or 1.0
    grid = grid / total

    flat = [
        (int(i), int(j), float(grid[i, j]))
        for i in range(_MAX_GOALS + 1)
        for j in range(_MAX_GOALS + 1)
    ]
    flat.sort(key=lambda item: item[2], reverse=True)
    best_home, best_away, best_prob = flat[0]
    ranking = pd.DataFrame(
        [
            {
                "Score": f"{home} - {away}",
                "Probabilité": probability,
            }
            for home, away, probability in flat[:top_n]
        ]
    )
    return {
        "lambda_home": float(lambda_home),
        "lambda_away": float(lambda_away),
        "home_goals": best_home,
        "away_goals": best_away,
        "score": f"{best_home} - {best_away}",
        "probability": best_prob,
        "ranking": ranking,
    }


def format_score_ranking(ranking: pd.DataFrame) -> pd.DataFrame:
    """Met en forme le classement des scores pour l'affichage.

    Args:
        ranking: Tableau renvoyé par :func:`predict_scoreline`.

    Returns:
        Un ``DataFrame`` avec des pourcentages lisibles.
    """
    formatted = ranking.copy()
    formatted["Probabilité"] = (100.0 * formatted["Probabilité"]).map(
        "{:.0f} %".format
    )
    return formatted


def score_market_hints(prediction: Dict[str, object]) -> List[str]:
    """Déduit quelques lectures simples du score prévu.

    Args:
        prediction: Sortie de :func:`predict_scoreline`.

    Returns:
        Une liste de phrases courtes (BTTS, total de buts, vainqueur).
    """
    home = int(prediction["home_goals"])
    away = int(prediction["away_goals"])
    hints: List[str] = []
    if home > away:
        hints.append("Victoire domicile")
    elif away > home:
        hints.append("Victoire extérieur")
    else:
        hints.append("Match nul")
    hints.append(
        "Les deux marquent" if home > 0 and away > 0 else "Un camp reste muet"
    )
    total = home + away
    if total >= 3:
        hints.append("Plus de 2,5 buts")
    else:
        hints.append("Moins de 2,5 buts")
    return hints

"""Fiabilité mesurée et correction prudente due à l'aléa du football.

Le modèle fournit une probabilité brute. Ce module la *revoit toujours à
la baisse* : même un classifieur bien calibré ne peut pas absorber un
rebond, une décision d'arbitre ou une fin de match chaotique. La correction
combine trois termes :

1. un plancher d'aléa, appliqué à toutes les prédictions ;
2. un malus proportionnel au manque de fiabilité du marché (score de
   Brier en validation temporelle) ;
3. un malus supplémentaire lorsque la prédiction est extrême *et* que le
   marché est peu fiable (sur-confiance).

La cote minimale et la recommandation s'appuient sur la probabilité
prudente, jamais sur la valeur brute du modèle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

#: Plancher d'aléa, en points de probabilité, toujours soustrait.
ALEATORY_FLOOR: Final[float] = 0.045

#: Malus maximal lié à une fiabilité nulle.
RELIABILITY_HAIRCUT: Final[float] = 0.10

#: Malus maximal lié à une prédiction extrême peu fiable.
EXTREMITY_HAIRCUT: Final[float] = 0.035

#: Seuil au-dessus duquel la fiabilité est jugée correcte.
RELIABILITY_OK: Final[float] = 0.70

#: Seuil en deçà duquel la fiabilité est jugée faible.
RELIABILITY_LOW: Final[float] = 0.45


@dataclass(frozen=True)
class AdjustedForecast:
    """Probabilité brute, fiabilité et version prudente d'un marché.

    Attributes:
        raw: Probabilité renvoyée par le modèle, entre 0 et 1.
        reliability: Score de fiabilité, entre 0 et 1.
        reliability_label: Verdict lisible (``Correcte``, ``À revoir``,
            ``Faible``).
        conservative: Probabilité après correction d'aléa, strictement
            inférieure à ``raw``.
        haircut: Ampleur de la correction, en points de probabilité.
    """

    raw: float
    reliability: float
    reliability_label: str
    conservative: float
    haircut: float


def reliability_label(score: float) -> str:
    """Traduit un score de fiabilité en verdict.

    Args:
        score: Fiabilité comprise entre 0 et 1.

    Returns:
        ``Correcte``, ``À revoir`` ou ``Faible``.
    """
    if score >= RELIABILITY_OK:
        return "Correcte"
    if score >= RELIABILITY_LOW:
        return "À revoir"
    return "Faible"


def reliability_from_skill(skill: float) -> float:
    """Convertit un *Brier skill score* en fiabilité affichable.

    Args:
        skill: Gain de calibration relatif à la fréquence de base. Une
            valeur nulle signifie que le modèle n'apporte rien.

    Returns:
        Une fiabilité bornée entre 18 % et 88 %.
    """
    if not np.isfinite(skill):
        return 0.35
    return float(np.clip(0.42 + 4.6 * skill, 0.18, 0.88))


def reliability_from_accuracy(
    accuracy: float,
    baseline: float,
    bookmaker: float = float("nan"),
) -> float:
    """Estime la fiabilité d'un modèle 1N2 à partir de sa précision.

    Args:
        accuracy: Précision moyenne en validation temporelle.
        baseline: Précision d'une prédiction naïve.
        bookmaker: Précision des cotes, si disponible.

    Returns:
        Une fiabilité bornée entre 20 % et 82 %.
    """
    lift = float(accuracy - baseline) if np.isfinite(accuracy) else 0.0
    vs_bookie = 0.55
    if np.isfinite(bookmaker):
        gap = float(bookmaker - baseline)
        if gap > 0:
            vs_bookie = float(np.clip(lift / gap, 0.0, 1.0))
    return float(np.clip(0.32 + 0.38 * vs_bookie + 2.4 * max(lift, 0.0), 0.20, 0.82))


def adjust_probability(raw: float, reliability: float) -> AdjustedForecast:
    """Revient toujours à la baisse une probabilité, selon sa fiabilité.

    Args:
        raw: Probabilité brute du modèle.
        reliability: Score de fiabilité entre 0 et 1.

    Returns:
        Un :class:`AdjustedForecast` dont ``conservative`` est strictement
        inférieur à ``raw``.
    """
    probability = float(np.clip(raw, 0.001, 0.999))
    score = float(np.clip(reliability, 0.0, 1.0))
    skill_gap = 1.0 - score
    extremity = abs(probability - 0.5) * 2.0
    haircut = (
        ALEATORY_FLOOR
        + RELIABILITY_HAIRCUT * skill_gap
        + EXTREMITY_HAIRCUT * extremity * skill_gap
    )
    conservative = max(0.01, probability - haircut)
    if conservative >= probability:
        conservative = max(0.01, probability - ALEATORY_FLOOR)
        haircut = probability - conservative

    return AdjustedForecast(
        raw=probability,
        reliability=score,
        reliability_label=reliability_label(score),
        conservative=float(conservative),
        haircut=float(haircut),
    )

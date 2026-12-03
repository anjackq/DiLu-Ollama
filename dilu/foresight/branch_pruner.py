from __future__ import annotations

from dataclasses import replace
from typing import Iterable, List

from .schemas import BranchCard


def _analysis_score(card: BranchCard) -> float:
    return (
        (0.75 * card.progress_score)
        + (0.15 * card.comfort_score)
        + (0.25 * card.recoverability_score)
        - (0.9 * card.risk_score)
    )


def assign_branch_roles(branch_cards: Iterable[BranchCard]) -> List[BranchCard]:
    cards = [replace(card, branch_role="") for card in branch_cards]
    if not cards:
        return []
    by_action = {card.semantic_action: card for card in cards}
    if "KEEP" in by_action:
        index = cards.index(by_action["KEEP"])
        cards[index] = replace(cards[index], branch_role="alpha")
    proactive = [card for card in cards if card.semantic_action != "KEEP" and card.feasible and card.risk_score <= 0.35]
    if proactive:
        beta = max(proactive, key=_analysis_score)
        cards[cards.index(beta)] = replace(beta, branch_role="beta")
    gamma = max(cards, key=lambda card: (card.risk_score, -card.progress_score))
    cards[cards.index(gamma)] = replace(cards[cards.index(gamma)], branch_role="gamma")
    return cards


def prune_branch_cards(branch_cards: Iterable[BranchCard], shortlist_size: int = 3) -> List[BranchCard]:
    feasible_cards = [card for card in branch_cards if card.feasible]
    ranked = sorted(
        feasible_cards,
        key=lambda card: (_analysis_score(card), -card.risk_score, card.progress_score),
        reverse=True,
    )
    return ranked[: max(1, int(shortlist_size))]


def select_analytical_survivor(branch_cards: Iterable[BranchCard]) -> BranchCard:
    feasible_cards = [card for card in branch_cards if card.feasible]
    if not feasible_cards:
        raise ValueError("No feasible branch cards available for analytical selection.")
    return max(feasible_cards, key=_analysis_score)

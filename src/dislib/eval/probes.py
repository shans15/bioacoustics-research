"""Linear probes: species F1, provider-ID leakage, species-from-site.

Lower provider_leakage is better for h_bio (we want the embedding NOT to predict
provider); lower species_from_site is better for h_site (we want the site embedding
NOT to encode species identity).

All three functions accept a ``cfg`` dict with an optional ``probe`` sub-dict:

    cfg = {
        "probe": {
            "max_iter": 1000,   # LogisticRegression max_iter (default 1000)
            "C": 1.0,           # LogisticRegression regularisation strength (default 1.0)
        }
    }

Missing keys fall back to the defaults above.

**Collapse ambiguity (important).**  A fully collapsed encoder (all embeddings equal)
causes ``provider_leakage`` and ``species_from_site`` to predict the majority class in
every fold — yielding an accuracy equal to the majority-class proportion, which for
balanced classes looks like a "near-chance" good result.  Callers (run_eval.py) MUST
gate these metrics on a collapse check, e.g.::

    assert emb.std(axis=0).mean() > 1e-4, "embedding collapsed — leakage metrics invalid"

The same caveat applies to ``species_probe_f1``: a constant embedding predicts the
majority train class everywhere and returns F1 ≈ inverse class-frequency, which may
look plausible without detecting collapse.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


def _probe_cfg(cfg: dict[str, Any]) -> tuple[int, float]:
    """Extract (max_iter, C) from cfg, applying defaults."""
    probe = cfg.get("probe", {})
    max_iter = probe.get("max_iter", 1000)
    C = probe.get("C", 1.0)
    return int(max_iter), float(C)


def _make_probe(max_iter: int, C: float) -> LogisticRegression:
    """Create a reproducible LogisticRegression probe."""
    return LogisticRegression(
        max_iter=max_iter,
        C=C,
        solver="lbfgs",
        random_state=0,
    )


def species_probe_f1(
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    seen_test_emb: np.ndarray,
    seen_test_labels: np.ndarray,
    heldout_test_emb: np.ndarray,
    heldout_test_labels: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Train a species probe on train rows; macro-F1 on seen vs held-out provider.

    Fits a LogisticRegression on ``(train_emb, train_labels)`` then scores it on
    two separate test sets: the seen provider and the held-out provider.  The
    gap between ``seen_f1`` and ``heldout_f1`` measures generalisation loss to
    unseen recording conditions.

    Args:
        train_emb: Float array [N_train, D] — training embeddings.
        train_labels: Integer or string label array [N_train].
        seen_test_emb: Float array [N_seen, D] — seen-provider test embeddings.
        seen_test_labels: Label array [N_seen].
        heldout_test_emb: Float array [N_heldout, D] — held-out-provider test
            embeddings.
        heldout_test_labels: Label array [N_heldout].  Must contain only labels
            that appear in ``train_labels``; if the held-out set carries a novel
            species the metric measures an impossible task and the result is
            misleading.
        cfg: Config dict; ``cfg["probe"]["max_iter"]`` and ``cfg["probe"]["C"]``
            are forwarded to LogisticRegression (defaults 1000 and 1.0).

    Returns:
        Dict with keys ``"seen_f1"`` and ``"heldout_f1"``, both floats in [0, 1].

    Raises:
        ValueError: If ``heldout_test_labels`` contains labels not seen in
            ``train_labels``.
    """
    max_iter, C = _probe_cfg(cfg)

    train_label_set = set(np.unique(train_labels))
    heldout_label_set = set(np.unique(heldout_test_labels))
    unseen = heldout_label_set - train_label_set
    if unseen:
        raise ValueError(
            f"heldout_test_labels contains labels not seen during training: {unseen}. "
            "The probe cannot predict unseen classes; this would measure an impossible "
            "task. Filter to seen-class labels before calling species_probe_f1."
        )

    probe = _make_probe(max_iter, C)
    probe.fit(train_emb, train_labels)

    seen_preds = probe.predict(seen_test_emb)
    heldout_preds = probe.predict(heldout_test_emb)

    seen_f1 = float(
        f1_score(seen_test_labels, seen_preds, average="macro", zero_division=0.0)
    )
    heldout_f1 = float(
        f1_score(heldout_test_labels, heldout_preds, average="macro", zero_division=0.0)
    )

    return {"seen_f1": seen_f1, "heldout_f1": heldout_f1}


def provider_leakage(
    emb: np.ndarray,
    provider_labels: np.ndarray,
    cfg: dict[str, Any],
) -> float:
    """Probe accuracy predicting provider from the embedding (lower better for h_bio).

    Uses 3-fold stratified cross-validation so the result is robust even on small
    arrays.  For balanced providers a majority-class baseline would score
    ``1 / n_providers``; for imbalanced providers (as in the DCLDE 2027 dataset,
    where DFO_CRP contributes ~76% of annotations) it can be much higher — always
    compare to the actual per-dataset majority-class rate, not 1/N.

    A perfect h_bio embedding should sit near this majority-class chance level.

    Args:
        emb: Float array [N, D] — embeddings to probe.
        provider_labels: Integer or string label array [N] — provider IDs.  Must
            have at least 3 samples per unique label for 3-fold CV.  Raise
            ``ValueError`` if any class has fewer than 3 members.
        cfg: Config dict; ``cfg["probe"]["max_iter"]`` and ``cfg["probe"]["C"]``
            forwarded to LogisticRegression (defaults 1000 and 1.0).

    Returns:
        Mean CV accuracy across 3 stratified folds, a float in [0, 1].

    Raises:
        ValueError: If any provider class has fewer than 3 samples (required for
            3-fold stratified CV).
    """
    max_iter, C = _probe_cfg(cfg)

    unique, counts = np.unique(provider_labels, return_counts=True)
    min_count = int(counts.min())
    if min_count < 3:
        raise ValueError(
            f"provider_leakage requires at least 3 samples per class for 3-fold "
            f"stratified CV, but class '{unique[counts.argmin()]}' has only "
            f"{min_count} sample(s). Provide more data or reduce n_splits."
        )

    probe = _make_probe(max_iter, C)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    scores = cross_val_score(probe, emb, provider_labels, cv=cv, scoring="accuracy")
    return float(scores.mean())


def species_from_site(
    site_emb: np.ndarray,
    species_labels: np.ndarray,
    cfg: dict[str, Any],
) -> float:
    """Probe accuracy predicting species from h_site (lower better).

    Identical protocol to :func:`provider_leakage` but applied to the site
    embedding predicting species identity.  A well-trained h_site should NOT
    encode species, so accuracy near the majority-class rate is desired.

    Args:
        site_emb: Float array [N, D] — site head embeddings.
        species_labels: Integer or string label array [N] — species/class IDs.
            Must have at least 3 samples per unique label for 3-fold CV.
        cfg: Config dict; ``cfg["probe"]["max_iter"]`` and ``cfg["probe"]["C"]``
            forwarded to LogisticRegression (defaults 1000 and 1.0).

    Returns:
        Mean CV accuracy across 3 stratified folds, a float in [0, 1].

    Raises:
        ValueError: If any species class has fewer than 3 samples.
    """
    max_iter, C = _probe_cfg(cfg)

    unique, counts = np.unique(species_labels, return_counts=True)
    min_count = int(counts.min())
    if min_count < 3:
        raise ValueError(
            f"species_from_site requires at least 3 samples per class for 3-fold "
            f"stratified CV, but class '{unique[counts.argmin()]}' has only "
            f"{min_count} sample(s). Provide more data or reduce n_splits."
        )

    probe = _make_probe(max_iter, C)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    scores = cross_val_score(probe, site_emb, species_labels, cv=cv, scoring="accuracy")
    return float(scores.mean())

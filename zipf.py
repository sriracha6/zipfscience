#!/usr/bin/env python3
"""
Zipf's law analysis on CORE articles.

For each field:
  1. Fit Zipf's law on ALL words across all articles
  2. Fit Zipf's law on ONLY field-specific words (exact matches, case-insensitive)

Fitting methods:
  - OLS on log(rank) vs log(frequency)
  - Maximum Likelihood Estimation (clauset et al. power law)

Output:
  - zipf_plots/<field>_all_words.png
  - zipf_plots/<field>_field_words.png

Usage:
    pip install numpy scipy matplotlib tqdm
    python zipf_analysis.py --data-dir core_articles --output-dir zipf_plots
"""

import re
import json
import argparse
import logging
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats
from tqdm import tqdm

# ---------------------------------------------------------------------------
# FIELD-SPECIFIC WORD LISTS — replace with your actual words
# Keys must match the subfolder names inside your data directory
# ---------------------------------------------------------------------------

_FIELD_WORDS_DEFAULTS = {
    "neuroscience": [
        # PLACEHOLDER — run fetch_term_lists.py to get the full MeSH list
        "neuron", "synapse", "cortex", "axon", "dendrite",
        "hippocampus", "amygdala", "neurotransmitter", "dopamine",
        "serotonin", "myelination", "neuroplasticity", "cerebellum",
        "thalamus", "prefrontal",
    ],
    "group_theory": [
        # PLACEHOLDER — run fetch_term_lists.py to get the full MSC2020 list
        "group", "subgroup", "homomorphism", "isomorphism", "automorphism",
        "abelian", "cyclic", "permutation", "normal subgroup", "quotient group",
        "ring", "field", "algebra", "representation", "character",
    ],
}


def _load_field_words() -> dict:
    """
    Load term lists from <field>_terms.json if they exist (produced by
    fetch_term_lists.py), otherwise fall back to the hardcoded placeholders.
    Called once at module load; logging not yet configured so uses print.
    """
    result = {}
    for field, fallback in _FIELD_WORDS_DEFAULTS.items():
        json_path = Path(f"{field}_terms.json")
        if json_path.exists():
            terms = json.loads(json_path.read_text(encoding="utf-8"))
            print(f"[term loader] Loaded {len(terms)} terms for '{field}' from {json_path}")
            result[field] = terms
        else:
            print(f"[term loader] {json_path} not found for '{field}' — using placeholder. "
                  f"Run fetch_term_lists.py to get the full list.")
            result[field] = fallback
    return result


FIELD_WORDS = _load_field_words()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphabetic tokens."""
    return WORD_RE.findall(text.lower())


def load_field_texts(field_dir: Path) -> list[str]:
    """Load fullText from every JSON file in a field directory."""
    texts = []
    files = list(field_dir.glob("*.json"))
    for fpath in tqdm(files, desc=f"Loading {field_dir.name}", unit="article"):
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            ft = data.get("fullText", "")
            if ft:
                texts.append(ft)
        except Exception as exc:
            log.warning("Skipping %s: %s", fpath.name, exc)
    return texts


def prepare_filter_terms(term_list: list[str]) -> tuple[set[str], dict[int, set[tuple]]]:
    """
    Split filter terms into single-word and multi-word groups.

    Returns:
        single_terms: set of lowercase single words
        multi_terms:  dict mapping n (phrase length) -> set of tuples of tokens
                      e.g. {2: {("machine", "learning"), ("deep", "learning")}}
    """
    single_terms: set[str] = set()
    multi_terms: dict[int, set[tuple]] = {}

    for term in term_list:
        tokens = tuple(WORD_RE.findall(term.lower()))
        if len(tokens) == 1:
            single_terms.add(tokens[0])
        elif len(tokens) > 1:
            n = len(tokens)
            multi_terms.setdefault(n, set()).add(tokens)

    return single_terms, multi_terms


def word_counts(
    texts: list[str],
    single_terms: set[str] | None = None,
    multi_terms: dict[int, set[tuple]] | None = None,
) -> Counter:
    """
    Count terms across all texts.

    - If single_terms and multi_terms are both None: count every token (all-words mode).
    - Otherwise: count only matching single words and multi-word phrases (field-words mode).
      Multi-word phrases are matched via a sliding window over the token list and counted
      as a single unit (e.g. "machine learning" is one entry, not two).
    """
    counter = Counter()
    filter_mode = single_terms is not None or multi_terms is not None
    single_terms = single_terms or set()
    multi_terms = multi_terms or {}

    # Longest phrase length determines how far the window needs to look
    max_n = max(multi_terms.keys(), default=1)

    for text in texts:
        tokens = tokenize(text)

        if not filter_mode:
            counter.update(tokens)
            continue

        # Sliding window — greedily match longest phrase first
        i = 0
        while i < len(tokens):
            matched = False
            # Try longest phrases down to 2
            for n in range(max_n, 1, -1):
                if n not in multi_terms:
                    continue
                window = tuple(tokens[i:i + n])
                if len(window) == n and window in multi_terms[n]:
                    phrase = " ".join(window)
                    counter[phrase] += 1
                    i += n
                    matched = True
                    break
            if not matched:
                # Check single-word terms
                if tokens[i] in single_terms:
                    counter[tokens[i]] += 1
                i += 1

    return counter


# ---------------------------------------------------------------------------
# Zipf fitting
# ---------------------------------------------------------------------------

def ols_fit(ranks: np.ndarray, freqs: np.ndarray) -> tuple[float, float, float]:
    """
    OLS regression on log(rank) vs log(freq).
    Zipf's law: freq ~ rank^(-alpha)  =>  log(freq) = -alpha * log(rank) + C

    Returns (alpha, intercept, r_squared).
    """
    log_r = np.log(ranks)
    log_f = np.log(freqs)
    slope, intercept, r, _, _ = stats.linregress(log_r, log_f)
    return -slope, intercept, r**2


def mle_fit(freqs: np.ndarray, x_min: int = 1) -> float:
    """
    Maximum likelihood estimator for the power-law exponent (Clauset et al. 2009).
    Only words with frequency >= x_min are used.

    Returns alpha.
    """
    x = freqs[freqs >= x_min].astype(float)
    n = len(x)
    if n == 0:
        return float("nan")
    alpha = 1.0 + n / np.sum(np.log(x / (x_min - 0.5)))
    return alpha


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

COLORS = {
    "data": "#2563eb",
    "ols":  "#dc2626",
    "mle":  "#16a34a",
}


def plot_zipf(
    counter: Counter,
    title: str,
    out_path: Path,
    field_label: str,
    subset_label: str,
):
    if not counter:
        log.warning("No words to plot for: %s", title)
        return

    # Sort by frequency descending
    freqs = np.array(sorted(counter.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs) + 1, dtype=float)

    # Fit
    ols_alpha, ols_intercept, r2 = ols_fit(ranks, freqs)
    mle_alpha = mle_fit(freqs)

    # OLS predicted line
    ols_line = np.exp(ols_intercept) * ranks ** (-ols_alpha)

    # MLE predicted line — fit intercept via OLS on the MLE-fixed slope
    # so both lines use properly estimated constants and are directly comparable
    mle_intercept = np.mean(np.log(freqs) + mle_alpha * np.log(ranks))
    mle_line = np.exp(mle_intercept) * ranks ** (-mle_alpha)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(ranks, freqs, s=4, alpha=0.4, color=COLORS["data"],
               label=f"Observed ({len(counter):,} unique words)", zorder=2, rasterized=True)

    ax.plot(ranks, ols_line, color=COLORS["ols"], linewidth=1.8, zorder=3,
            label=f"OLS fit  α = {ols_alpha:.3f}  (R² = {r2:.4f})")

    ax.plot(ranks, mle_line, color=COLORS["mle"], linewidth=1.8,
            linestyle="--", zorder=3,
            label=f"MLE fit  α = {mle_alpha:.3f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rank", fontsize=13)
    ax.set_ylabel("Frequency", fontsize=13)
    ax.set_title(
        f"Zipf's Law — {field_label}\n{subset_label}  ({sum(counter.values()):,} total tokens)",
        fontsize=13,
        pad=12,
    )
    ax.legend(fontsize=11, framealpha=0.9)
    ax.xaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Saved plot: %s", out_path)

    # Print summary to console
    log.info(
        "[%s | %s]  unique=%d  total=%d  OLS α=%.3f R²=%.4f  MLE α=%.3f",
        field_label, subset_label,
        len(counter), sum(counter.values()),
        ols_alpha, r2, mle_alpha,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Zipf's law analysis on CORE articles")
    parser.add_argument("--data-dir", default="core_articles",
                        help="Root directory with per-field subfolders (default: core_articles)")
    parser.add_argument("--output-dir", default="zipf_plots",
                        help="Where to save plots (default: zipf_plots)")
    args = parser.parse_args()

    data_root = Path(args.data_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise SystemExit(f"Data directory not found: {data_root}")

    field_dirs = [d for d in sorted(data_root.iterdir()) if d.is_dir()]
    if not field_dirs:
        raise SystemExit(f"No subdirectories found in {data_root}")

    log.info("Fields found: %s", [d.name for d in field_dirs])

    for field_dir in field_dirs:
        name = field_dir.name
        log.info("=" * 60)
        log.info("Processing field: %s", name)

        texts = load_field_texts(field_dir)
        if not texts:
            log.warning("No texts loaded for %s, skipping.", name)
            continue

        log.info("Loaded %d articles for %s", len(texts), name)

        # --- All words ---
        log.info("Counting all words …")
        all_counter = word_counts(texts)

        plot_zipf(
            counter=all_counter,
            title=f"{name} — all words",
            out_path=out_root / f"{name}_all_words.png",
            field_label=name.replace("_", " ").title(),
            subset_label="All words",
        )

        # --- Field-specific words ---
        word_list = FIELD_WORDS.get(name)
        if not word_list:
            log.warning("No FIELD_WORDS entry for '%s'. Skipping field-word plot.", name)
            log.warning("Add an entry to FIELD_WORDS at the top of the script.")
        else:
            single_terms, multi_terms = prepare_filter_terms(word_list)
            n_terms = len(single_terms) + sum(len(v) for v in multi_terms.values())
            log.info(
                "Counting field-specific terms (%d single-word, %d multi-word) …",
                len(single_terms), sum(len(v) for v in multi_terms.values()),
            )
            field_counter = word_counts(texts, single_terms=single_terms, multi_terms=multi_terms)

            plot_zipf(
                counter=field_counter,
                title=f"{name} — field words",
                out_path=out_root / f"{name}_field_words.png",
                field_label=name.replace("_", " ").title(),
                subset_label=f"Field-specific terms ({n_terms} terms)",
            )

    log.info("=" * 60)
    log.info("Done. Plots saved to: %s", out_root.resolve())


if __name__ == "__main__":
    main()
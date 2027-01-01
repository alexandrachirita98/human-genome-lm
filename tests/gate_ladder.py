"""Gate: the ladder table is complete and each rung is read against its own
comparator. Step 0 of the stage-3 plan: until every rung has an AUPRC, the
ladder has no rungs.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, ".")
from dnalm.experiments import BY_NAME                  # noqa: E402
from scripts.ladder import RUNGS, build                # noqa: E402

SCORES = Path("results/experiments.json")
# Rungs 1-4 are trained. Rung 5 needs the alignment pipeline, so it is allowed
# to be missing until step 3 lands.
TRAINED = ["baseline", "conservation", "repeat-ablation", "conserved-windows"]


@pytest.fixture(scope="module")
def rows():
    if not SCORES.exists():
        pytest.skip(f"no {SCORES}: run scripts/score_runs.py first")
    return {r["experiment"]: r for r in json.loads(SCORES.read_text())}


def test_every_trained_rung_has_an_auprc(rows):
    missing = [n for n in TRAINED
               if n not in rows or rows[n].get("auprc") != rows[n].get("auprc")]
    assert not missing, f"no AUPRC for: {missing}"


def test_phylop_reference_is_present(rows):
    """Every rung is read against it, so a table without it is not a result."""
    assert "phyloP (baseline)" in rows


def test_pos_rate_is_identical_down_the_column(rows):
    """Different pos_rate means different variant sets, and AUPRC is not
    comparable across them. score_runs.py checks this too; so does the table."""
    rates = {round(float(r["pos_rate"]), 6) for r in rows.values()
             if r.get("pos_rate") == r.get("pos_rate")}
    assert len(rates) == 1, rates


def test_table_reports_a_verdict_wherever_a_margin_was_declared(rows):
    table = {rec["rung"]: rec for rec in build(rows, BY_NAME)}
    for name in TRAINED:
        spec = BY_NAME[name]
        if spec.equivalence_margin is None or spec.compare_to == name:
            continue
        assert "verdict" in table[name], f"{name} has a margin but no verdict"


def test_rungs_match_the_registered_experiments():
    assert [n for n in RUNGS if n not in BY_NAME] == []

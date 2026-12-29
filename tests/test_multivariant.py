"""Unequal-variance tests using independent numerical references."""

import numpy as np
import pytest
from scipy import stats

from src.analysis.multivariant import welch_anova

GROUPS = {"first": [2, 4, 6, 8], "second": [2, 3, 5], "third": [8, 11, 12, 14, 21]}


def test_unequal_sizes_and_variances() -> None:
    result = welch_anova(GROUPS)
    # SciPy 1.18 f_oneway and tukey_hsd, both with equal_var=False.
    # Record the values so the test also runs on SciPy 1.11.
    assert result.statistic == pytest.approx(7.9497478904)
    assert result.df_num == 2
    assert result.p_value == pytest.approx(0.02075834414)
    assert result.posthoc == "games-howell"
    assert [(p.first, p.second) for p in result.comparisons] == [
        ("first", "second"),
        ("first", "third"),
        ("second", "third"),
    ]
    assert [p.p_value for p in result.comparisons] == pytest.approx(
        [0.5734205145, 0.0383970520, 0.0182411093]
    )
    assert result.comparisons[0].difference == pytest.approx(5 - 10 / 3)


def test_two_groups_reduce_to_welch_t_test() -> None:
    a, b = GROUPS["first"], GROUPS["second"]
    result = welch_anova({"a": a, "b": b})
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert result.statistic == pytest.approx(ref.statistic**2)
    assert result.df_denom == pytest.approx(ref.df)
    assert result.p_value == pytest.approx(ref.pvalue)
    assert result.comparisons[0].p_value == pytest.approx(ref.pvalue)


def test_step_down_and_single_step_adjustments() -> None:
    a, b, c = GROUPS.values()
    ab, ac, bc = [
        stats.ttest_ind(x, y, equal_var=False).pvalue
        for x, y in [(a, b), (a, c), (b, c)]
    ]
    assert bc < ac < ab
    holm = welch_anova(GROUPS, posthoc="holm")
    bonferroni = welch_anova(GROUPS, posthoc="bonferroni")
    assert holm.p_value == bonferroni.p_value
    assert [p.p_value for p in holm.comparisons] == pytest.approx([ab, 2 * ac, 3 * bc])
    assert [p.p_value for p in bonferroni.comparisons] == pytest.approx(
        [1.0, 3 * ac, 3 * bc]
    )


def test_holm_keeps_equal_comparisons_equal() -> None:
    result = welch_anova({"a": [1, 2, 3], "b": [7, 8, 9], "c": [1, 2, 3]}, posthoc="holm")
    ab, ac, bc = result.comparisons
    assert ab.p_value == pytest.approx(bc.p_value)
    assert ac.p_value == 1


@pytest.mark.parametrize("bad", [[], [1], [1, 1], [1, np.inf], [np.nan, 2], [[1, 2]]])
def test_bad_input(bad: list) -> None:
    with pytest.raises(ValueError, match="bad"):
        welch_anova({"control": [1, 2], "bad": bad})


def test_invalid_options() -> None:
    with pytest.raises(ValueError, match="At least two"):
        welch_anova({"one": [1, 2]})
    with pytest.raises(ValueError, match="post-hoc"):
        welch_anova(GROUPS, posthoc="unknown")

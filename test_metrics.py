"""Tests for the attrition metrics in metrics.py.

Most tests use SAMPLE, a 10-employee dataset whose answers were worked out
by hand (see the comments), so every expected number can be checked on paper.
"""

from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from load_data import clean_employee_data, load_employee_data
from metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

# id  dept   sat  overtime  income  left?
#  1  Sales   1   Yes       3000    Yes
#  2  Sales   2   Yes       4000    Yes
#  3  Sales   3   No        5000    No
#  4  Sales   4   No        6000    No
#  5  HR      2   No        3500    Yes   <- leaver without overtime
#  6  HR      3   Yes       5500    No    <- overtime but stayed
#  7  HR      4   No        7000    No
#  8  IT      1   No        4500    No
#  9  IT      3   Yes       6500    No
# 10  IT      4   No        8000    No
SAMPLE = pd.DataFrame(
    {
        "employee_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "department": ["Sales"] * 4 + ["HR"] * 3 + ["IT"] * 3,
        "job_satisfaction": [1, 2, 3, 4, 2, 3, 4, 1, 3, 4],
        "overtime": ["Yes", "Yes", "No", "No", "No", "Yes", "No", "No", "Yes", "No"],
        "monthly_income": [3000, 4000, 5000, 6000, 3500, 5500, 7000, 4500, 6500, 8000],
        "attrition": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No", "No", "No"],
    }
)


@pytest.fixture
def sample():
    return SAMPLE.copy()


def expected(rows, columns):
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------- attrition_rate

def test_attrition_rate_hand_calculated(sample):
    assert attrition_rate(sample) == 30.0  # 3 leavers / 10 employees


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


@pytest.mark.parametrize("value, rate", [("No", 0.0), ("Yes", 100.0)])
def test_attrition_rate_extremes(value, rate):
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": [value, value]})
    assert attrition_rate(df) == rate


# ------------------------------------------------------- attrition_by_department

def test_attrition_by_department_hand_calculated(sample):
    result = attrition_by_department(sample)
    assert_frame_equal(
        result,
        expected(
            [["Sales", 4, 2, 50.0], ["HR", 3, 1, 33.33], ["IT", 3, 0, 0.0]],
            ["department", "employees", "leavers", "attrition_rate"],
        ),
        check_dtype=False,
    )


def test_attrition_by_department_sorted_highest_rate_first(sample):
    rates = attrition_by_department(sample)["attrition_rate"].tolist()
    assert rates == sorted(rates, reverse=True)


# --------------------------------------------------------- attrition_by_overtime

def test_attrition_by_overtime_hand_calculated(sample):
    # No: 6 employees, 1 leaver (16.67%). Yes: 4 employees, 2 leavers (50%).
    assert_frame_equal(
        attrition_by_overtime(sample),
        expected(
            [["No", 6, 1, 16.67], ["Yes", 4, 2, 50.0]],
            ["overtime", "employees", "leavers", "attrition_rate"],
        ),
        check_dtype=False,
    )


# --------------------------------------------------- average_income_by_attrition

def test_average_income_by_attrition_hand_calculated(sample):
    # Stayers: 42,500 / 7 = 6,071.43. Leavers: 10,500 / 3 = 3,500.
    assert_frame_equal(
        average_income_by_attrition(sample),
        expected([["No", 6071.43], ["Yes", 3500.0]], ["attrition", "avg_monthly_income"]),
        check_dtype=False,
    )


# ---------------------------------------------------------- satisfaction_summary

def test_satisfaction_summary_hand_calculated(sample):
    assert_frame_equal(
        satisfaction_summary(sample).reset_index(drop=True),
        expected(
            [[1, 2, 1, 50.0], [2, 2, 2, 100.0], [3, 3, 0, 0.0], [4, 3, 0, 0.0]],
            ["job_satisfaction", "employees", "leavers", "attrition_rate"],
        ),
        check_dtype=False,
    )


def test_satisfaction_rate_is_group_rate_not_share_of_leavers():
    # Regression test: the old code divided by ALL leavers (4), giving 25% / 75%.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 1, 2, 2, 2],
            "attrition": ["Yes", "No", "No", "Yes", "Yes", "Yes"],
        }
    )
    assert satisfaction_summary(df)["attrition_rate"].tolist() == [33.33, 100.0]


def test_satisfaction_summary_with_no_leavers_gives_zero_not_blank():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "job_satisfaction": [1, 2], "attrition": ["No", "No"]}
    )
    assert satisfaction_summary(df)["attrition_rate"].tolist() == [0.0, 0.0]


# ------------------------------------------------- checks across all group tables

GROUP_FUNCTIONS = [attrition_by_department, attrition_by_overtime, satisfaction_summary]


@pytest.mark.parametrize("func", GROUP_FUNCTIONS)
def test_groups_add_up_to_company_totals(sample, func):
    result = func(sample)
    assert result["employees"].sum() == len(sample)
    assert result["leavers"].sum() == (sample["attrition"] == "Yes").sum()


@pytest.mark.parametrize("func", GROUP_FUNCTIONS)
def test_group_rates_are_valid_percentages(sample, func):
    result = func(sample)
    assert result["attrition_rate"].between(0, 100).all()
    assert (result["leavers"] <= result["employees"]).all()


@pytest.mark.parametrize(
    "func", GROUP_FUNCTIONS + [attrition_rate, average_income_by_attrition]
)
def test_metrics_do_not_change_the_input(sample, func):
    func(sample)
    assert_frame_equal(sample, SAMPLE)


# ------------------------------------------------- real dataset (employees.csv)

def find_dataset():
    here = Path(__file__).resolve().parent
    for candidate in [here / "employees.csv", here / "data" / "employees.csv",
                      here.parent / "data" / "employees.csv"]:
        if candidate.exists():
            return candidate
    pytest.skip("employees.csv not found")


@pytest.fixture
def real_data():
    return clean_employee_data(load_employee_data(str(find_dataset())))


def test_real_data_headline_numbers(real_data):
    # Known results for the 30-employee BrightPath dataset.
    assert len(real_data) == 30
    assert attrition_rate(real_data) == 43.33  # 13 of 30
    overtime = attrition_by_overtime(real_data).set_index("overtime")["attrition_rate"]
    assert overtime.to_dict() == {"No": 0.0, "Yes": 100.0}
    sat = satisfaction_summary(real_data).set_index("job_satisfaction")["attrition_rate"]
    assert sat.to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}


# ---------------------------------------------------- known problems, not yet fixed
# Marked xfail(strict=True): they are expected to fail today. Once a problem is
# fixed the test passes, pytest reports it, and the marker should be removed.

@pytest.mark.xfail(strict=True, reason="Known issue: empty data crashes with ZeroDivisionError")
def test_attrition_rate_empty_data_gives_clear_error():
    empty = pd.DataFrame({"employee_id": [], "attrition": []})
    with pytest.raises(ValueError):
        attrition_rate(empty)


@pytest.mark.xfail(strict=True, reason="Known issue: rows without employee_id are counted inconsistently")
def test_overall_and_department_rates_agree_when_id_missing():
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3, 4],
            "department": ["Sales"] * 4,
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    dept_rate = attrition_by_department(df)["attrition_rate"].iloc[0]
    assert dept_rate == attrition_rate(df)


def raw_rows(attrition, overtime):
    n = len(attrition)
    return pd.DataFrame(
        {
            "employee_id": range(1, n + 1),
            "department": ["Sales"] * n,
            "age": [30] * n,
            "monthly_income": [5000] * n,
            "job_satisfaction": [3] * n,
            "overtime": overtime,
            "travel_frequency": ["Rarely"] * n,
            "years_at_company": [2] * n,
            "attrition": attrition,
        }
    )


@pytest.mark.xfail(strict=True, reason="Known issue: 'Y' is not recognised as a leaver")
def test_attrition_variants_counted_as_leavers():
    df = clean_employee_data(raw_rows(["Yes", "Y", "No", "No"], ["No"] * 4))
    assert attrition_rate(df) == 50.0


@pytest.mark.xfail(strict=True, reason="Known issue: overtime spellings are not standardised")
def test_overtime_variants_grouped_together():
    df = clean_employee_data(raw_rows(["No"] * 3, ["Yes", "yes", " YES"]))
    assert attrition_by_overtime(df)["overtime"].tolist() == ["Yes"]

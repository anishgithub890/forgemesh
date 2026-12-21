"""Source variants and independent checks approved for the statistics lab."""

SOURCE_PATH = "src/stats.py"
BASELINE_SOURCE = "def mean(values):\n    return sum(values) / len(values)\n"
REPAIRED_SOURCE = "def mean(values):\n    if not values:\n        return 0.0\n    return sum(values) / len(values)\n"

REGRESSION_ID = "test_mean_of_nonempty_input"
ACCEPTANCE_ID = "test_mean_of_empty_input"

GRADER_TESTS = '''\
from stats import mean


def test_mean_of_nonempty_input():
    assert mean([1, 3]) == 2
    assert mean([-2, 4]) == 1


def test_mean_of_empty_input():
    assert mean([]) == 0.0
'''

BASELINE_PROFILE = "pytest-mean-baseline"
CANDIDATE_PROFILE = "pytest-mean-candidate"
GRADER_SOURCES = {BASELINE_PROFILE: BASELINE_SOURCE, CANDIDATE_PROFILE: REPAIRED_SOURCE}

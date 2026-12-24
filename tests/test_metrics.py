import numpy as np

from gavel_rl import metrics as M


def test_routing_mi_extremes():
    assert M.routing_mutual_information(np.eye(4) * 10) == 1.0
    assert M.routing_mutual_information(np.ones((4, 4))) == 0.0
    assert M.routing_mutual_information(np.array([[5, 0], [5, 0]])) == 0.0


def test_effective_agents():
    assert np.isclose(M.effective_agents(np.eye(4)), 4.0)
    assert np.isclose(M.effective_agents(np.array([[3, 0], [7, 0]])), 1.0)


def test_policy_divergence():
    same = np.tile(np.array([0.5, 0.5]), (10, 3, 1))
    assert np.allclose(M.pairwise_policy_divergence(same), 0)
    disjoint = np.zeros((5, 2, 2))
    disjoint[:, 0, 0] = 1
    disjoint[:, 1, 1] = 1
    assert np.isclose(M.mean_offdiag(M.pairwise_policy_divergence(disjoint)), 1.0)


def test_complementarity_and_oracle():
    redundant = np.array([[1.0, 1.0], [0.5, 0.5]])
    assert M.complementarity(redundant) == 0.0
    complementary = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert M.oracle_score(complementary) == 1.0
    assert M.best_single_score(complementary) == 0.5
    assert M.complementarity(complementary) == 0.5


def test_specialization_index():
    assert np.isclose(M.specialization_index(np.eye(3)), 1.0)
    assert np.isclose(M.specialization_index(np.ones((3, 3))), 0.0)
    generalist = np.array([[1.0, 0.0], [1.0, 0.0]])  # agent 0 best everywhere, agent 1 useless
    assert M.specialization_index(generalist) < 0.5


def test_routing_efficiency_and_accuracy():
    assert M.routing_efficiency(0.5, 0.0, 1.0) == 0.5
    perf = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert M.routing_accuracy(np.eye(2), perf) == 1.0
    assert M.routing_accuracy(np.array([[1, 1], [1, 1]]), perf) == 0.5


def test_report_and_stats():
    rep = M.specialization_report(np.eye(2), np.eye(2), np.random.dirichlet([1, 1], size=(4, 2)), 1.0, 0.5)
    assert {"routing_mi", "complementarity", "routing_efficiency", "policy_divergence"} <= set(rep)
    assert M.iqm(np.arange(8)) == 3.5
    m, lo, hi = M.bootstrap_ci(np.arange(10.0))
    assert lo <= m <= hi
    assert M.prob_improvement([2, 3], [0, 1]) == 1.0

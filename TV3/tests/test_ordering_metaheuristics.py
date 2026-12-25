"""T26: LNS, memetic, ILS, đàn kiến và phần thống kê so sánh."""

import numpy as np
import pytest
from ordering_helpers import random_problem

from ordering import (
    AntColony,
    GreedySolver,
    GtspProblem,
    HeldKarpSolver,
    IterationBudget,
    IteratedLocalSearch,
    LargeNeighborhoodSearch,
    LearningLns,
    LocalSearch,
    MemeticSearch,
    PairedTest,
    PatternSelector,
    QLearningChooser,
    SolverComparison,
    TimeBudget,
    UniformChooser,
)

SOLVERS = [LargeNeighborhoodSearch, MemeticSearch, IteratedLocalSearch, LearningLns, AntColony]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cells", [0, 1, 2, 3, 6])
def test_solutions_are_feasible_and_never_beat_the_optimum(solver, cells):
    problem = random_problem(cells, cells=cells) if cells else GtspProblem([[np.inf]], [0])
    found = solver(IterationBudget(60), seed=1).solve(problem)
    assert problem.is_feasible(found.tour)
    assert found.cost >= HeldKarpSolver().solve(problem).cost - 1e-9
    assert found.cost <= GreedySolver().solve(problem).cost + 1e-9


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(3))
def test_optimum_is_found_on_small_problems(solver, seed):
    problem = random_problem(seed, cells=6)
    found = solver(IterationBudget(3000), seed=seed).solve(problem)
    assert found.cost == pytest.approx(HeldKarpSolver().solve(problem).cost)
    assert problem.tour_cost(found.tour) == pytest.approx(found.cost)


@pytest.mark.parametrize("solver", SOLVERS)
def test_same_seed_and_iterations_give_the_same_result(solver):
    problem = random_problem(4, cells=9)
    first, again = (solver(IterationBudget(150), seed=7).solve(problem) for _ in range(2))
    assert first.tour == again.tour
    assert first.details == again.details


@pytest.mark.parametrize("solver", SOLVERS)
def test_history_only_goes_down_and_ends_at_the_answer(solver):
    found = solver(IterationBudget(300), seed=2).solve(random_problem(8, cells=9))
    costs = [cost for _, cost in found.history]
    assert costs == sorted(costs, reverse=True)
    assert costs[-1] == pytest.approx(found.cost)


@pytest.mark.parametrize("solver", SOLVERS)
def test_time_budget_is_respected(solver):
    found = solver(TimeBudget(0.2), seed=0).solve(random_problem(1, cells=15))
    assert 0.2 <= found.seconds < 0.4


def test_comparison_reports_gaps_against_the_exact_optimum():
    solvers = {
        "lns": lambda s, seed: LargeNeighborhoodSearch(IterationBudget(200), seed),
        "ils": lambda s, seed: IteratedLocalSearch(IterationBudget(2000), seed),
    }
    problem = random_problem(3, cells=5)
    report = SolverComparison(solvers, seeds=range(5)).run(problem)
    assert report["reference_is_optimal"]
    assert report["reference"] == pytest.approx(HeldKarpSolver().solve(problem).cost)
    for row in report["summaries"]:
        assert row["runs"] == 5
        assert -1e-9 <= row["q1_gap"] <= row["median_gap"] <= row["q3_gap"] <= row["worst_gap"]


def test_solvers_take_turns_so_a_change_of_machine_speed_hits_them_all():
    calls = []

    def recorder(name):
        return lambda seconds, seed: calls.append((seed, name)) or LargeNeighborhoodSearch(IterationBudget(5), seed)

    SolverComparison({"a": recorder("a"), "b": recorder("b")}, seeds=range(3)).run(random_problem(3, cells=5))
    assert calls == [(seed, name) for seed in range(3) for name in "ab"]


def test_paired_test_directions_and_holm_correction():
    a = np.arange(1.0, 13.0)
    test = PairedTest({"a": a, "b": a + 1.0 + a / 100, "same": a})
    rows = {row["other"]: row for row in test.against("a")}
    assert rows["b"]["better"] == 12 and rows["b"]["p"] < 0.001
    assert rows["b"]["p_holm"] == pytest.approx(2 * rows["b"]["p"])
    assert rows["same"]["tied"] == 12 and rows["same"]["p_holm"] == 1.0


def test_q_learning_prefers_the_rewarded_action():
    agent = QLearningChooser(4, np.random.default_rng(0))
    for _ in range(300):
        action = agent.choose(0)
        agent.learn(0, action, float(action == 2), 0)
    assert agent.q[0].argmax() == 2
    assert np.mean([agent.choose(0) == 2 for _ in range(200)]) > 0.7


def test_q_learning_update_rule():
    agent = QLearningChooser(2, np.random.default_rng(0))
    agent.q[:] = [[0.0, 0.5], [2.0, 1.0], [0.0, 0.0]]
    agent.learn(state=0, action=1, reward=1.0, next_state=1)
    assert agent.q[0, 1] == pytest.approx(0.5 + 0.2 * (1.0 + 0.6 * 2.0 - 0.5))


def test_uniform_chooser_can_replace_q_learning():
    problem = random_problem(6, cells=8)
    found = LearningLns(IterationBudget(400), chooser=UniformChooser).solve(problem)
    assert problem.is_feasible(found.tour)


def colony_on(problem, **options) -> AntColony:
    """Đàn kiến đã sẵn sàng để thả từng con."""
    colony = AntColony(IterationBudget(1), seed=3, **options)
    colony.solve(problem)
    colony._index_nodes()
    return colony


@pytest.mark.parametrize("seed", range(4))
def test_an_ant_visits_every_cell_once_and_knows_the_exact_cost(seed):
    problem = random_problem(seed, cells=7, per_cell=4)
    colony = colony_on(problem)
    for _ in range(20):
        order, cost = colony._walk(np.ones((8, 8)))
        assert sorted(order) == list(problem.cells)
        assert cost == pytest.approx(PatternSelector(problem).cost(order))


def test_ants_do_not_need_the_nodes_of_a_cell_to_be_adjacent():
    problem = random_problem(5, cells=4, per_cell=3)
    mixed = np.concatenate([[0], np.random.default_rng(0).permutation(np.arange(1, 13))])
    shuffled = GtspProblem(problem.cost[np.ix_(mixed, mixed)], problem.cluster[mixed])
    for _ in range(10):
        order, cost = colony_on(shuffled)._walk(np.ones((5, 5)))
        assert cost == pytest.approx(PatternSelector(problem).cost(order))


def test_first_cell_is_drawn_with_the_ant_system_probabilities():
    """P(b) = mùi[0, b] · (1 / chi phí tới b)^greed, chuẩn hóa để tổng bằng 1."""
    problem = random_problem(2, cells=4, per_cell=3)
    colony = colony_on(problem, greed=1.5)
    scent = np.ones((5, 5))
    scent[0, 1:] = [0.2, 1.0, 0.5, 0.8]
    nearest = np.array([problem.block(0, cell).min() for cell in problem.cells])
    expected = scent[0, 1:] * nearest**-1.5
    drawn = np.bincount([colony._walk(scent)[0][0] for _ in range(6000)], minlength=5)[1:]
    assert drawn / 6000 == pytest.approx(expected / expected.sum(), abs=0.03)


def test_scent_gathers_on_the_reinforced_order_and_stays_in_range():
    problem = random_problem(1, cells=6)
    colony, scent, order = colony_on(problem, evaporation=0.3), np.ones((7, 7)), [3, 1, 6, 2, 5, 4]
    for _ in range(200):
        colony._reinforce(scent, order)
    used = np.zeros((7, 7), bool)
    used[[0, *order], [*order, 0]] = True
    assert scent[used] == pytest.approx(1.0)
    assert scent[~used] == pytest.approx(1 / 14)


@pytest.mark.parametrize("record_share", [0.0, 1.0])
@pytest.mark.parametrize("local_search", [None, LocalSearch()])
def test_every_colony_variant_finds_the_optimum_of_a_small_problem(record_share, local_search):
    problem = random_problem(7, cells=6)
    found = AntColony(IterationBudget(3000), record_share=record_share, local_search=local_search).solve(problem)
    assert found.cost == pytest.approx(HeldKarpSolver().solve(problem).cost)

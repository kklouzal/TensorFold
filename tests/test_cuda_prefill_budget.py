from types import SimpleNamespace

from tensorfold.cuda.prefill_budget import PrefillShareBudget


def test_share_accounts_for_pending_prefill_before_capping_new_credit():
    start = SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 80.0)
    end = SimpleNamespace(record=lambda: None, ready=False)
    end.query = lambda: end.ready
    budget = PrefillShareBudget(0.5, 175.0, (start, end))
    budget.add_decode(160.0)
    assert budget.begin()
    budget.end()
    budget.add_decode(30.0)
    assert not budget.begin()
    end.ready = True
    assert budget.begin()
    assert budget.limit(175.0) == 110.0

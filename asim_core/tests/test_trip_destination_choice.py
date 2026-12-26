def test_a_trip_without_a_destination_in_a_small_batch_gets_none(monkeypatch):
    """1.x's interaction_sample_simulate with zero probabilities allowed: a trip none of whose sampled zones
    can be chosen gets no destination (-1), however few sampled zones the call has. The choice itself is
    made over no probabilities (position -99); its zone must not be looked up (a short sample: out of range)."""
    from types import MethodType, SimpleNamespace

    import numpy as np

    import importlib

    td = importlib.import_module("asim_core.components.trip_destination")
    from asim_core.component import StepContext
    from asim_core.seams import Engine

    engine = Engine()
    utils = np.array([0.0, 0.5, -999.0])  # trip 0: two zones; trip 1: one zone it can't choose
    fake = SimpleNamespace(interaction_utilities=lambda fv, coefs, n: utils[:n],
                           probabilities=engine.probabilities, choose=engine.choose)
    ctx = SimpleNamespace(engine=fake, skim_positions=lambda z: np.asarray(z),
                          random=SimpleNamespace(uniform=lambda channel, ids, *a: np.full(len(ids), 0.4)),
                          explicit_error_terms=False)
    ctx.choose = MethodType(StepContext.choose, ctx)
    monkeypatch.setattr(td, "_skims", lambda *a, **k: None)
    sample = {"tour": np.array([0, 0, 1]), "zone": np.array([5, 6, 7]), "prob": np.ones(3),
              "pick_count": np.ones(3, dtype=np.uint32), "od_logsum": np.zeros(3), "dp_logsum": np.zeros(3)}
    chosen, logsums = td.choose_among_sample(ctx, np.array([0, 1]), np.array([100, 101]), {}, {}, sample, None,
                                             (None, None, None), 10_000, "dest", None)
    assert chosen[0] in (5, 6)
    assert chosen[1] == td.NO_DESTINATION and np.isnan(logsums[1])

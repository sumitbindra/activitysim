from asim_core.logsums import logsum_keys


def test_reference_is_1x_rule():
    assert logsum_keys(set(), has_segments=True) == ["out_period", "in_period"]
    assert logsum_keys(set(), has_segments=False) == ["out_period", "in_period", "duration"]



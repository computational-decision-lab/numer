from competition.train_full_universe_shadow_challenger import (
    candidate_features,
    candidate_name,
    raw_features,
)


def test_full_universe_shadow_candidate_matches_rank_dataset_contract():
    raw = raw_features()
    features = candidate_features(104)
    assert len(raw) == 350
    assert len(features) == 700
    assert features[:350] == raw
    assert features[350] == f"{raw[0]}__hist_rank_104w"
    assert features[-1] == f"{raw[-1]}__hist_rank_104w"
    assert candidate_name(104) == "unity350_hist_rank_104w"

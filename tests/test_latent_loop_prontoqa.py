"""Guards for the latent-loop ProntoQA generator (experiments/latent_loop)."""

import random
from pathlib import Path

import pytest

from experiments.latent_loop import prontoqa as P

TOK = Path(__file__).resolve().parents[1] / "artifacts" / "hf-booper-pretrain" / "tokenizer.json"


@pytest.fixture(scope="module")
def enc():
    if not TOK.exists():
        pytest.skip("booper tokenizer artifact not present")
    return P.Encoder(TOK)


@pytest.mark.parametrize("hops", range(1, P.MAX_HOPS + 1))
def test_label_is_derivable_and_length_is_fixed(enc, hops):
    rng = random.Random(hops)
    for _ in range(50):
        ex = P.generate(hops, rng)
        assert P.check(ex) == ex.answer
        assert len(ex.facts) + 1 == P.N_SENTENCES


def test_concept_ids_match_as_subject_and_object(enc):
    # regression: "such." (sentence-final) and "such" must encode alike
    ex = P.generate(2, random.Random(0))
    ids, _, _ = enc.pair(ex)
    c = enc.chunk_ids(ex.entity_type)
    assert len(c) == 1
    assert ids.count(c[0]) >= 2  # entity fact + its rule


def test_inline_queries_are_correct(enc):
    rng = random.Random(1)
    for h in range(1, 5):
        ex = P.generate(h, rng)
        reach = P.reachable(ex)
        for text, ans in P.inline_queries(ex, 6, rng):
            concept = text.rsplit(" ", 1)[1].rstrip(".")
            assert (concept in reach) == (ans == "true")

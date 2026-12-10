"""Synthetic ProntoQA-style multi-hop logic questions (arXiv 2210.01240).

Each example is a shuffled list of facts about made-up concepts, one fact
about an entity, and a true/false query, in booper's pair layout:

    <bos> {facts} True or false: Max is bitter. <sep> true <eos>

Construction for `hops = k` (k rules must be chained to answer):

* main chain   Max is c0.  c0 -> c1 -> ... -> c_{k-1},  c_{k-1} is (not) P
* decoy chain  d0 -> d1 -> ... -> d_{k-1},              d_{k-1} is (not) P
  with the OPPOSITE polarity, so "find the sentence that mentions P" is never
  enough: the model has to know which of the two P-facts it is connected to.
* distractor facts pad every example to the same number of sentences
  (`N_SENTENCES`): branches off main-chain nodes into dead-end concepts,
  unrelated rule chains, and facts about other properties. Because the
  sentence count is fixed, a 7-hop test question is the same length as a
  2-hop training question -- depth generalisation isn't confounded with
  length generalisation.

Nothing a distractor says ever connects the entity to P, so the label is
always exactly the polarity of the main chain's last rule. `check()` re-derives
it by forward chaining over the generated facts as a guard.
"""

from __future__ import annotations

import argparse
import functools
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

_WORD_OR_PUNCT = re.compile(r"[A-Za-z]+|[^A-Za-z\s]+")

N_SENTENCES = 20  # 1 entity fact + 2k rules + fillers; k<=8 -> >=3 fillers
MAX_HOPS = 8

_ONSETS = ["w", "y", "z", "t", "g", "r", "b", "j", "v", "l", "s", "n", "d", "k", "f", "m", "sh", "st"]
_VOWELS = ["a", "e", "i", "o", "u"]
_CODAS = ["mpus", "mpus", "rpus", "ffin", "lbit", "rmox", "nzer", "ddle", "rk", "sp"]


def _concept_pool() -> list[str]:
    words = set()
    for o in _ONSETS:
        for v in _VOWELS:
            for c in _CODAS:
                words.add(o + v + c)
    return sorted(words)


CONCEPTS = _concept_pool()  # 900 nonsense nouns
PROPERTIES = [
    "bitter", "sweet", "red", "blue", "small", "large", "happy", "sad", "hot", "cold",
    "fast", "slow", "loud", "quiet", "wooden", "metallic", "shy", "bright", "dull", "wet",
]
ENTITIES = ["Max", "Sam", "Alex", "Rex", "Fae", "Polly", "Wren", "Stella", "Sally", "Jo"]


@dataclass
class Example:
    hops: int
    facts: list[str]
    query: str
    answer: str  # "true" / "false" (single BPE tokens)
    # structural data for check()
    rules: list[tuple[str, str]]          # (sub, super)
    props: list[tuple[str, str, bool]]    # (concept, property, positive)
    entity: str
    entity_type: str
    target: str

    @property
    def question(self) -> str:
        return self.text(query_first=False)

    @property
    def entity_fact(self) -> str:
        return f"{self.entity} is a {self.entity_type}."

    def text(self, query_first: bool = False) -> str:
        # The entity fact opens the prompt, never shuffled into the rules.
        # With causal attention that gives one fixed place to start the
        # chain from.
        facts = " ".join(self.facts)
        if query_first:
            return f"{self.query} {self.entity_fact} {facts}"
        return f"{self.entity_fact} {facts} {self.query}"

    def to_dict(self) -> dict:
        return {"hops": self.hops, "question": self.question, "answer": self.answer}


def _rule(a: str, b: str, rng: random.Random) -> str:
    return rng.choice(["Every {} is a {}.", "Each {} is a {}."]).format(a, b)


def _prop(a: str, p: str, pos: bool, rng: random.Random) -> str:
    q = rng.choice(["Every", "Each"])
    return f"{q} {a} is {p}." if pos else f"{q} {a} is not {p}."


def generate(hops: int, rng: random.Random, n_sentences: int = N_SENTENCES, decoy: bool = True) -> Example:
    """`decoy=False` drops the opposite-polarity chain: the answer is then the
    polarity of the only fact about the target property -- a one-lookup
    stepping stone used early in training. Test sets always use decoy=True."""
    assert 1 <= hops <= MAX_HOPS
    names = rng.sample(CONCEPTS, 2 * hops + 2 * n_sentences)
    main, names = names[:hops], names[hops:]
    decoy_chain, names = names[:hops], names[hops:]
    target = rng.choice(PROPERTIES)
    other_props = [p for p in PROPERTIES if p != target]
    entity = rng.choice(ENTITIES)
    positive = rng.random() < 0.5

    rules: list[tuple[str, str]] = []
    props: list[tuple[str, str, bool]] = []
    sents: list[str] = []
    chains = [(main, positive)] + ([(decoy_chain, not positive)] if decoy else [])
    for chain, pos in chains:
        for a, b in zip(chain, chain[1:]):
            rules.append((a, b))
            sents.append(_rule(a, b, rng))
        props.append((chain[-1], target, pos))
        sents.append(_prop(chain[-1], target, pos, rng))

    fresh = iter(names)
    n_fill = n_sentences - 1 - len(sents)  # -1: the entity fact
    # Every filler concept that gets a parent is fresh, so fillers can only
    # extend trees downward into dead ends -- never back into a chain, never
    # to `target` (filler properties are drawn from other_props).
    nodes_with_kids = list(main) + (list(decoy_chain) if decoy else [])
    for _ in range(n_fill):
        kind = rng.random()
        if kind < 0.45:  # branch off an existing node into a fresh dead end
            a = rng.choice(nodes_with_kids)
            b = next(fresh)
            rules.append((a, b))
            sents.append(_rule(a, b, rng))
            nodes_with_kids.append(b)
        elif kind < 0.75:  # property fact about some node
            a = rng.choice(nodes_with_kids)
            p = rng.choice(other_props)
            pos = rng.random() < 0.5
            props.append((a, p, pos))
            sents.append(_prop(a, p, pos, rng))
        else:  # unrelated rule between two fresh concepts
            a, b = next(fresh), next(fresh)
            rules.append((a, b))
            sents.append(_rule(a, b, rng))
            nodes_with_kids.append(b)
    rng.shuffle(sents)
    ex = Example(
        hops=hops, facts=sents, query=f"True or false: {entity} is {target}.",
        answer="true" if positive else "false", rules=rules, props=props,
        entity=entity, entity_type=main[0], target=target,
    )
    assert check(ex) == ex.answer, ex
    return ex


def reachable(ex: Example) -> set[str]:
    """Every concept the entity provably belongs to (its type included)."""
    supers: dict[str, list[str]] = {}
    for a, b in ex.rules:
        supers.setdefault(a, []).append(b)
    seen, frontier = {ex.entity_type}, [ex.entity_type]
    while frontier:
        nxt = []
        for c in frontier:
            for s in supers.get(c, []):
                if s not in seen:
                    seen.add(s)
                    nxt.append(s)
        frontier = nxt
    return seen


def check(ex: Example) -> str:
    """Forward-chain from the entity's type; return the derived answer."""
    seen = reachable(ex)
    verdicts = {pos for c, p, pos in ex.props if p == ex.target and c in seen}
    assert len(verdicts) == 1, "ambiguous or underivable example"
    return "true" if verdicts.pop() else "false"


def inline_queries(ex: Example, k: int, rng: random.Random) -> list[tuple[str, str]]:
    """Up to k extra training questions over the same facts, "True or false:
    Max is a X." -- true iff X is a (strict) ancestor of the entity's type,
    false for a concept that appears in the context but isn't one (decoy
    chain, unrelated rules). Same binding/chaining skill as the real question,
    but several supervised bits per sequence instead of one. Training only."""
    reach = reachable(ex) - {ex.entity_type}
    mentioned = {c for r in ex.rules for c in r} | {c for c, _, _ in ex.props}
    # Negatives are restricted to concepts that are also some rule's object,
    # like every positive is: otherwise "was X ever after 'is a'?" alone
    # scores ~75% and the model settles there instead of chaining.
    objects = {b for _, b in ex.rules}
    unreach = sorted((mentioned & objects) - reach - {ex.entity_type})
    reach = sorted(reach)
    out = []
    for _ in range(k):
        pool, ans = (reach, "true") if rng.random() < 0.5 else (unreach, "false")
        if not pool:
            pool, ans = (unreach, "false") if ans == "true" else (reach, "true")
        if not pool:
            break
        out.append((f"True or false: {ex.entity} is a {rng.choice(pool)}.", ans))
    return out


# --- tokenization ------------------------------------------------------------


class Encoder:
    """booper's BPE tokenizer with a per-chunk cache (the stock `encode`
    replays all 16k merges for every chunk; our sentences reuse a few
    hundred distinct chunks)."""

    def __init__(self, tokenizer_path: Path, n_concepts: int = 60):
        from babble.subword import BPETokenizer, _chunks

        self.tok = BPETokenizer.from_json(tokenizer_path)
        # Keep only names that cost <=2 BPE tokens (and 1-token entities):
        # shorter prompts, same logic. Mutates the module pools so that
        # generate() draws from the filtered lists.
        #
        # Attempt 1 used the syllable-built names above, which cost 2 tokens
        # each; no model got off chance in ~100k examples. Concept names are
        # `n_concepts` lowercase alphabetic fragments that are single tokens in
        # booper's vocab ("comp", "ound", "prov", ...): still meaningless, but
        # one id per concept, so "is this the same concept?" is a token match.
        # The pool is small (60) on purpose: with 500 names each embedding
        # saw too few updates for any lookup circuit to form on a CPU budget.
        # 60 still covers the worst case (2*8 chain + 2*20 filler names).
        global CONCEPTS, ENTITIES
        stop = set(PROPERTIES) | {"every", "each", "true", "false", "not", "is", "or"}
        cands = []
        for i in range(256, 256 + len(self.tok.merges)):
            w = self.tok.vocab[i].decode("utf-8", "replace")
            if w.isascii() and w.isalpha() and w.islower() and 4 <= len(w) <= 7 and w not in stop:
                if self.tok._encode_chunk(w) == [i]:
                    cands.append(w)
        CONCEPTS[:] = sorted(random.Random(0).sample(cands, n_concepts))
        ENTITIES[:] = [w for w in ENTITIES if len(self.tok._encode_chunk(w)) == 1]
        self._chunks = _chunks
        self.sp = self.tok.specials
        self.vocab_size = self.tok.vocab_size
        self.true_id = self.chunk_ids("true")
        self.false_id = self.chunk_ids("false")
        assert len(self.true_id) == 1 and len(self.false_id) == 1
        self.true_id, self.false_id = self.true_id[0], self.false_id[0]

    @functools.lru_cache(maxsize=None)
    def chunk_ids(self, chunk: str) -> tuple[int, ...]:
        return tuple(self.tok._encode_chunk(chunk))

    def encode(self, text: str) -> list[int]:
        # booper's BPE pretokenizes whitespace runs into their own chunks, so
        # every single space is a token of its own -- half of each prompt.
        # They carry no information here (every word boundary is also a token
        # boundary), so they're dropped to halve sequence length on CPU.
        #
        # Punctuation is split off words too: the pretokenizer only splits on
        # whitespace, so "such." and "such" are different chunks with
        # different ids, and a concept would get one id as a subject
        # ("Every such is ...") and another as an object ("... is a such.").
        # That silently made every lookup unlearnable in the first attempts.
        out: list[int] = []
        for c in _WORD_OR_PUNCT.findall(text):
            out.extend(self.chunk_ids(c))
        return out

    def answer_id(self, ans: str) -> int:
        return self.true_id if ans == "true" else self.false_id

    def pair(self, ex: Example, query_first: bool = False,
             inline: list[tuple[str, str]] = ()) -> tuple[list[int], int, list[tuple[int, int]]]:
        """`<bos> question <sep> answer <eos>`; returns ids, the index of
        `<sep>` (the position whose next-token prediction is the answer), and
        (position, answer id) for each inline training question, which sit
        between the facts and the real query (query-last layout only)."""
        sup: list[tuple[int, int]] = []
        if not inline:
            q = [self.sp.bos] + self.encode(ex.text(query_first))
        else:
            assert not query_first
            q = [self.sp.bos] + self.encode(ex.entity_fact + " " + " ".join(ex.facts))
            for text, ans in inline:
                q += self.encode(text)
                sup.append((len(q) - 1, self.answer_id(ans)))
                q += [self.answer_id(ans)] + self.encode(".")
            q += self.encode(ex.query)
        q.append(self.sp.sep)
        return q + [self.answer_id(ex.answer), self.sp.eos], len(q) - 1, sup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hops", type=int, nargs="+", default=list(range(1, MAX_HOPS + 1)))
    ap.add_argument("--n", type=int, default=3, help="examples per hop count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write JSONL here instead of printing")
    args = ap.parse_args()
    Encoder(Path(__file__).resolve().parents[2] / "artifacts" / "hf-booper-pretrain" / "tokenizer.json")  # sets name pools
    rng = random.Random(args.seed)
    rows = [generate(h, rng).to_dict() for h in args.hops for _ in range(args.n)]
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:
        for r in rows:
            print(f"[{r['hops']} hops] {r['question']} -> {r['answer']}")


if __name__ == "__main__":
    main()

import copy
import importlib.util

import pytest

from rvlm.eval.normalise import norm_amount, norm_count, normalise
from rvlm.eval.score import Counts, aggregate, pair_items, score_receipt
from rvlm.eval.ted import Node, build_tree, levenshtein, ted_accuracy, tree_edit_distance
from rvlm.testing.synthetic import make_receipt

GOLD = {
    "menu": [
        {"nm": "Nasi Goreng", "cnt": "2 x", "unitprice": "25,000", "price": "50,000"},
        {"nm": "Ice Tea", "cnt": "1 x", "price": "8,000",
         "sub": [{"nm": "Less Sugar", "price": "0"}]},
        {"nm": "Kerupuk", "cnt": "1", "price": "3,000"},
    ],
    "sub_total": {"subtotal_price": "61,000", "tax_price": "6,100"},
    "total": {"total_price": "67,100", "cashprice": "100,000", "changeprice": "32,900"},
}  # fmt: skip
N_LEAVES = 4 + 3 + 2 + 3 + 2 + 3  # 17


# ---- normalisation -------------------------------------------------------------


@pytest.mark.parametrize(
    "a,b,same",
    [
        ("28,000", "28.000", True),
        ("Rp 28.000", "28000", True),
        ("28,000.00", "28,000", True),
        ("-2,727", "2,727", False),
        ("1,400 -", "-1,400", True),
        ("18,182 15,455", "18,182", False),  # several amounts: text rule, no match
        ("28,000", "28,001", False),
    ],
)
def test_amount_normalisation(a, b, same):
    assert (normalise("menu.price", a) == normalise("menu.price", b)) is same


@pytest.mark.parametrize("v,n", [("1 x", "1"), ("1x", "1"), ("2.00", "2"), ("x3", "3"),
                                 ("12", "12"), ("TRIPPLE CHEESE", None)])  # fmt: skip
def test_count_normalisation(v, n):
    assert norm_count(v) == n


def test_text_normalisation_is_strict_but_ignores_case_and_spacing():
    assert normalise("menu.nm", " Nasi  GORENG ") == normalise("menu.nm", "nasi goreng")
    assert normalise("menu.nm", "Nasi Goreng.") != normalise("menu.nm", "nasi goreng")


def test_unparseable_amount_falls_back_to_text():
    assert norm_amount("n/a") is None
    assert normalise("total.total_price", "n/a") == "txt:n/a"


# ---- tree edit distance --------------------------------------------------------


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("same", "same") == 0


def test_ted_identity_and_empty():
    t = build_tree(GOLD)
    assert tree_edit_distance(t, t) == 0
    # From the empty tree everything is inserted: 1 per key/subtree node + value lengths.
    empty = tree_edit_distance(build_tree({}), build_tree({"total": {"total_price": "10"}}))
    assert empty == 1 + 1 + 2  # "total" node, "total_price" node, leaf "10"


def test_ted_counts_a_character_edit():
    a = build_tree({"total": {"total_price": "67,100"}})
    b = build_tree({"total": {"total_price": "67,108"}})
    assert tree_edit_distance(a, b) == 1


def test_ted_small_hand_case():
    # root(a(b), c) -> root(a, c): delete one internal node "b" (cost 1).
    t1 = Node("r", [Node("a", [Node("b")]), Node("c")])
    t2 = Node("r", [Node("a"), Node("c")])
    assert tree_edit_distance(t1, t2) == 1
    assert tree_edit_distance(t2, t1) == 1


def test_ted_accuracy_bounds():
    assert ted_accuracy(GOLD, GOLD) == 1.0
    assert ted_accuracy(None, GOLD) == 0.0
    assert 0.0 <= ted_accuracy({"total": {"total_price": "1"}}, GOLD) < 0.5


@pytest.mark.skipif(importlib.util.find_spec("zss") is None, reason="zss not installed")
def test_ted_matches_zss_reference():
    import zss

    from rvlm.eval.ted import insert_remove_cost, update_cost

    def to_zss(n):
        z = zss.Node(n.label)
        for c in n.children:
            z.addkid(to_zss(c))
        return z

    for s in range(15):
        a = build_tree(make_receipt(s).label)
        b = build_tree(make_receipt(s + 100).label)
        ref = zss.distance(
            to_zss(a),
            to_zss(b),
            get_children=zss.Node.get_children,
            insert_cost=lambda n: insert_remove_cost(Node(n.label)),
            remove_cost=lambda n: insert_remove_cost(Node(n.label)),
            update_cost=lambda x, y: update_cost(Node(x.label), Node(y.label)),
        )
        assert tree_edit_distance(a, b) == ref


# ---- field scoring -------------------------------------------------------------


def test_perfect_prediction():
    s = score_receipt(copy.deepcopy(GOLD), GOLD)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (N_LEAVES, 0, 0)
    assert s.exact and s.ted == 1.0 and s.counts.f1 == 1.0


def test_item_order_does_not_matter_but_format_of_numbers_does_not_either():
    pred = copy.deepcopy(GOLD)
    pred["menu"].reverse()
    pred["total"]["total_price"] = "67.100"
    s = score_receipt(pred, GOLD)
    assert s.counts.f1 == 1.0 and s.exact
    assert s.ted < 1.0  # TED is order- and character-sensitive by design


def test_missing_item():
    pred = copy.deepcopy(GOLD)
    del pred["menu"][2]
    s = score_receipt(pred, GOLD)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (N_LEAVES - 3, 0, 3)
    assert not s.exact


def test_hallucinated_item_and_field():
    pred = copy.deepcopy(GOLD)
    pred["menu"].append({"nm": "Es Jeruk", "price": "9,000"})
    pred["total"]["emoneyprice"] = "67,100"
    s = score_receipt(pred, GOLD)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (N_LEAVES, 3, 0)


def test_misread_value_is_one_fp_and_one_fn():
    pred = copy.deepcopy(GOLD)
    pred["menu"][0]["price"] = "58,000"
    s = score_receipt(pred, GOLD)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (N_LEAVES - 1, 1, 1)
    assert s.by_field["menu.price"].fp == 1


def test_right_price_on_wrong_item_gets_no_credit():
    # Names swapped between two items: the pairing follows names, so prices disagree.
    pred = copy.deepcopy(GOLD)
    pred["menu"][0]["price"], pred["menu"][2]["price"] = (
        GOLD["menu"][2]["price"],
        GOLD["menu"][0]["price"],
    )
    s = score_receipt(pred, GOLD)
    assert s.by_field["menu.price"].tp == 1  # only Ice Tea's price is right


def test_merged_items_cost_both_items():
    pred = copy.deepcopy(GOLD)
    pred["menu"] = [{"nm": "Nasi Goreng Kerupuk", "cnt": "3", "price": "53,000"}, pred["menu"][1]]
    s = score_receipt(pred, GOLD)
    # Nasi Goreng pairs with the merged item (names similar) but every value differs.
    assert s.counts.tp == N_LEAVES - 4 - 3 + 0
    assert s.counts.fn >= 7


def test_sub_items_are_paired_inside_their_item():
    pred = copy.deepcopy(GOLD)
    pred["menu"][1]["sub"] = [{"nm": "Less Sugar", "price": "1,000"}]
    s = score_receipt(pred, GOLD)
    assert s.by_field["menu.sub.price"].fp == 1 and s.by_field["menu.sub.nm"].tp == 1


def test_dissimilar_names_do_not_pair():
    pred = {"menu": [{"nm": "Zzz Qqq", "price": "50,000"}]}
    gold = {"menu": [{"nm": "Nasi Goreng", "price": "50,000"}]}
    assert pair_items(pred["menu"], gold["menu"], min_sim=0.5) == []
    s = score_receipt(pred, gold)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (0, 2, 2)


def test_nameless_items_pair_on_other_fields():
    assert pair_items([{"price": "5"}], [{"price": "5"}], 0.5) == [(0, 0)]
    assert pair_items([{"price": "5"}], [{"price": "6"}], 0.5) == []


def test_parse_failure_scores_all_gold_as_missed():
    s = score_receipt(None, GOLD)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (0, 0, N_LEAVES)
    assert not s.parsed and s.ted == 0.0


def test_aggregate_micro_and_groups():
    scores = [score_receipt(copy.deepcopy(GOLD), GOLD), score_receipt(None, GOLD)]
    agg = aggregate(scores)
    assert agg["micro"]["tp"] == N_LEAVES and agg["micro"]["fn"] == N_LEAVES
    assert agg["micro"]["recall"] == 0.5 and agg["micro"]["precision"] == 1.0
    assert agg["parse_failure_rate"] == 0.5 and agg["exact_match_rate"] == 0.5
    assert set(agg["by_group"]) == {"menu", "sub_total", "total"}
    assert agg["by_field"]["menu.price"]["support"] == 6


def test_counts_f1_edge_cases():
    assert Counts().f1 == 1.0
    assert Counts(tp=0, fp=1, fn=0).f1 == 0.0


def test_synthetic_labels_score_perfectly_against_themselves():
    for s in range(50):
        lab = make_receipt(s).label
        assert score_receipt(copy.deepcopy(lab), lab).exact


def test_duplicate_names_pair_by_their_other_fields_whatever_the_order():
    # Seen in CORD validation: same item twice, prices printed "40,000." and "40,000".
    gold = {"menu": [{"nm": "Tahu Telor Asin", "cnt": "1 x", "price": "40,000."},
                     {"nm": "Tahu Telor Asin", "cnt": "2 x", "price": "80,000"}]}  # fmt: skip
    for order in ([0, 1], [1, 0]):
        pred = {"menu": [copy.deepcopy(gold["menu"][k]) for k in order]}
        pred["menu"][order.index(0)]["price"] = "40,000"  # same amount, other spelling
        s = score_receipt(pred, gold)
        assert s.counts.f1 == 1.0, order


def test_shuffling_items_never_changes_f1_on_synthetic_receipts():
    import random

    rng = random.Random(1)
    for s in range(100):
        lab = make_receipt(s).label
        pred = copy.deepcopy(lab)
        rng.shuffle(pred["menu"])
        assert score_receipt(pred, lab).counts.f1 == 1.0


def test_same_name_rows_that_differ_only_in_sub_items_pair_correctly():
    gold = {"menu": [
        {"nm": "Ice Latte", "price": "30,000", "sub": [{"nm": "Oat Milk", "price": "5,000"}]},
        {"nm": "Ice Latte", "price": "30,000", "sub": [{"nm": "Less Sugar", "price": "0"}]},
    ]}  # fmt: skip
    for order in ([0, 1], [1, 0]):
        pred = {"menu": [copy.deepcopy(gold["menu"][k]) for k in order]}
        assert score_receipt(pred, gold).counts.f1 == 1.0, order

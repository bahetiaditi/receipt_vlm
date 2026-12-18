import pytest

from rvlm.data.schema import SchemaError, canonicalize, field_name, iter_leaves, validate
from rvlm.testing.synthetic import make_receipt


def kinds(repairs):
    return sorted(r.kind for r in repairs)


def test_single_item_dict_becomes_list():
    canon, repairs = canonicalize({"menu": {"nm": "TEA", "price": "5,000"}})
    assert canon == {"menu": [{"nm": "TEA", "price": "5,000"}]}
    assert kinds(repairs) == ["dict_to_list"]


def test_nested_sub_dict_becomes_list():
    raw = {"menu": [{"nm": "TEA", "price": "6,000", "sub": {"nm": "ICE", "price": "1,000"}}]}
    canon, repairs = canonicalize(raw)
    assert canon["menu"][0]["sub"] == [{"nm": "ICE", "price": "1,000"}]
    assert kinds(repairs) == ["dict_to_list"]


def test_flat_v1_sub_keys_become_nested():
    raw = {"menu": [{"nm": "TEA", "price": "7,000", "sub_nm": ["ICE", "LEMON"],
                     "sub_price": ["1,000", "1,000"]}]}  # fmt: skip
    canon, repairs = canonicalize(raw)
    assert canon["menu"][0]["sub"] == [
        {"nm": "ICE", "price": "1,000"},
        {"nm": "LEMON", "price": "1,000"},
    ]
    assert "flat_sub_keys" in kinds(repairs)


def test_list_leaf_is_joined_and_reported():
    canon, repairs = canonicalize({"menu": [{"nm": ["ICED", "LATTE"], "price": "1"}]})
    assert canon["menu"][0]["nm"] == "ICED LATTE"
    assert kinds(repairs) == ["list_leaf_joined"]
    assert repairs[0].raw == '["ICED", "LATTE"]'


def test_identical_list_leaf_collapses_instead_of_joining():
    # Seen in CORD: the same subtotal labelled twice; joining gave "49,636 49,636".
    canon, repairs = canonicalize({"sub_total": {"subtotal_price": ["49,636", " 49,636"]}})
    assert canon["sub_total"]["subtotal_price"] == "49,636"
    assert kinds(repairs) == ["list_leaf_deduped"]


def test_dict_group_given_as_list_is_merged():
    # Seen once in CORD train (cord_train_0692): sub_total as a list of blocks.
    raw = {"sub_total": [{"subtotal_price": "10,000"}, {"tax_price": "1,000"}]}
    canon, repairs = canonicalize(raw)
    assert canon["sub_total"] == {"subtotal_price": "10,000", "tax_price": "1,000"}
    assert kinds(repairs) == ["list_group_merged"]


def test_merged_group_with_repeated_key_goes_through_list_leaf_rules():
    same = {"sub_total": [{"subtotal_price": "10,000"}, {"subtotal_price": "10,000"}]}
    canon, repairs = canonicalize(same)
    assert canon["sub_total"]["subtotal_price"] == "10,000"
    assert kinds(repairs) == ["list_group_merged", "list_leaf_deduped"]
    diff = {"sub_total": [{"etc": "A"}, {"etc": "B"}]}
    assert canonicalize(diff)[0]["sub_total"]["etc"] == "A B"


def test_key_order_is_canonical_and_whitespace_stripped():
    raw = {"total": {"cashprice": " 50,000 ", "total_price": "45,000"},
           "menu": [{"price": "45,000", "cnt": "1", "nm": "RICE"}]}  # fmt: skip
    canon, _ = canonicalize(raw)
    assert list(canon) == ["menu", "total"]
    assert list(canon["menu"][0]) == ["nm", "cnt", "price"]
    assert list(canon["total"]) == ["total_price", "cashprice"]
    assert canon["total"]["cashprice"] == "50,000"


def test_unknown_field_kept_but_reported():
    canon, repairs = canonicalize({"total": {"total_price": "1", "tip_price": "2"}})
    assert canon["total"]["tip_price"] == "2"
    assert kinds(repairs) == ["unknown_key"]


def test_empty_groups_dropped():
    canon, _ = canonicalize({"menu": [], "sub_total": {}, "total": {"total_price": "1"}})
    assert canon == {"total": {"total_price": "1"}}


@pytest.mark.parametrize(
    "bad",
    [{"store": {"nm": "X"}}, {"total": ["1"]}, {"menu": [{"nm": {"x": 1}}]}, {"menu": "TEA"}],
)
def test_unsupported_structures_raise(bad):
    with pytest.raises(SchemaError):
        canonicalize(bad)


def test_validate_is_idempotence_check():
    canon, _ = canonicalize({"menu": {"nm": "TEA"}})
    validate(canon)
    with pytest.raises(SchemaError):
        validate({"menu": {"nm": "TEA"}})
    with pytest.raises(SchemaError):
        validate({"total": {"cashprice": "1", "total_price": "1"}})  # wrong key order


def test_synthetic_labels_are_canonical():
    for s in range(100):
        validate(make_receipt(s).label)


def test_iter_leaves_and_field_names():
    canon, _ = canonicalize({"menu": [{"nm": "A", "sub": [{"nm": "B", "price": "1"}]}],
                             "total": {"total_price": "1"}})  # fmt: skip
    leaves = list(iter_leaves(canon))
    assert leaves == [
        ("menu[0].nm", "A"),
        ("menu[0].sub[0].nm", "B"),
        ("menu[0].sub[0].price", "1"),
        ("total.total_price", "1"),
    ]
    assert [field_name(p) for p, _ in leaves] == [
        "menu.nm", "menu.sub.nm", "menu.sub.price", "total.total_price",
    ]  # fmt: skip

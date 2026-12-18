import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rvlm.config import load_config
from rvlm.data import cord, eda, splits
from rvlm.testing.synthetic import make_receipt


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def write_fake_cord(path, seeds, bad_label_at=None, list_group_at=None):
    """A parquet file laid out like CORD v2 on Hugging Face, from synthetic receipts."""
    images, gts = [], []
    for i, s in enumerate(seeds):
        r = make_receipt(s)
        gt_parse = r.label
        if i == bad_label_at:
            gt_parse = {"store": {"nm": "X"}}  # unknown top-level group
        if i == list_group_at:  # CORD quirk seen in cord_train_0692
            st = gt_parse["sub_total"]
            gt_parse = dict(gt_parse, sub_total=[{k: v} for k, v in st.items()])
        # Raw CORD quirk: single-item menus are dicts.
        if len(gt_parse.get("menu", [])) == 1:
            gt_parse = dict(gt_parse, menu=gt_parse["menu"][0])
        images.append({"bytes": _png(r.image), "path": f"{s}.png"})
        gts.append(json.dumps({"gt_parse": gt_parse, "meta": {"image_id": s}}))
    table = pa.table({"image": images, "ground_truth": gts})
    pq.write_table(table, path)
    return path


@pytest.fixture
def fake_paths(tmp_path):
    return {
        "train": [write_fake_cord(tmp_path / "train-0.parquet", range(0, 12), list_group_at=2)],
        "validation": [write_fake_cord(tmp_path / "validation-0.parquet", range(12, 15))],
        "test": [write_fake_cord(tmp_path / "test-0.parquet", range(15, 18), bad_label_at=1)],
    }


def all_records(paths):
    for s in cord.SPLITS:
        yield from cord.iter_split(s, paths[s])


def test_parquet_files_grouped_by_split():
    files = [
        "README.md",
        "data/train-00001-of-00002.parquet",
        "data/train-00000-of-00002.parquet",
        "data/validation-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ]
    got = cord.parquet_files_by_split(files)
    assert got["train"] == [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    with pytest.raises(FileNotFoundError, match="validation"):
        cord.parquet_files_by_split(["data/train-0.parquet", "data/test-0.parquet"])


def test_iter_split_canonicalises_and_reports_errors(fake_paths):
    recs = list(all_records(fake_paths))
    assert [r.receipt_id for r in recs[:2]] == ["cord_train_0000", "cord_train_0001"]
    good = [r for r in recs if r.error is None]
    assert len(good) == 17 and len(recs) == 18
    single = [r for r in good if any(x.kind == "dict_to_list" for x in r.repairs)]
    assert single and all(isinstance(r.label["menu"], list) for r in single)
    assert good[0].label == make_receipt(0).label
    assert good[0].image_size() == (make_receipt(0).image.height, make_receipt(0).image.width)
    bad = [r for r in recs if r.error]
    assert bad[0].receipt_id == "cord_test_0001" and "store" in bad[0].error
    merged = recs[2]
    assert merged.error is None and merged.label == make_receipt(2).label
    assert any(x.kind == "list_group_merged" for x in merged.repairs)
    assert json.loads(merged.raw_gt)["meta"] == {"image_id": 2}


def test_missing_columns_fail_loudly(tmp_path):
    p = tmp_path / "train-0.parquet"
    pq.write_table(pa.table({"img": [b"x"], "label": ["{}"]}), p)
    with pytest.raises(ValueError, match="expected image and ground_truth"):
        list(cord.read_parquet_rows([p]))


def test_splits_freeze_and_detect_changes(fake_paths, tmp_path):
    frozen = splits.build("fake/cord", "abc123", all_records(fake_paths))
    assert frozen["counts"] == {"train": 12, "validation": 3, "test": 3}
    path = tmp_path / "splits" / "cord.json"
    splits.write(frozen, path)
    again = splits.build("fake/cord", "abc123", all_records(fake_paths))
    assert splits.diff(splits.read(path), again) == []

    moved = json.loads(json.dumps(again))
    rid = next(iter(moved["splits"]["train"]))
    moved["splits"]["train"][rid] = "0" * 16
    moved["revision"] = "def456"
    problems = splits.diff(frozen, moved)
    assert any("revision" in p for p in problems)
    assert any("1 receipts changed" in p for p in problems)


def test_fingerprint_sees_image_and_raw_label():
    a = splits.fingerprint(b"img", '{"gt_parse": {"total": {"total_price": "1"}}}')
    assert a != splits.fingerprint(b"img2", '{"gt_parse": {"total": {"total_price": "1"}}}')
    assert a != splits.fingerprint(b"img", '{"gt_parse": {"total": {"total_price": "2"}}}')


def test_format_version_change_demands_refreeze(fake_paths):
    current = splits.build("fake/cord", "abc123", all_records(fake_paths))
    old = dict(current, format_version=1)
    assert "refreeze" in splits.diff(old, current)[0]


def test_eda_on_synthetic(fake_paths):
    spec = load_config().vision.spec()
    report = eda.compute(all_records(fake_paths), spec, coverage_q=0.9, span=8.0,
                         ceiling_tokens=2048, tolerances=(0.0, 0.01))  # fmt: skip
    assert report["receipts"] == 17
    assert report["by_split"] == {"train": 12, "validation": 3, "test": 2}
    assert len(report["canonicalize_errors"]) == 1
    assert report["fields"]["total.total_price"]["share"] == 1.0
    # Synthetic receipts are arithmetically consistent: no gold-rule failures.
    for rule, stats in report["gold_rule_audit"].items():
        assert stats["fail"] == 0, rule
        assert set(stats["fail_rate_by_tolerance"]) <= {"0.0", "0.01"}
    ex = report["repairs"]["examples"]
    assert any(e["kind"] == "list_group_merged" and e["id"] == "cord_train_0002" for e in ex)
    items = report["items"]
    assert items["total_items"] >= 17
    assert items["receipts_with_uniform_items"] <= 17
    assert set(report["amounts"]["separator_style"]["total.total_price"]) <= {"comma", "dot",
                                                                              "none"}  # fmt: skip
    levels = report["images"]["proposed_sweep_levels"]
    assert len(levels) == 5 and levels == sorted(levels, reverse=True)


def test_propose_sweep_properties():
    spec = load_config().vision.spec()
    pixels = [3000 * 4000] * 50 + [1000 * 750] * 50
    levels = eda.propose_sweep(pixels, spec, coverage_q=0.9, span=8.0, ceiling_tokens=2048)
    assert levels[0] == 2048 * eda.PIXEL_UNIT  # capped by the token ceiling
    assert all(lv % eda.PIXEL_UNIT == 0 for lv in levels)
    assert 7.5 <= levels[0] / levels[-1] <= 8.5
    small = eda.propose_sweep([450 * 420] * 10, spec, 0.9, 8.0, 2048)
    assert small[-1] >= spec.min_pixels and len(set(small)) == 5

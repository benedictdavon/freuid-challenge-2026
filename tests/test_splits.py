from __future__ import annotations

import pandas as pd

from freuid.data.dataset import FreuidImageDataset
from freuid.data.splits import (
    assert_no_group_leakage,
    build_duplicate_safe_groups,
    country_holdout,
    group_kfold_by_type,
    leave_one_type_out,
    parse_country,
    parse_subtype,
    pseudo_private_two_type_holdout,
    random_stratified_split,
    subtype_holdout,
)


def make_metadata() -> pd.DataFrame:
    rows = []
    for country in ("A", "B", "C", "D"):
        for subtype in ("ID", "DL"):
            doc_type = f"{country}/{subtype}"
            for i in range(6):
                rows.append(
                    {
                        "id": f"{doc_type}-{i}",
                        "image_path": f"train/{country}_{subtype}_{i}.jpeg",
                        "label": i % 2,
                        "type": doc_type,
                        "is_digital": i % 3 == 0,
                        "hash": f"dup-{country}-{subtype}" if i < 2 else "",
                    }
                )
    return pd.DataFrame(rows)


def test_dataset_allows_inference_without_type_or_is_digital() -> None:
    df = pd.DataFrame({"id": ["a"], "image_path": ["public_test/a.jpeg"]})
    dataset = FreuidImageDataset(df, root="data", load_image=False)

    item = dataset[0]

    assert item["id"] == "a"
    assert item["image_path"].parts[-2:] == ("public_test", "a.jpeg")
    assert "type" not in item
    assert "is_digital" not in item


def test_random_stratified_split_preserves_both_classes() -> None:
    df = make_metadata()
    split = random_stratified_split(df, valid_size=0.25, seed=123)

    assert set(df.loc[split.train_idx, "label"]) == {0, 1}
    assert set(df.loc[split.valid_idx, "label"]) == {0, 1}


def test_group_kfold_by_type_has_no_type_leakage() -> None:
    df = make_metadata()
    splits = group_kfold_by_type(df, n_splits=4)

    assert len(splits) == 4
    for split in splits:
        assert_no_group_leakage(split.train_idx, split.valid_idx, df["type"])


def test_leave_one_type_out_for_frequent_types() -> None:
    df = make_metadata()
    splits = leave_one_type_out(df, min_count=6)

    assert len(splits) == df["type"].nunique()
    assert all(len(split.valid_idx) == 6 for split in splits)


def test_pseudo_private_two_type_holdout_holds_out_two_complete_types() -> None:
    df = make_metadata()
    split = pseudo_private_two_type_holdout(df, min_count=6, max_splits=1, seed=1)[0]

    heldout_types = set(df.loc[split.valid_idx, "type"])

    assert len(heldout_types) == 2
    assert heldout_types.isdisjoint(set(df.loc[split.train_idx, "type"]))


def test_country_and_subtype_holdouts_parse_type() -> None:
    df = make_metadata()
    c_split = country_holdout(df, country="A")
    s_split = subtype_holdout(df, subtype="DL")

    assert set(df.loc[c_split.valid_idx, "type"].map(parse_country)) == {"A"}
    assert set(df.loc[s_split.valid_idx, "type"].map(parse_subtype)) == {"DL"}


def test_duplicate_safe_grouping_hooks_override_primary_group() -> None:
    df = make_metadata()
    groups = build_duplicate_safe_groups(df, primary_group_col="type", duplicate_group_cols=["hash"])

    assert groups.iloc[0] == "hash:dup-A-ID"
    assert groups.iloc[2] == "A/ID"

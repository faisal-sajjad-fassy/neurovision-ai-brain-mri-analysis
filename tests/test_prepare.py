from neurovision.prepare import discover_cases, make_splits


def _touch_case(root, cid, suffixes):
    d = root / cid
    d.mkdir(parents=True)
    for s in suffixes:
        (d / f"{cid}_{s}.nii.gz").write_bytes(b"")


def test_discover_brats2021_and_2023_and_splits(tmp_path):
    for i in range(6):
        _touch_case(tmp_path, f"BraTS2021_{i:05d}", ["t1", "t1ce", "t2", "flair", "seg"])
    for i in range(4):
        _touch_case(tmp_path, f"BraTS-GLI-{i:05d}-000", ["t1n", "t1c", "t2w", "t2f", "seg"])
    _touch_case(tmp_path, "incomplete", ["t1", "seg"])
    cases = discover_cases(tmp_path)
    assert len(cases) == 10
    s = make_splits(cases, 0.2, 0.2, seed=1)
    ids = [c["id"] for k in ("train", "val", "test") for c in s[k]]
    assert len(ids) == len(set(ids)) == 10             # disjoint, complete
    assert s == make_splits(cases, 0.2, 0.2, seed=1)   # deterministic

import numpy as np

from src.preprocessing.splits import inner_splits, outer_splits


def test_groups_never_straddle_train_and_test(toy_dups):
    for r, f, tr, te in outer_splits(toy_dups.y, toy_dups.groups, 5, 2, 42):
        assert not set(toy_dups.groups[tr]) & set(toy_dups.groups[te])
        assert len(set(tr) & set(te)) == 0


def test_outer_splits_partition_every_repeat(toy):
    sp = outer_splits(toy.y, toy.groups, 5, 2, 1)
    for rep in (0, 1):
        test_idx = np.concatenate([te for r, f, tr, te in sp if r == rep])
        assert sorted(test_idx) == list(range(len(toy.y)))


def test_stratification_and_reproducibility(toy):
    a = outer_splits(toy.y, toy.groups, 5, 1, 7)
    b = outer_splits(toy.y, toy.groups, 5, 1, 7)
    c = outer_splits(toy.y, toy.groups, 5, 1, 8)
    assert all((x[3] == y[3]).all() for x, y in zip(a, b))
    assert any(not np.array_equal(x[3], y[3]) for x, y in zip(a, c))
    for _, _, _, te in a:
        assert abs(toy.y[te].mean() - toy.y.mean()) < 0.2


def test_inner_splits_partition_and_respect_groups(toy_dups):
    _, _, tr, _ = outer_splits(toy_dups.y, toy_dups.groups, 5, 1, 0)[0]
    y, g = toy_dups.y[tr], toy_dups.groups[tr]
    sp = inner_splits(y, g, 3, 0)
    assert sorted(np.concatenate([va for _, va in sp])) == list(range(len(y)))
    for a, b in sp:
        assert not set(g[a]) & set(g[b])

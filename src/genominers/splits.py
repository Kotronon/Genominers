"""Step 3: leave-one-precursor-out and leave-one-element-out splits.

No copies of the data are made: each function yields (name, train_idx,
test_idx) as integer positions into the reaction table, so it works with
df.iloc[...] and with numpy arrays.

Leave one precursor out (46 folds): the test set holds every reaction that
involves precursor P; the training set holds every reaction without P.
The model therefore never sees P during training, as if P were a new
precursor joining the library.

Note: each reaction involves two precursors, so it is tested twice, once
in the fold of each of its precursors. Pooled metrics count it twice;
per-fold metrics do not have this issue.

Leave one element out (stricter): the test set holds every reaction in
which either precursor contains element E (e.g. all three Fe precursors);
training uses only reactions without E.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

Split = tuple[str, np.ndarray, np.ndarray]


def leave_one_precursor_out(df: pd.DataFrame) -> Iterator[Split]:
    a, b = df["precursor_a"].to_numpy(), df["precursor_b"].to_numpy()
    for p in sorted(set(a) | set(b)):
        in_test = (a == p) | (b == p)
        yield p, np.flatnonzero(~in_test), np.flatnonzero(in_test)


def leave_one_element_out(df: pd.DataFrame, precursors: pd.DataFrame) -> Iterator[Split]:
    """precursors: table from features.load_precursor_table() (column 'elements')."""
    elements = {f: set(e.split()) for f, e in precursors["elements"].items()}
    ea = [elements[f] for f in df["precursor_a"]]
    eb = [elements[f] for f in df["precursor_b"]]
    for el in sorted(set().union(*elements.values())):
        in_test = np.array([el in x or el in y for x, y in zip(ea, eb)])
        yield el, np.flatnonzero(~in_test), np.flatnonzero(in_test)

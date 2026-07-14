"""Faithful implementation of the Squeezer clustering algorithm.

Reference
---------
Zengyou He, Xiaofei Xu, and Shengchun Deng,
"Squeezer: An Efficient Algorithm for Clustering Categorical Data",
Journal of Computer Science and Technology, volume 17, pages 611-624,
2002. DOI: 10.1007/BF02948829.

This module implements the algorithm presented in Figures 1-4 and
Definitions 1-6 of the paper. It intentionally preserves the following
properties of the original algorithm:

* tuples are processed exactly once and in input order;
* the first tuple creates the first cluster;
* every cluster stores its tuple identifiers and a per-attribute summary;
* tuple-cluster similarity is the sum of per-attribute support ratios;
* a tuple joins a cluster attaining the maximum similarity when that
  similarity is greater than or equal to the threshold;
* otherwise, the tuple creates a new cluster.

The implementation accepts pandas DataFrames and Series, NumPy arrays,
and ordinary Python iterables. The paper does not define a numeric cutoff
for an "extremely small" cluster. Consequently, the core algorithm does
not remove clusters implicitly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from math import isfinite
from numbers import Real
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

CategoricalValue: TypeAlias = Hashable
TupleIdentifier: TypeAlias = Hashable
CategoricalTuple: TypeAlias = tuple[CategoricalValue, ...]
PythonData: TypeAlias = Iterable[Sequence[CategoricalValue]]
ArrayData: TypeAlias = NDArray[Any]
DataInput: TypeAlias = pd.DataFrame | pd.Series | ArrayData | PythonData
RowInput: TypeAlias = (
    pd.Series | NDArray[Any] | Sequence[CategoricalValue]
)


@dataclass(slots=True)
class ClusterStructure:
    """Represent the paper's ``CS = {Cluster, Summary}`` structure.

    ``members`` corresponds to ``Cluster`` and stores tuple identifiers.
    ``summary[i]`` corresponds to ``VS_i`` and maps each categorical value
    observed for attribute ``A_i`` to its support in this cluster.
    """

    members: list[TupleIdentifier]
    summary: list[Counter[CategoricalValue]]

    @property
    def size(self) -> int:
        """Return the number of tuples in the cluster."""

        return len(self.members)


class Squeezer:
    """Cluster categorical tuples using the original Squeezer algorithm.

    Parameters
    ----------
    threshold:
        Similarity threshold ``s`` from the paper. For a dataset with
        ``m`` attributes, valid values are in the closed interval
        ``[0, m]``. The similarity itself is also on this scale, rather
        than normalized to ``[0, 1]``.

    Notes
    -----
    A pandas DataFrame is interpreted as ``n`` tuples by ``m`` categorical
    attributes. Its index is used as tuple identifiers unless ``tuple_ids``
    is provided explicitly. A pandas Series represents one categorical
    attribute. A NumPy input must be a two-dimensional array.

    The paper does not specify how ties between clusters are resolved.
    This implementation keeps the first cluster encountered during the
    scan of existing cluster structures. This deterministic convention
    does not change the paper's similarity or update rules.

    Missing values are not treated specially because the paper does not
    define missing-value semantics. Callers should replace missing values
    with a stable categorical marker when consistent matching is required.
    """

    OUTLIER_LABEL = -1

    def __init__(self, threshold: float) -> None:
        self.threshold = self._validate_numeric_threshold(threshold)
        self.clusters_: list[ClusterStructure] = []
        self.tuple_ids_: list[TupleIdentifier] = []
        self.n_features_in_: int | None = None
        self.feature_names_in_: tuple[Hashable, ...] | None = None
        self._labels: list[int] = []
        self._known_tuple_ids: set[TupleIdentifier] = set()

    @property
    def labels_(self) -> NDArray[np.int64]:
        """Return fitted cluster labels as a NumPy array."""

        return np.asarray(self._labels, dtype=np.int64)

    @property
    def n_clusters_(self) -> int:
        """Return the number of clusters currently maintained."""

        return len(self.clusters_)

    def fit(
        self,
        data: DataInput,
        tuple_ids: Iterable[TupleIdentifier] | None = None,
    ) -> Squeezer:
        """Cluster all tuples in one pass and in their original order.

        Parameters
        ----------
        data:
            A pandas DataFrame, pandas Series, two-dimensional NumPy array,
            or iterable of categorical rows. Every row must have the same
            number of attributes, and every value must be hashable.
        tuple_ids:
            Optional iterable of unique tuple identifiers. For a DataFrame,
            the index is used by default. For other inputs, zero-based
            integer identifiers are assigned in processing order.

        Returns
        -------
        Squeezer
            The fitted instance.
        """

        self._reset()
        self.partial_fit(data, tuple_ids)

        if not self._labels:
            raise ValueError("data must contain at least one tuple")

        return self

    def fit_predict(
        self,
        data: DataInput,
        tuple_ids: Iterable[TupleIdentifier] | None = None,
    ) -> NDArray[np.int64]:
        """Fit the algorithm and return NumPy cluster labels."""

        self.fit(data, tuple_ids)
        return self.labels_

    def partial_fit(
        self,
        data: DataInput,
        tuple_ids: Iterable[TupleIdentifier] | None = None,
    ) -> Squeezer:
        """Process additional tuples without revisiting previous tuples.

        Repeated calls are equivalent to processing the concatenated data
        once, provided that tuple order and attribute order are unchanged.
        """

        rows, resolved_tuple_ids = self._prepare_input(data, tuple_ids)

        if resolved_tuple_ids is None:
            for row_object in rows:
                tuple_id = len(self.tuple_ids_)
                self._append_tuple(tuple_id, row_object)
            return self

        sentinel = object()
        paired_items = zip_longest(
            rows,
            resolved_tuple_ids,
            fillvalue=sentinel,
        )

        for row_object, tuple_id in paired_items:
            if row_object is sentinel:
                raise ValueError("tuple_ids contains more items than data")
            if tuple_id is sentinel:
                raise ValueError("tuple_ids contains fewer items than data")

            self._append_tuple(tuple_id, row_object)

        return self

    def similarity(
        self,
        row: RowInput,
        cluster_index: int,
    ) -> float:
        """Compute ``Sim(C, t)`` from Definition 6 of the paper."""

        if not self.clusters_:
            raise RuntimeError("the model does not contain any clusters")
        if not 0 <= cluster_index < len(self.clusters_):
            raise IndexError("cluster_index is out of range")

        categorical_tuple = self._validate_row(row)
        cluster = self.clusters_[cluster_index]
        return self._similarity_to_cluster(categorical_tuple, cluster)

    def labels_as_series(self, name: str = "cluster") -> pd.Series:
        """Return labels as a pandas Series indexed by tuple identifiers."""

        if not self._labels:
            raise RuntimeError("the model has not been fitted")

        return pd.Series(
            self.labels_,
            index=pd.Index(self.tuple_ids_),
            name=name,
            dtype="int64",
        )

    def labels_with_outliers(
        self,
        maximum_cluster_size: int,
    ) -> NDArray[np.int64]:
        """Mark tuples from explicitly small clusters as outliers.

        The paper's ``handleOutliers`` step says to discard "extremely
        small" clusters but supplies no numeric criterion. This method
        requires that missing criterion from the caller. Clusters whose
        size is less than or equal to ``maximum_cluster_size`` receive
        ``OUTLIER_LABEL``; all other labels are unchanged.
        """

        if isinstance(maximum_cluster_size, bool) or not isinstance(
            maximum_cluster_size, int
        ):
            raise TypeError("maximum_cluster_size must be an integer")
        if maximum_cluster_size < 0:
            raise ValueError("maximum_cluster_size must be non-negative")

        outlier_clusters = {
            index
            for index, cluster in enumerate(self.clusters_)
            if cluster.size <= maximum_cluster_size
        }

        labels = [
            self.OUTLIER_LABEL if label in outlier_clusters else label
            for label in self._labels
        ]
        return np.asarray(labels, dtype=np.int64)

    def cluster_members(self) -> list[list[TupleIdentifier]]:
        """Return copies of tuple identifiers grouped by cluster."""

        return [cluster.members.copy() for cluster in self.clusters_]

    def _prepare_input(
        self,
        data: DataInput,
        tuple_ids: Iterable[TupleIdentifier] | None,
    ) -> tuple[Iterable[RowInput], Iterable[TupleIdentifier] | None]:
        """Adapt pandas, NumPy, and Python inputs to the tuple stream."""

        if isinstance(data, pd.DataFrame):
            self._validate_dataframe_columns(data)
            rows = data.itertuples(index=False, name=None)
            identifiers = data.index if tuple_ids is None else tuple_ids
            return rows, identifiers

        if isinstance(data, pd.Series):
            self._validate_series_name(data)
            rows = ((value,) for value in data.array)
            identifiers = data.index if tuple_ids is None else tuple_ids
            return rows, identifiers

        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("a NumPy input must be two-dimensional")
            return data, tuple_ids

        if isinstance(data, (str, bytes)) or not isinstance(data, Iterable):
            raise TypeError(
                "data must be a pandas object, NumPy array, or row iterable"
            )

        return data, tuple_ids

    def _validate_dataframe_columns(self, data: pd.DataFrame) -> None:
        """Keep DataFrame attribute identity and order consistent."""

        columns = tuple(data.columns.tolist())

        if not columns:
            raise ValueError("data must contain at least one attribute")

        if self.feature_names_in_ is None:
            self.feature_names_in_ = columns
            return

        if columns != self.feature_names_in_:
            raise ValueError(
                "DataFrame columns must match their original names and order"
            )

    def _validate_series_name(self, data: pd.Series) -> None:
        """Store the optional name of a one-attribute pandas input."""

        column_name: Hashable = (
            data.name if data.name is not None else 0
        )
        columns = (column_name,)

        if self.feature_names_in_ is None:
            self.feature_names_in_ = columns
            return

        if columns != self.feature_names_in_:
            raise ValueError(
                "Series name must match the original categorical attribute"
            )

    def _append_tuple(
        self,
        tuple_id: TupleIdentifier,
        row_object: RowInput | object,
    ) -> None:
        """Validate, process, and record one tuple from the stream."""

        row = self._validate_row(row_object)
        self._validate_tuple_id(tuple_id)
        label = self._process_tuple(tuple_id, row)

        self.tuple_ids_.append(tuple_id)
        self._labels.append(label)
        self._known_tuple_ids.add(tuple_id)

    def _process_tuple(
        self,
        tuple_id: TupleIdentifier,
        row: CategoricalTuple,
    ) -> int:
        """Apply Steps 3-13 of Figure 1 to one tuple."""

        if not self.clusters_:
            return self._add_new_cluster_structure(tuple_id, row)

        best_cluster_index = 0
        best_similarity = self._similarity_to_cluster(
            row,
            self.clusters_[0],
        )

        for cluster_index in range(1, len(self.clusters_)):
            current_similarity = self._similarity_to_cluster(
                row,
                self.clusters_[cluster_index],
            )

            # A strict comparison preserves the first maximum in a tie.
            if current_similarity > best_similarity:
                best_similarity = current_similarity
                best_cluster_index = cluster_index

        if best_similarity >= self.threshold:
            self._add_tuple_to_cluster(
                tuple_id,
                row,
                best_cluster_index,
            )
            return best_cluster_index

        return self._add_new_cluster_structure(tuple_id, row)

    def _add_new_cluster_structure(
        self,
        tuple_id: TupleIdentifier,
        row: CategoricalTuple,
    ) -> int:
        """Implement ``addNewClusterStructure`` from Figure 2."""

        cluster = ClusterStructure(
            members=[tuple_id],
            summary=[Counter({value: 1}) for value in row],
        )
        self.clusters_.append(cluster)
        return len(self.clusters_) - 1

    def _add_tuple_to_cluster(
        self,
        tuple_id: TupleIdentifier,
        row: CategoricalTuple,
        cluster_index: int,
    ) -> None:
        """Implement ``addTupleToCluster`` from Figure 3."""

        cluster = self.clusters_[cluster_index]
        cluster.members.append(tuple_id)

        for attribute_index, value in enumerate(row):
            cluster.summary[attribute_index][value] += 1

    @staticmethod
    def _similarity_to_cluster(
        row: CategoricalTuple,
        cluster: ClusterStructure,
    ) -> float:
        """Implement ``simComputation`` from Figure 4."""

        cluster_size = cluster.size
        similarity = 0.0

        for attribute_index, value in enumerate(row):
            support = cluster.summary[attribute_index].get(value, 0)
            similarity += support / cluster_size

        return similarity

    def _validate_row(
        self,
        row: RowInput | object,
    ) -> CategoricalTuple:
        """Validate one categorical tuple without changing its values."""

        if isinstance(row, pd.Series):
            values = row.tolist()
        elif isinstance(row, np.ndarray):
            if row.ndim != 1:
                raise ValueError("each NumPy row must be one-dimensional")
            values = row.tolist()
        elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
            values = list(row)
        else:
            raise TypeError(
                "each row must be a one-dimensional categorical sequence"
            )

        categorical_tuple = tuple(values)

        if not categorical_tuple:
            raise ValueError("tuples must contain at least one attribute")

        for value in categorical_tuple:
            try:
                hash(value)
            except TypeError as error:
                raise TypeError(
                    "every categorical value must be hashable"
                ) from error

        if self.n_features_in_ is None:
            self.n_features_in_ = len(categorical_tuple)
            self._validate_threshold_for_feature_count()
        elif len(categorical_tuple) != self.n_features_in_:
            raise ValueError(
                "all tuples must contain the same number of attributes"
            )

        return categorical_tuple

    def _validate_tuple_id(self, tuple_id: object) -> None:
        """Enforce the paper's unique and hashable TID requirement."""

        try:
            hash(tuple_id)
        except TypeError as error:
            raise TypeError("every tuple identifier must be hashable") from error

        if tuple_id in self._known_tuple_ids:
            raise ValueError(f"duplicate tuple identifier: {tuple_id!r}")

    def _validate_threshold_for_feature_count(self) -> None:
        """Validate the paper's natural similarity range ``[0, m]``."""

        if self.n_features_in_ is None:
            return

        if self.threshold > self.n_features_in_:
            raise ValueError(
                "threshold must not exceed the number of attributes"
            )

    @staticmethod
    def _validate_numeric_threshold(threshold: float) -> float:
        """Validate the threshold before the feature count is known."""

        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise TypeError("threshold must be a real number")

        numeric_threshold = float(threshold)

        if not isfinite(numeric_threshold):
            raise ValueError("threshold must be finite")
        if numeric_threshold < 0.0:
            raise ValueError("threshold must be non-negative")

        return numeric_threshold

    def _reset(self) -> None:
        """Remove all fitted state before a new full pass."""

        self.clusters_.clear()
        self.tuple_ids_.clear()
        self._labels.clear()
        self._known_tuple_ids.clear()
        self.n_features_in_ = None
        self.feature_names_in_ = None
import numpy as np
from collections import Counter

from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Находит все допустимые пороги и значения критерия Джини.

    Возвращает:
        thresholds   — пороги между соседними различными значениями;
        ginis        — значения Q для этих порогов;
        threshold_best — порог с максимальным Q;
        gini_best      — максимальное значение Q.

    При равных значениях Q выбирается наименьший порог.
    """
    x = np.asarray(feature_vector, dtype=float).ravel()
    y = np.asarray(target_vector).ravel()

    if x.size != y.size:
        raise ValueError("feature_vector и target_vector должны иметь одинаковую длину")
    if x.size < 2:
        return np.array([]), np.array([]), None, None
    if not np.all(np.isfinite(x)):
        raise ValueError("feature_vector не должен содержать NaN или inf")

    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]

    # Разрезы ставятся только между различными соседними значениями.
    boundaries = np.flatnonzero(x_sorted[:-1] < x_sorted[1:])
    if boundaries.size == 0:
        return np.array([]), np.array([]), None, None

    thresholds = x_sorted[boundaries] + (
        x_sorted[boundaries + 1] - x_sorted[boundaries]
    ) / 2.0

    classes, encoded = np.unique(y_sorted, return_inverse=True)
    n_classes = len(classes)
    total_counts = np.bincount(encoded, minlength=n_classes).astype(float)

    # Число объектов каждого класса слева от каждого возможного порога.
    cumulative = np.zeros((boundaries.size, n_classes), dtype=float)
    all_cumulative = np.cumsum(
        np.eye(n_classes, dtype=float)[encoded], axis=0
    )
    cumulative[:] = all_cumulative[boundaries]

    left_n = boundaries.astype(float) + 1.0
    right_n = x.size - left_n
    right_counts = total_counts[None, :] - cumulative

    left_gini = 1.0 - np.sum((cumulative / left_n[:, None]) ** 2, axis=1)
    right_gini = 1.0 - np.sum((right_counts / right_n[:, None]) ** 2, axis=1)

    ginis = -(left_n / x.size * left_gini + right_n / x.size * right_gini)

    best_index = int(np.argmax(ginis))  # thresholds уже отсортированы
    return thresholds, ginis, float(thresholds[best_index]), float(ginis[best_index])


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Жадное бинарное решающее дерево с вещественными и категориальными признаками."""

    def __init__(
        self,
        feature_types,
        max_depth=None,
        min_samples_split=None,
        min_samples_leaf=None,
    ):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _validate_parameters(self):
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth должен быть неотрицательным или None")
        if self.min_samples_split is not None and self.min_samples_split < 2:
            raise ValueError("min_samples_split должен быть не меньше 2")
        if self.min_samples_leaf is not None and self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf должен быть не меньше 1")

    @staticmethod
    def _majority_class(y):
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).ravel()

        if X.ndim != 2:
            raise ValueError("X должен быть двумерной матрицей")
        if len(X) != len(y):
            raise ValueError("Количество объектов в X и y не совпадает")
        if len(y) == 0:
            raise ValueError("Нельзя обучить дерево на пустой выборке")
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("Для каждого столбца X должен быть указан тип признака")
        if any(t not in ("real", "categorical") for t in self.feature_types):
            raise ValueError("Тип признака должен быть 'real' или 'categorical'")

        self._validate_parameters()
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        # Класс большинства сохраняется в каждом узле — это также запасной ответ.
        node["class"] = self._majority_class(sub_y)

        pure = np.all(sub_y == sub_y[0])
        too_deep = self.max_depth is not None and depth >= self.max_depth
        too_small = (
            self.min_samples_split is not None
            and len(sub_y) < self.min_samples_split
        )
        if pure or too_deep or too_small:
            node["type"] = "terminal"
            return

        min_leaf = self.min_samples_leaf if self.min_samples_leaf is not None else 1
        best_quality = -np.inf
        best_feature = None
        best_threshold = None
        best_categories = None
        best_mask = None

        for feature, kind in enumerate(self.feature_types):
            values = sub_X[:, feature]

            if kind == "real":
                encoded_values = np.asarray(values, dtype=float)
                category_order = None
            else:
                # Упорядочиваем категории по доле объектов положительного класса.
                cats, inverse = np.unique(values, return_inverse=True)
                if len(cats) < 2:
                    continue

                positive = (sub_y == 1).astype(float)
                sums = np.bincount(inverse, weights=positive, minlength=len(cats))
                counts = np.bincount(inverse, minlength=len(cats))
                rates = sums / counts
                order = np.argsort(rates, kind="mergesort")
                category_order = cats[order]
                rank_by_category = {category: rank for rank, category in enumerate(category_order)}
                encoded_values = np.array([rank_by_category[v] for v in values], dtype=float)

            thresholds, qualities, _, _ = find_best_split(encoded_values, sub_y)
            if thresholds.size == 0:
                continue

            # Выбираем лучший допустимый порог с учётом min_samples_leaf.
            sorted_values = np.sort(encoded_values, kind="mergesort")
            left_sizes = np.searchsorted(sorted_values, thresholds, side="left")
            # Для порога между уникальными значениями side='right' даёт число слева.
            left_sizes = np.searchsorted(sorted_values, thresholds, side="right")
            valid = (left_sizes >= min_leaf) & ((len(sub_y) - left_sizes) >= min_leaf)
            if not np.any(valid):
                continue

            valid_indices = np.flatnonzero(valid)
            local_best = valid_indices[np.argmax(qualities[valid])]
            quality = qualities[local_best]
            threshold = thresholds[local_best]

            if quality > best_quality:
                mask = encoded_values < threshold
                if kind == "categorical":
                    left_categories = category_order[
                        np.arange(len(category_order)) < threshold
                    ]
                    best_categories = left_categories.tolist()
                else:
                    best_categories = None

                best_quality = quality
                best_feature = feature
                best_threshold = float(threshold)
                best_mask = mask

        if best_feature is None or best_mask is None:
            node["type"] = "terminal"
            return

        node["type"] = "nonterminal"
        node["feature_split"] = best_feature
        if self.feature_types[best_feature] == "real":
            node["threshold"] = best_threshold
        else:
            node["categories_split"] = best_categories

        node["left_child"] = {}
        node["right_child"] = {}
        self._fit_node(sub_X[best_mask], sub_y[best_mask], node["left_child"], depth + 1)
        right_mask = ~best_mask
        self._fit_node(sub_X[right_mask], sub_y[right_mask], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X имеет неподходящую размерность")
        return np.asarray([self._predict_node(row, self._tree) for row in X])

    def get_depth(self):
        def depth_of(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(
                depth_of(node["left_child"]),
                depth_of(node["right_child"]),
            )
        return depth_of(self._tree)

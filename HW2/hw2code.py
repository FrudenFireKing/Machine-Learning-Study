import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    values = np.asarray(feature_vector, dtype=np.float64)
    labels = np.asarray(target_vector, dtype=np.float64)

    distinct_values, group_ids = np.unique(values, return_inverse=True)
    group_totals = np.bincount(group_ids)
    group_ones = np.bincount(group_ids, weights=labels)

    # допустимые пороги
    midpoints = (distinct_values[:-1] + distinct_values[1:]) / 2.0
    if midpoints.size == 0:
        return np.array([]), np.array([]), None, None

    is_repeated = group_totals[1:] >= 2
    thresholds = np.insert(midpoints, np.flatnonzero(is_repeated) + 1, distinct_values[1:][is_repeated])

    # левое поддерево
    n_objects = values.shape[0]
    n_ones_total = float(group_ones.sum())

    left_sizes = np.cumsum(group_totals)[:-1].astype(np.float64)
    left_ones = np.cumsum(group_ones)[:-1]

    # критерий Джини
    share_left = left_ones / left_sizes
    share_right = (n_ones_total - left_ones) / (n_objects - left_sizes)
    impurity_left = 2.0 * share_left * (1.0 - share_left)
    impurity_right = 2.0 * share_right * (1.0 - share_right)

    weighted_impurity = (left_sizes * impurity_left + (n_objects - left_sizes) * impurity_right) / n_objects
    midpoint_ginis = -weighted_impurity
    ginis = np.insert(midpoint_ginis, np.flatnonzero(is_repeated) + 1, midpoint_ginis[is_repeated])

    best_position = int(np.flatnonzero(ginis >= ginis.max() - 1e-12)[0])
    threshold_best = float(thresholds[best_position])
    gini_best = float(ginis[best_position])

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf
    
    def get_params(self, deep=True):
            return {
            "feature_types": self._feature_types,
            "max_depth": self._max_depth,
            "min_samples_split": self._min_samples_split,
            "min_samples_leaf": self._min_samples_leaf,
        }
    
    def set_params(self, **params):
        known = {"feature_types", "max_depth", "min_samples_split", "min_samples_leaf"}
        for key, value in params.items():
            if key not in known:
                raise ValueError(f"Unknown parameter: {key}")
            setattr(self, "_" + key, value)
        return self
    
    def _make_terminal(self, sub_y, node):
        # значения листа наиболее часто встречающийся класс
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return
        
        if self._max_depth is not None and depth >= self._max_depth:
            self._make_terminal(sub_y, node)
            return
        if self._min_samples_split is not None and sub_y.shape[0] < self._min_samples_split:
            self._make_terminal(sub_y, node)
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]], dtype=np.float64)
            else:
                raise ValueError

            # у константного признака порогов нет — пропускаем его
            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue
            
            if gini is None:
                continue
            
            candidate_split = feature_vector < threshold
            
            if self._min_samples_leaf is not None:
                n_left = int(candidate_split.sum())
                if (n_left < self._min_samples_leaf or sub_y.shape[0] - n_left < self._min_samples_leaf):
                    continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0], filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])

        if x[feature] in node["categories_split"]:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        self._tree = {}
        self.classes_ = np.unique(np.asarray(y))
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

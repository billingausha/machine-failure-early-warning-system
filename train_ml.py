import csv
import random
import json
import math

DATA_FILE = "ai4i2020.csv"
MODEL_FILE = "machine_ml_model.json"

# AI4I dataset features
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"

random.seed(42)


# -----------------------------
# Load dataset
# -----------------------------
X = []
y = []

with open(DATA_FILE, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    for row in reader:
        try:
            values = [float(row[col]) for col in FEATURES]
            target = int(row[TARGET])

            X.append(values)
            y.append(target)

        except (ValueError, KeyError):
            continue


print("================================")
print("DATA LOADED")
print("================================")
print("Total records:", len(X))
print("Failure records:", sum(y))
print("Normal records:", len(y) - sum(y))


# -----------------------------
# Train/Test split
# -----------------------------
data = list(zip(X, y))
random.shuffle(data)

split = int(len(data) * 0.80)

train_data = data[:split]
test_data = data[split:]

print()
print("Training records:", len(train_data))
print("Testing records:", len(test_data))


# -----------------------------
# Gini impurity
# -----------------------------
def gini(labels):
    if not labels:
        return 0

    p = sum(labels) / len(labels)

    return 2 * p * (1 - p)


# -----------------------------
# Best split
# -----------------------------
def find_best_split(rows, feature_indexes):

    best_gain = 0
    best_feature = None
    best_threshold = None

    parent_labels = [row[1] for row in rows]
    parent_gini = gini(parent_labels)

    if parent_gini == 0:
        return None, None

    for feature_index in feature_indexes:

        values = [row[0][feature_index] for row in rows]

        minimum = min(values)
        maximum = max(values)

        if minimum == maximum:
            continue

        # Random candidate thresholds
        candidates = []

        for _ in range(10):
            threshold = random.uniform(minimum, maximum)
            candidates.append(threshold)

        for threshold in candidates:

            left = []
            right = []

            for row in rows:
                if row[0][feature_index] <= threshold:
                    left.append(row)
                else:
                    right.append(row)

            if not left or not right:
                continue

            left_labels = [r[1] for r in left]
            right_labels = [r[1] for r in right]

            weighted_gini = (
                len(left) / len(rows) * gini(left_labels)
                + len(right) / len(rows) * gini(right_labels)
            )

            gain = parent_gini - weighted_gini

            if gain > best_gain:
                best_gain = gain
                best_feature = feature_index
                best_threshold = threshold

    return best_feature, best_threshold


# -----------------------------
# Build decision tree
# -----------------------------
def build_tree(rows, depth=0, max_depth=8):

    labels = [row[1] for row in rows]

    # Stop conditions
    if not rows:
        return {"leaf": 0}

    if all(label == labels[0] for label in labels):
        return {"leaf": labels[0]}

    if depth >= max_depth or len(rows) < 10:
        probability = sum(labels) / len(labels)

        return {
            "leaf": 1 if probability >= 0.5 else 0,
            "probability": probability
        }

    # Random feature selection
    feature_count = len(FEATURES)

    number_to_select = max(
        1,
        int(math.sqrt(feature_count))
    )

    feature_indexes = random.sample(
        range(feature_count),
        number_to_select
    )

    feature_index, threshold = find_best_split(
        rows,
        feature_indexes
    )

    if feature_index is None:
        probability = sum(labels) / len(labels)

        return {
            "leaf": 1 if probability >= 0.5 else 0,
            "probability": probability
        }

    left = []
    right = []

    for row in rows:

        if row[0][feature_index] <= threshold:
            left.append(row)
        else:
            right.append(row)

    if not left or not right:
        probability = sum(labels) / len(labels)

        return {
            "leaf": 1 if probability >= 0.5 else 0,
            "probability": probability
        }

    return {
        "feature": feature_index,
        "threshold": threshold,
        "left": build_tree(left, depth + 1, max_depth),
        "right": build_tree(right, depth + 1, max_depth)
    }


# -----------------------------
# Predict one tree
# -----------------------------
def predict_tree(tree, values):

    if "leaf" in tree:
        return tree.get("probability", tree["leaf"])

    feature = tree["feature"]
    threshold = tree["threshold"]

    if values[feature] <= threshold:
        return predict_tree(tree["left"], values)

    return predict_tree(tree["right"], values)


# -----------------------------
# Train Random Forest
# -----------------------------
def train_forest(train_rows, number_of_trees=15):

    forest = []

    print()
    print("================================")
    print("TRAINING RANDOM FOREST")
    print("================================")

    for i in range(number_of_trees):

        # Bootstrap sample
        sample_size = min(3000, len(train_rows))

        sample = [
            random.choice(train_rows)
            for _ in range(sample_size)
        ]

        tree = build_tree(
            sample,
            depth=0,
            max_depth=8
        )

        forest.append(tree)

        print(
            "Tree",
            i + 1,
            "of",
            number_of_trees,
            "completed"
        )

    return forest


forest = train_forest(
    train_data,
    number_of_trees=15
)


# -----------------------------
# Forest prediction
# -----------------------------
def predict_forest(forest, values):

    predictions = []

    for tree in forest:
        predictions.append(
            predict_tree(tree, values)
        )

    return sum(predictions) / len(predictions)


# -----------------------------
# Evaluate model
# -----------------------------
correct = 0

for values, actual in test_data:

    probability = predict_forest(
        forest,
        values
    )

    predicted = 1 if probability >= 0.5 else 0

    if predicted == actual:
        correct += 1


accuracy = correct / len(test_data)

print()
print("================================")
print("MODEL EVALUATION")
print("================================")
print("Accuracy:", round(accuracy * 100, 2), "%")


# -----------------------------
# Save model
# -----------------------------
model = {
    "algorithm": "Random Forest",
    "features": FEATURES,
    "number_of_trees": len(forest),
    "trees": forest
}

with open(
    MODEL_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        model,
        f
    )


print()
print("================================")
print("ML TRAINING COMPLETED")
print("================================")
print("Algorithm: Random Forest")
print("Model file:", MODEL_FILE)
print("Accuracy:", round(accuracy * 100, 2), "%")
import joblib
import numpy as np
import pandas as pd
from .config import MODEL_PATH

class ModelNotReady(RuntimeError):
    pass

class ChurnPredictor:
    def __init__(self, path=MODEL_PATH):
        self.path = path
        self.pipeline = None

    def load(self):
        if not self.path.exists():
            raise ModelNotReady("Trained model artifact is unavailable. Configure MODEL_PATH and provide the saved pipeline.")
        self.pipeline = joblib.load(self.path)
        return self

    def predict_frame(self, frame):
        if self.pipeline is None:
            self.load()
        expected = list(getattr(self.pipeline, "feature_names_in_", []))
        if expected:
            missing = [c for c in expected if c not in frame.columns]
            if missing:
                raise ValueError(f"Missing required feature columns: {missing}")
            frame = frame[expected]
        predictions = self.pipeline.predict(frame)
        probabilities = None
        if hasattr(self.pipeline, "predict_proba"):
            raw = self.pipeline.predict_proba(frame)
            classes = list(self.pipeline.classes_)
            pos = classes.index("Yes") if "Yes" in classes else 1
            probabilities = raw[:, pos]
        return predictions, probabilities

    def explain_probability(self, customer, background, *, background_size=16, permutations=16, random_state=42):
        """Approximate per-feature Shapley contributions for the churn probability.

        Uses sampled historical rows as a reference population and permutation
        paths through the saved model. Contributions sum to the difference
        between the customer's probability and the sampled baseline average.
        This is model attribution, not a causal effect.
        """
        if self.pipeline is None:
            self.load()
        expected = list(getattr(self.pipeline, "feature_names_in_", []))
        if not expected:
            raise ValueError("The saved pipeline does not expose its input feature names.")

        customer = customer.loc[:, expected].reset_index(drop=True)
        reference = background.loc[:, expected].dropna().copy()
        if reference.empty:
            raise ValueError("No complete historical reference rows are available.")
        reference = reference.sample(
            n=min(background_size, len(reference)),
            random_state=random_state,
        ).reset_index(drop=True)

        feature_count = len(expected)
        reference_count = len(reference)
        rng = np.random.default_rng(random_state)
        paths = []
        path_features = []
        customer_values = customer.iloc[0]

        for _, baseline in reference.iterrows():
            for _ in range(permutations):
                order = rng.permutation(feature_count)
                current = baseline.copy()
                paths.append(current.to_dict())
                path_features.append(-1)
                for feature_index in order:
                    feature = expected[feature_index]
                    current[feature] = customer_values[feature]
                    paths.append(current.to_dict())
                    path_features.append(feature_index)

        probabilities = self.pipeline.predict_proba(pd.DataFrame(paths, columns=expected))
        classes = list(self.pipeline.classes_)
        positive_index = classes.index("Yes") if "Yes" in classes else 1
        scores = probabilities[:, positive_index].reshape(reference_count, permutations, feature_count + 1)
        steps = np.diff(scores, axis=2)

        attribution = np.zeros(feature_count, dtype=float)
        step_scores = steps.reshape(-1, feature_count)
        for path_index in range(reference_count * permutations):
            for step_index in range(feature_count):
                feature_index = path_features[path_index * (feature_count + 1) + step_index + 1]
                attribution[feature_index] += step_scores[path_index, step_index]
        attribution /= reference_count * permutations

        baseline_probability = float(scores[:, :, 0].mean())
        customer_probability = float(scores[:, :, -1].mean())
        # Return all source fields; the interface highlights the largest drivers.
        order = np.argsort(np.abs(attribution))[::-1]
        contributions = [
            {
                "feature": expected[i],
                "value": customer_values[expected[i]].item()
                if hasattr(customer_values[expected[i]], "item")
                else customer_values[expected[i]],
                "contribution": float(attribution[i]),
            }
            for i in order
        ]
        return {
            "method": "Approximate Shapley attribution",
            "baseline_probability": baseline_probability,
            "customer_probability": customer_probability,
            "explained_delta": customer_probability - baseline_probability,
            "contributions": contributions,
            "reference_count": reference_count,
            "permutation_count": permutations,
        }

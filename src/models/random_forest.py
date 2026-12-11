"""Random forest model: a non-linear ensemble that captures threshold effects."""

# Treat type hints as text, so newer hint styles work on older Python versions.
from __future__ import annotations

# used to return the importance scores as a labelled Series
import pandas as pd  
# the ready-made random forest model
from sklearn.ensemble import RandomForestClassifier  
# only used as a type hint below
from sklearn.pipeline import Pipeline  
# checks the model has been trained
from sklearn.utils.validation import check_is_fitted  

# BaseModel = shared template for all 3 models; MODEL_STEP = "model" (pipeline step name).
from .base import MODEL_STEP, BaseModel


class RandomForestModel(BaseModel):
    """Random forest with balanced class weights.

    Why a random forest for this problem (see eda.ipynb, Sections 4 and 6):

    * Maintenance depends on thresholds (temperature > 90 °C, |vibration| > 80 mm/s).
      Decision trees split on exactly this kind of "value > cut-off" rule, so the
      forest can learn the thresholds directly.
    * The high readings are kept on purpose (they are the overheating cases), and
      trees are robust to outliers.
    * Averaging many trees reduces the overfitting a single decision tree tends to have.

    Trees do not need scaled inputs, so no scaler is used. Native importance is
    the impurity-based ``feature_importances_``.
    """

    # Model ID: links to models.random_forest in config.yaml, --models, and the saved file name.
    name = "random_forest"

    # Trees only compare bigger/smaller, so scaling changes nothing.
    needs_scaling = False

    
    def build_estimator(self) -> RandomForestClassifier:
        """Create a ``RandomForestClassifier`` with the config defaults and the config seed.

        ``class_weight="balanced"`` is used unless the config sets ``class_weight``
        explicitly, because the target is imbalanced (~80/20). Without it the
        forest would favour the majority class and miss maintenance cases.

        Returns:
            Unfitted ``RandomForestClassifier``.
        """
        # Order matters: later keys win, so config defaults override the balanced
        # fallback, and the seed from config always overrides both.
        params = {"class_weight": "balanced", **self.defaults, "random_state": self.random_state}
        # Build the untrained forest; trainer.py tunes and trains it later.
        return RandomForestClassifier(**params)

    def native_importance(self, fitted_pipeline: Pipeline) -> pd.Series:
        """Return ``feature_importances_`` indexed by feature name, sorted descending.

        Impurity-based importance measures how much each feature reduces impurity
        across all trees. It can favour features with many unique values, so the
        evaluation step also reports permutation importance for comparison.

        Args:
            fitted_pipeline: Fitted pipeline from ``build_pipeline``.

        Returns:
            Series of impurity-based importances (they sum to 1).

        Raises:
            sklearn.exceptions.NotFittedError: If the pipeline has not been fitted.
        """
        # Take the trained forest out of the pipeline (the step named "model").
        estimator = fitted_pipeline.named_steps[MODEL_STEP]

        # Stop with a clear error if the forest has not been trained yet.
        check_is_fitted(estimator)

        # Every step before the estimator (the preprocessor) passes the feature names through.
        feature_names = fitted_pipeline[:-1].get_feature_names_out()

        # Attach each column name to its score, highest first.
        return (
            pd.Series(estimator.feature_importances_, index=feature_names, name="impurity_importance")
            .sort_values(ascending=False)
        )
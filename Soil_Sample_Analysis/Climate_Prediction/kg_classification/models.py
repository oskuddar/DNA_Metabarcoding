"""Production scikit-learn models."""

from sklearn.naive_bayes import BernoulliNB


def make_bernoulli_model(alpha: float = 0.5) -> BernoulliNB:
    """Return the library implementation equivalent to the reference model."""

    # Data preparation already converts abundance to presence/absence.
    return BernoulliNB(alpha=alpha, binarize=None, fit_prior=True)

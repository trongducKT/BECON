"""Type interface for optional MORL-Generalization evaluation."""


class MORLGeneralizationEvaluator:
    """Interface for domain-randomization evaluation."""

    def eval(self, *args, **kwargs):  # pragma: no cover - only used if explicitly enabled
        raise NotImplementedError(
            "Domain-randomization evaluation is not implemented."
        )


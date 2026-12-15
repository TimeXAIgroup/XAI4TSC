"""Explainer ABCs: ``ExplainerBase``, ``GradientExplainer``, and friends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from ._types import DataType, Domain

if TYPE_CHECKING:
    from captum.attr import Attribution


class ExplainerBase(ABC):
    """
    Base class for all XAI explainer methods.

    Subclass one of the mid-level classes (:class:`GradientExplainer`,
    :class:`PerturbationExplainer`, or :class:`SurrogateExplainer`) to add a
    custom explainer, and pass an instance to
    :func:`~xai4tsc.xai.generate_explanation`.

    Example::

        class MyExplainer(GradientExplainer):
            explanation_type = "feature_attribution"

            def _get_captum_attribution(self, model):
                from captum.attr import IntegratedGradients
                return IntegratedGradients(model)

    Use specific classes for explanation types, e.g. ``"feature_attribution"``
    or ``"counterfactual"`` explanations.
    """

    explanation_type: str
    """Type of explanation produced by this explainer."""

    data_applicability: ClassVar[set[DataType]] = {DataType.AGNOSTIC}
    """Data domains this explainer applies to. A set of :class:`~xai4tsc.xai.DataType`
    members — ``{DataType.AGNOSTIC}`` (any input) or ``{DataType.TIME_SERIES}``."""

    explanation_domains: ClassVar[set[Domain]] = {Domain.TIME}
    """Signal domains this explainer *can* produce explanations in. A set of
    :class:`~xai4tsc.xai.Domain` members (capability declaration, mirroring
    :attr:`data_applicability`). Declared on the class, so it can be checked
    before an explainer is instantiated. Only read when
    :attr:`explains_in_data_domain` is ``False``; a domain-changing explainer
    (frequency / time-frequency) overrides both. The domain an instance produces is
    what :meth:`explanation_domain` returns, a member of this set."""

    explains_in_data_domain: ClassVar[bool] = True
    """Whether the relevance comes out in the same domain as the input.

    True for a plain attributor: it assigns relevance to the input features it was
    given, so the explanation is in the **model-native domain** - the time domain
    for a model trained on raw series, the frequency domain for one trained on
    spectra (:attr:`xai4tsc.Explanation.data_domain`). Explainers that deliberately
    change domain set this to ``False`` and name their output in
    :attr:`explanation_domains` instead."""

    accepts_data_domains: ClassVar[set[Domain]] = set()
    """Data domains this explainer can consume; empty means any.

    A domain-changing explainer transforms its input, so it declares the domain it
    can transform *from*. Pointing one at data already in its target domain would
    transform it a second time, which is why that pairing is refused."""

    @abstractmethod
    def explain(
        self,
        model: torch.nn.Module,
        data: np.ndarray,
        device: str | torch.device,
        targets: list | None,
        **kwargs: object,
    ) -> np.ndarray:
        """
        Generate explanations for the samples in *data*.

        Parameters
        ----------
        model :
            The PyTorch model to explain (an :class:`~torch.nn.Module`).
        data :
            Samples to explain, ``(n, C, T)``. Read only: an explainer writes to
            no object and returns its attributions.
        device :
            Compute device (e.g. ``"cpu"`` or ``"cuda"``).
        targets :
            Target class indices to explain, or ``None`` for all classes.
        **kwargs :
            Additional explainer-specific options, supplied per call.
            :func:`~xai4tsc.xai.explain.generate_explanation` takes them as
            ``call_params``; they are recorded on
            :attr:`~xai4tsc.Explanation.explainer_call_params` so the
            re-explaining metrics replay the same call. Options that configure the
            method rather than one call belong in ``__init__`` instead.

        Returns
        -------
        np.ndarray
            Explanation values with the same leading dimensions as ``data``.
        """

    def explanation_domain(self, data_domain: Domain) -> Domain:
        """
        Return the domain this instance's :meth:`explain` output is in.

        Known before the call, so the explanation can be labelled without being
        inspected. A plain attributor explains in the data's own domain; a
        domain-changing explainer in its one declared domain. An explainer
        declaring several :attr:`explanation_domains` overrides this to say which
        one its configuration picks.

        Parameters
        ----------
        data_domain : Domain
            Domain of the data the explainer is given.

        Returns
        -------
        Domain
            Domain of the explanation values.

        Raises
        ------
        TypeError
            If the explainer declares several domains and does not override this.
        """
        if self.explains_in_data_domain:
            return Domain(data_domain)
        if len(self.explanation_domains) != 1:
            raise TypeError(
                f"{type(self).__name__} declares several explanation domains "
                f"{sorted(d.value for d in self.explanation_domains)}; it has to "
                "override explanation_domain() to say which one it produces."
            )
        return next(iter(self.explanation_domains))


class GradientExplainer(ExplainerBase, ABC):
    """
    Base class for gradient-based attribution methods (Captum).

    Provides a shared :meth:`explain` implementation that calls the abstract
    :meth:`_get_captum_attribution` factory method.  Subclasses only need to
    return the appropriate Captum ``Attribution`` object.

    Suitable for: Integrated Gradients, DeepLIFT, Deconvolution,
    Guided Backpropagation, and any other Captum gradient method.

    Subclasses may set ``_attribute_kwargs`` in their ``__init__`` to pass
    extra keyword arguments to Captum's ``attribute()`` call.
    """

    explanation_type = "feature_attribution"
    _attribute_kwargs: ClassVar[dict] = {}
    multiply_by_inputs: bool = False

    @abstractmethod
    def _get_captum_attribution(self, model: torch.nn.Module) -> Attribution:
        """
        Return a Captum ``Attribution`` instance wrapping *model*.

        Parameters
        ----------
        model : nn.Module
            The model to explain.

        Returns
        -------
        captum.attr.Attribution
            A Captum attribution object ready to call ``.attribute()``.
        """

    def explain(
        self,
        model: torch.nn.Module,
        data: np.ndarray,
        device: str | torch.device,
        targets: list | None,
        **kwargs: object,
    ) -> np.ndarray:
        """Compute Captum attributions for the samples in *data*."""
        attribution = self._get_captum_attribution(model)
        data_tensor = torch.tensor(
            data, dtype=torch.float32, device=device
        ).requires_grad_(True)
        return (
            attribution.attribute(data_tensor, target=targets, **self._attribute_kwargs)
            .detach()
            .cpu()
            .numpy()
        )


class PerturbationExplainer(ExplainerBase, ABC):
    """
    Base class for perturbation-based attribution methods.

    Suitable for: Occlusion, RISE, and any method that masks or replaces
    parts of the input to estimate feature importance.
    """

    explanation_type = "feature_attribution"


class SurrogateExplainer(ExplainerBase, ABC):
    """
    Base class for surrogate / proxy model attribution methods.

    Suitable for: LIME, SHAP (KernelSHAP), and any method that fits a
    simpler interpretable model locally around the prediction.

    Currently a placeholder — no concrete implementations yet.
    """

    explanation_type = "feature_attribution"


class WrapperExplainer(ExplainerBase, ABC):
    """
    Base class for explainers that wrap and extend another explainer.

    A wrapper takes a *base* explainer instance and modifies its computation:
    either at the final input-multiplication step (e.g. SIGN for gradient-family
    bases) or by re-invoking it on transformed inputs (e.g. Temporal Saliency
    Rescaling, Time Forward Tunnel). Use :meth:`_run_base` to (re-)invoke the
    wrapped method. Subclasses needing a true in-pass modification (e.g. an LRP
    input-layer rule) may override :meth:`explain` without using
    :meth:`_run_base` at all.

    Parameters
    ----------
    base : ExplainerBase
        The base explainer to wrap.

    Raises
    ------
    TypeError
        If *base* is not an :class:`ExplainerBase` instance.
    """

    def __init__(self, base: ExplainerBase) -> None:
        if not isinstance(base, ExplainerBase):
            raise TypeError(
                f"base must be an ExplainerBase instance, got {type(base).__name__}."
            )
        self._base = base
        # A wrapper reports the same explanation type, data applicability, and
        # domain declarations as the method it extends. Domain-changing wrappers
        # (e.g. Frequency/TimeFrequency) override them *after* calling
        # super().__init__().
        self.explanation_type = self._base.explanation_type
        self.data_applicability = self._base.data_applicability
        self.explanation_domains = self._base.explanation_domains
        self.explains_in_data_domain = self._base.explains_in_data_domain
        self.accepts_data_domains = set(self._base.accepts_data_domains)

    def _run_base(
        self,
        model: torch.nn.Module,
        data: np.ndarray,
        device: str | torch.device,
        targets: list | None,
        **kwargs: object,
    ) -> np.ndarray:
        """
        Run the wrapped base explainer and return its relevance array.

        Parameters
        ----------
        model : nn.Module
            The model to explain.
        data : np.ndarray
            Samples to explain (the wrapper may pass a transformed copy).
        device : str | torch.device
            Compute device.
        targets : list | None
            Target class indices, or ``None`` for all classes.
        **kwargs :
            Per-call options to forward to the base method. A wrapper passes on
            whatever its own :meth:`explain` was given, so one recorded
            ``call_params`` reaches the method that consumes it.

        Returns
        -------
        np.ndarray
            The base method's explanation values.
        """
        return self._base.explain(model, data, device, targets, **kwargs)

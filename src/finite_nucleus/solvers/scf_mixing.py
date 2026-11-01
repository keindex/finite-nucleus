"""Bounded, scaled Type-II Anderson mixing for real SCF field dictionaries.

For x = current / scale and f = (target-current) / scale, the proposal is
    x + B f - (DX + B DF) gamma,
where gamma minimizes ||f - DF gamma||_2 and B contains field-specific
linear rates. A small relative Tikhonov term, history pruning, a step bound,
and a delayed residual-growth rejection protect the extrapolation. This
does not establish convergence of an arbitrary nonlinear SCF map.

The least-squares formulation follows Walker and Ni, SIAM J. Numer. Anal.
49, 1715 (2011), https://doi.org/10.1137/10078356X . Safeguards and dictionary
handling here are original; no third-party implementation is copied.
"""

from collections.abc import Mapping
from numbers import Integral

import numpy as np


def _positive(value, name, *, upper=None, lower=0., inclusive=False):
    if isinstance(value, bool) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    below = value < lower if inclusive else value <= lower
    if not np.isfinite(value) or below or (upper is not None and value > upper):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def _field_value(specification, key, name, *, upper=None):
    if isinstance(specification, Mapping):
        if key in specification:
            value = specification[key]
        elif isinstance(key, tuple) and key and key[0] in specification:
            value = specification[key[0]]
        else:
            raise ValueError(f"Missing {name} for field {key!r}")
    else:
        value = specification
    return _positive(value, name, upper=upper)


class SafeguardedAnderson:
    """Mix a dictionary of real arrays without changing either input.

    ``rates`` and ``scales`` accept positive scalars or dictionaries. Exact
    array keys take priority; a tuple key can fall back to its first entry.
    For RHFB, use keys ``('ph', t, k)`` / ``('pp', t, k)`` and, for example,
    rates ``{'ph': .25, 'pp': .45}``, scales ``{'ph': 100., 'pp': 1.}``.
    Scales have the units of the fields and weight the residual norm; they
    do not multiply the actual linear update. Rates must be in (0, 1].

    ``history`` is the maximum number of secant differences; extrapolation
    begins on call ``start``. ``regularization`` is relative to the square
    of the largest singular value. Ill-conditioned histories lose their
    oldest secants until their condition is below ``max_condition``.
    ``max_step_factor`` bounds the scaled Euclidean norm of a proposal by
    this multiple of the current linear step. By default, excessive
    coefficients cause a linear fallback instead of extrapolation. The
    opt-in ``coefficient_policy='clip_then_restart'`` instead clips a finite
    coefficient vector before applying the same step bound. Two clips within
    four updates restart the secant history, take one half linear step, and
    use two linear cooldown updates before trying Anderson again. This is a
    numerical trust region; it never changes the fixed-point map.

    An accelerated proposal whose next evaluated residual exceeds
    ``growth_limit`` times the previous residual is rejected: the returned
    state is the previous point plus its known linear step, and its bad
    secant is discarded. No additional field evaluation is requested.
    Convergence must still be decided by the caller's unscaled residuals.

    Optionally, ``nondecrease_limit`` enables a numerical recovery policy for
    stubborn maps: after that many consecutive nondecreasing scaled residual
    norms, discard the secant history and take a linear step at
    ``backoff_factor`` times the original rate.  The first strictly shrinking
    residual restores the original rate and starts a fresh secant history.
    This changes only the iteration path, never the fixed-point map.

    ``diagnostics`` describes the last call; ``statistics`` counts methods.
    ``reset()`` discards history and layout. ``iteration`` is an optional
    increasing label; a non-increasing value starts a new sequence.
    Do not reuse a mixer across physical systems without resetting it.
    """

    def __init__(self, rates=.25, scales=1., *, history=6, start=3,
                  regularization=1e-10, max_condition=1e10,
                  max_coefficient_norm=100., max_step_factor=8., growth_limit=1.5,
                  nondecrease_limit=None, backoff_factor=.5,
                  coefficient_policy="fallback"):
        for name, value in (("history", history), ("start", start)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.rates = dict(rates) if isinstance(rates, Mapping) else _positive(rates, "rates", upper=1.)
        self.scales = dict(scales) if isinstance(scales, Mapping) else _positive(scales, "scales")
        self.history, self.start = int(history), int(start)
        self.regularization = _positive(regularization, "regularization", inclusive=True)
        self.max_condition = _positive(max_condition, "max_condition", lower=1.)
        self.max_coefficient_norm = _positive(max_coefficient_norm, "max_coefficient_norm")
        self.max_step_factor = _positive(max_step_factor, "max_step_factor", lower=1., inclusive=True)
        self.growth_limit = _positive(growth_limit, "growth_limit", lower=1.)
        if coefficient_policy not in ("fallback", "clip_then_restart"):
            raise ValueError("coefficient_policy must be 'fallback' or 'clip_then_restart'")
        self.coefficient_policy = coefficient_policy
        if nondecrease_limit is None:
            self.nondecrease_limit = None
            self.backoff_factor = None
        else:
            if (isinstance(nondecrease_limit, bool) or not isinstance(nondecrease_limit, Integral)
                    or nondecrease_limit < 1):
                raise ValueError("nondecrease_limit must be a positive integer or None")
            backoff_factor = _positive(backoff_factor, "backoff_factor", upper=1.)
            if backoff_factor >= 1.:
                raise ValueError("backoff_factor must lie in (0, 1)")
            self.nondecrease_limit = int(nondecrease_limit)
            self.backoff_factor = backoff_factor
        self.reset()

    def reset(self):
        """Discard all state so the next call is a first linear step."""
        self._keys = None
        self._shapes = self._slices = None
        self._scale = self._rate = None
        self._base_rate = None
        self._history = []
        self._last_proposal = None
        self._last_method = None
        self._last_iteration = None
        self._calls = 0
        self._previous_residual_norm = None
        self._nondecrease_streak = 0
        self._backed_off = False
        self._coefficient_clip_calls = []
        self._anderson_cooldown = 0
        self.diagnostics = {}
        self.statistics = {"updates": 0, "anderson": 0, "bounded": 0,
                           "linear": 0, "fallbacks": 0, "rejected": 0,
                           "history_pruned": 0, "external_restarts": 0}
        if self.nondecrease_limit is not None:
            self.statistics |= {"nondecrease_backoffs": 0, "rate_restores": 0}
        if self.coefficient_policy == "clip_then_restart":
            self.statistics |= {"coefficient_clipped": 0,
                                "coefficient_trust_restarts": 0,
                                "coefficient_trust_cooldowns": 0}

    def restart_history(self):
        """Discard secants while retaining the configured mixer and counters.

        This is for an explicitly requested numerical restart by an outer
        solver.  It keeps the field layout and the cumulative diagnostics,
        but makes the next ``update`` begin the ordinary Anderson warmup
        again.  A reduced-rate nondecrease segment is also ended, so the
        configured original rates are restored.
        """
        self._history.clear()
        self._last_proposal = None
        self._last_method = None
        self._calls = 0
        self._previous_residual_norm = None
        self._nondecrease_streak = 0
        self._coefficient_clip_calls.clear()
        self._anderson_cooldown = 0
        if self._base_rate is not None:
            self._rate = self._base_rate.copy()
            self._backed_off = False

    def _pack(self, current, target):
        if not isinstance(current, Mapping) or not isinstance(target, Mapping) or not current:
            raise ValueError("current and target must be nonempty dictionaries of arrays")
        if set(current) != set(target):
            raise ValueError("current and target must have the same field keys")
        keys = tuple(current) if self._keys is None else self._keys
        if set(keys) != set(current):
            raise ValueError("Field keys changed; call reset() for a new SCF layout")
        values, residuals, shapes = [], [], []
        for key in keys:
            left, right = np.asarray(current[key]), np.asarray(target[key])
            if (np.iscomplexobj(left) or np.iscomplexobj(right)
                    or left.dtype.kind not in "fiu" or right.dtype.kind not in "fiu"):
                raise ValueError("SCF fields must be real numeric arrays")
            if left.shape != right.shape or left.size == 0:
                raise ValueError(f"Shape mismatch or empty field {key!r}")
            left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
            if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
                raise ValueError("SCF fields must be finite")
            shapes.append(left.shape)
            values.append(left.ravel())
            residuals.append((right-left).ravel())
        if self._keys is None:
            rates = [_field_value(self.rates, key, "rates", upper=1.) for key in keys]
            scales = [_field_value(self.scales, key, "scales") for key in keys]
            sizes = [value.size for value in values]
            stops = np.cumsum([0] + sizes)
            self._keys, self._shapes = keys, tuple(shapes)
            self._slices = tuple(slice(a, b) for a, b in zip(stops[:-1], stops[1:]))
            self._rate = np.concatenate([np.full(size, rate) for size, rate in zip(sizes, rates)])
            self._scale = np.concatenate([np.full(size, scale) for size, scale in zip(sizes, scales)])
            if self.nondecrease_limit is not None:
                self._base_rate = self._rate.copy()
        elif tuple(shapes) != self._shapes:
            raise ValueError("Field shapes changed; call reset() for a new SCF layout")
        x, f = np.concatenate(values)/self._scale, np.concatenate(residuals)/self._scale
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(f)):
            raise ValueError("SCF field scaling overflowed")
        return x, f

    def _unpack(self, x):
        values = x*self._scale
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("SCF mixing produced nonfinite fields")
        return {key: values[part].reshape(shape).copy()
                for key, part, shape in zip(self._keys, self._slices, self._shapes)}

    def _finish(self, proposal, method, reason, diagnostic):
        if not np.all(np.isfinite(proposal)):
            raise FloatingPointError("SCF mixing produced a nonfinite proposal")
        result = self._unpack(proposal)
        self._last_proposal, self._last_method = proposal.copy(), method
        self.statistics["updates"] += 1
        self.statistics["anderson" if method.startswith("anderson") else "linear"] += 1
        if method == "anderson_bounded":
            self.statistics["bounded"] += 1
        if reason not in ("warmup", "fixed_point", "accepted"):
            self.statistics["fallbacks"] += 1
        self.diagnostics = diagnostic | {"method": method, "reason": reason,
                                        "history_points": len(self._history)}
        return result

    def _recover_from_nondecrease(self, norm, *, external_restart):
        """Return an opt-in recovery event without requesting another map call."""
        if self.nondecrease_limit is None:
            return None
        if external_restart:
            self._previous_residual_norm = norm
            self._nondecrease_streak = 0
            self._backed_off = False
            self._rate = self._base_rate.copy()
            return None

        previous = self._previous_residual_norm
        event = None
        roundoff = (64*np.finfo(float).eps*max(1., norm, previous)
                    if previous is not None else 0.)
        if previous is not None and norm >= previous-roundoff:
            self._nondecrease_streak += 1
        else:
            self._nondecrease_streak = 0
            if self._backed_off and previous is not None:
                # Secants from the reduced-rate segment are not reused under
                # the original preconditioner.
                self._rate = self._base_rate.copy()
                self._history.clear()
                self._last_method = None
                self._backed_off = False
                self.statistics["rate_restores"] += 1
                event = "rate_restored"

        if self._nondecrease_streak >= self.nondecrease_limit:
            self._history.clear()
            self._last_method = None
            self._nondecrease_streak = 0
            if not self._backed_off:
                self._rate = self._base_rate*self.backoff_factor
                self._backed_off = True
                self.statistics["nondecrease_backoffs"] += 1
                event = "nondecrease_backoff"
            else:
                event = "nondecrease_history_restart"
        self._previous_residual_norm = norm
        return event

    def update(self, current, target, iteration=None):
        """Return mixed fields; caller evaluates their target on its next step."""
        if iteration is not None:
            if isinstance(iteration, bool) or not isinstance(iteration, Integral) or iteration < 0:
                raise ValueError("iteration must be a nonnegative integer")
            if self._last_iteration is not None and iteration <= self._last_iteration:
                self.reset()
        x, f = self._pack(current, target)
        self._last_iteration = iteration
        self._calls += 1
        norm = float(np.linalg.norm(f))
        linear_step = self._rate*f
        diagnostic = {"call": self._calls, "iteration": iteration,
                      "scaled_residual_rms": norm/np.sqrt(f.size),
                      "maximum_residual": float(np.max(np.abs(f*self._scale))),
                      "coefficient_norm": 0., "condition_number": None,
                      "pruned_secants": 0, "step_factor": 1.}

        # A caller can replace our proposed state (e.g. after a checkpoint).
        # Such data must not form a spurious secant with the previous map.
        external_restart = False
        if self._last_proposal is not None:
            deviation = float(np.max(np.abs(x-self._last_proposal)))
            allowance = 64*np.finfo(float).eps*max(1., float(np.max(np.abs(x))))
            if deviation > allowance:
                self._history.clear()
                self._last_method = None
                self._coefficient_clip_calls.clear()
                self._anderson_cooldown = 0
                external_restart = True
                self.statistics["external_restarts"] += 1

        recovery_event = self._recover_from_nondecrease(
            norm, external_restart=external_restart,
        )
        if recovery_event is not None:
            self._coefficient_clip_calls.clear()
            self._anderson_cooldown = 0
            self._history.append((x.copy(), f.copy(), norm))
            self._history = self._history[-(self.history+1):]
            diagnostic["adaptive_event"] = recovery_event
            diagnostic["active_rate_factor"] = float(
                self._rate[0]/self._base_rate[0]
            )
            return self._finish(x+self._rate*f, "linear", recovery_event, diagnostic)
        # An external restart may have restored the base rate.
        linear_step = self._rate*f

        if (self._history and self._last_method is not None
                and self._last_method.startswith("anderson")
                and norm > self.growth_limit*self._history[-1][2]):
            old_x, old_f, old_norm = self._history[-1]
            self._history = [(old_x, old_f, old_norm)]
            self._coefficient_clip_calls.clear()
            self._anderson_cooldown = 0
            if self.nondecrease_limit is not None:
                self._nondecrease_streak = 0
                if self._backed_off:
                    self._rate = self._base_rate.copy()
                    self._backed_off = False
                    self.statistics["rate_restores"] += 1
            self.statistics["rejected"] += 1
            diagnostic["rejected_growth_factor"] = norm/max(old_norm, np.finfo(float).tiny)
            return self._finish(old_x+self._rate*old_f, "linear", "residual_growth_rollback", diagnostic)

        self._history.append((x.copy(), f.copy(), norm))
        self._history = self._history[-(self.history+1):]
        if norm == 0.:
            return self._finish(x, "linear", "fixed_point", diagnostic)
        if self._anderson_cooldown:
            self._anderson_cooldown -= 1
            self.statistics["coefficient_trust_cooldowns"] += 1
            diagnostic["coefficient_action"] = "cooldown"
            diagnostic["cooldown_remaining"] = self._anderson_cooldown
            return self._finish(x+linear_step, "linear", "coefficient_trust_cooldown", diagnostic)
        if self._calls < self.start or len(self._history) < 2:
            reason = "external_restart" if external_restart else "warmup"
            return self._finish(x+linear_step, "linear", reason, diagnostic)

        # Drop oldest columns rather than solving unstable normal equations.
        usable = False
        while len(self._history) >= 2:
            dx = np.column_stack([b[0]-a[0] for a, b in zip(self._history[:-1], self._history[1:])])
            df = np.column_stack([b[1]-a[1] for a, b in zip(self._history[:-1], self._history[1:])])
            try:
                u, singular, vt = np.linalg.svd(df, full_matrices=False)
            except np.linalg.LinAlgError:
                self._history = self._history[-1:]
                return self._finish(x+linear_step, "linear", "svd_failure", diagnostic)
            cutoff = 32*np.finfo(float).eps*max(point[2] for point in self._history)
            if (len(singular) == df.shape[1] and singular[-1] > cutoff
                    and singular[0]/singular[-1] <= self.max_condition):
                usable = True
                break
            self._history.pop(0)
            diagnostic["pruned_secants"] += 1
            self.statistics["history_pruned"] += 1
        if not usable:
            return self._finish(x+linear_step, "linear", "singular_history", diagnostic)

        # Dividing by the leading singular value avoids squaring its units.
        relative = singular/singular[0]
        gain = relative/(relative*relative+self.regularization)/singular[0]
        gamma = vt.T @ (gain*(u.T @ f))
        diagnostic["condition_number"] = float(singular[0]/singular[-1])
        diagnostic["coefficient_norm"] = float(np.linalg.norm(gamma))
        if not np.all(np.isfinite(gamma)):
            self._history = self._history[-1:]
            self._coefficient_clip_calls.clear()
            self._anderson_cooldown = 0
            return self._finish(x+linear_step, "linear", "coefficient_bound", diagnostic)
        coefficient_clipped = False
        if diagnostic["coefficient_norm"] > self.max_coefficient_norm:
            if self.coefficient_policy == "fallback":
                self._history = self._history[-1:]
                return self._finish(x+linear_step, "linear", "coefficient_bound", diagnostic)
            self._coefficient_clip_calls = [
                call for call in self._coefficient_clip_calls if call >= self._calls-3
            ]
            self._coefficient_clip_calls.append(self._calls)
            diagnostic["coefficient_norm_applied"] = self.max_coefficient_norm
            diagnostic["coefficient_clip_scale"] = (
                self.max_coefficient_norm/diagnostic["coefficient_norm"]
            )
            if len(self._coefficient_clip_calls) >= 2:
                self._history = self._history[-1:]
                self._coefficient_clip_calls.clear()
                self._anderson_cooldown = 2
                self.statistics["coefficient_trust_restarts"] += 1
                diagnostic["coefficient_action"] = "restart"
                diagnostic["coefficient_restart_factor"] = .5
                diagnostic["cooldown_remaining"] = self._anderson_cooldown
                diagnostic["step_factor"] = .5
                diagnostic["unbounded_step_factor"] = .5
                return self._finish(
                    x+.5*linear_step, "linear", "coefficient_trust_restart", diagnostic,
                )
            gamma *= diagnostic["coefficient_clip_scale"]
            coefficient_clipped = True
            self.statistics["coefficient_clipped"] += 1
            diagnostic["coefficient_action"] = "clipped"
        step = linear_step-(dx+self._rate[:, None]*df) @ gamma
        if not np.all(np.isfinite(step)):
            self._history = self._history[-1:]
            self._coefficient_clip_calls.clear()
            self._anderson_cooldown = 0
            return self._finish(x+linear_step, "linear", "nonfinite_extrapolation", diagnostic)
        linear_norm, step_norm = float(np.linalg.norm(linear_step)), float(np.linalg.norm(step))
        diagnostic["step_factor"] = step_norm/max(linear_norm, np.finfo(float).tiny)
        diagnostic["unbounded_step_factor"] = diagnostic["step_factor"]
        method = "anderson"
        if step_norm > self.max_step_factor*linear_norm:
            step *= self.max_step_factor*linear_norm/step_norm
            diagnostic["step_factor"] = self.max_step_factor
            method = "anderson_bounded"
        reason = "coefficient_trust_region" if coefficient_clipped else "accepted"
        return self._finish(x+step, method, reason, diagnostic)

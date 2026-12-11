"""Runtime bindings for the adopted Banana roundoff fallback."""

from contextlib import contextmanager
import math

import numpy as np

from irn_banana import banana_isoexp_diagnostic as iso
from irn_banana.slanted_banana_arc import stable_general_banana_arc

RTOL = 1e-8
original_scale = iso.solve_scale
active_target = None
active_target_tolerance = None


@contextmanager
def capture_calls(z_star, target_tolerance):
    """Bind the adopted endpoint policy for one IRN solve."""
    global active_target, active_target_tolerance
    saved_target, saved_tolerance = active_target, active_target_tolerance
    saved_scale, saved_calls = iso.solve_scale, iso.CALL_RECORDS
    active_target, active_target_tolerance = z_star, target_tolerance
    calls = []
    iso.solve_scale, iso.CALL_RECORDS = scale_with_roundoff_fallback, calls
    try:
        yield calls
    finally:
        iso.solve_scale, iso.CALL_RECORDS = saved_scale, saved_calls
        active_target, active_target_tolerance = saved_target, saved_tolerance


def arc_for_model(model, z0, z1):
    b = np.asarray(model.B).ravel()
    a = float(model.diffeomorphism.a)
    if np.array_equal(b, np.array([0., 1.])):
        return iso.stable_signed_arc(z0, z1, a)
    return stable_general_banana_arc(
        z0, z1, float(b[0]), float(b[1]), a, float(np.asarray(model.y0)[1])
    )


def scale_with_roundoff_fallback(model, z, direction, **kwargs):
    """Only adjacent-endpoint, near-target representational failure may continue."""
    assert kwargs['tolerance'] == RTOL
    try:
        lam = original_scale(model, z, direction, **kwargs)
        rec = iso.CALL_RECORDS[-1]
        rec.update(plain_gate_success=True, plain_gate_stop_reason=rec['stop_reason'], roundoff_fallback=False)
        return lam
    except iso.DiagnosticIsoExpError:
        rec = iso.CALL_RECORDS[-1]
        rec.update(plain_gate_success=False, plain_gate_stop_reason=rec['stop_reason'], roundoff_fallback=False)
        if rec['stop_reason'] != 'endpoint_resolution_limited' or rec.get('resolution_cause') != 'adjacent_rounded_endpoints':
            raise
        z0 = float(np.asarray(z).ravel()[0])
        d = float(np.asarray(direction).ravel()[0])
        target = float(rec['target_length'])
        a = float(rec['curvature'])
        ends = [float(rec['bracket_endpoint_lo']), float(rec['bracket_endpoint_hi'])]
        emin, emax = sorted(ends)
        if not (emin < emax and math.nextafter(emin, emax) == emax):
            raise
        current_error = float(np.linalg.norm(model.x(np.array([z0])) - model.x(active_target)))
        if current_error > 100 * active_target_tolerance:
            raise
        candidates = []
        for key in ['bracket_lo', 'bracket_hi']:
            lam = float(rec[key])
            ep = float(np.float64(z0) + np.float64(lam) * np.float64(d))
            if ep not in ends:
                raise
            length = abs(arc_for_model(model, z0, ep))
            candidates.append((abs(length - target), lam, ep, length))
        lower_length, upper_length = sorted((c[3] for c in candidates))
        eps = float(np.finfo(float).eps)
        arithmetic_margin = 64 * eps * (target + lower_length + upper_length)
        if not lower_length + arithmetic_margin < target < upper_length - arithmetic_margin:
            raise
        if any((c[0] / target <= RTOL for c in candidates)):
            raise
        defect, lam, ep, length = min(candidates)
        candidate_error = float(np.linalg.norm(model.x(np.array([ep])) - model.x(active_target)))
        cell_arc = abs(arc_for_model(model, emin, emax))
        if candidate_error > active_target_tolerance or defect > 0.5 * cell_arc + arithmetic_margin:
            raise
        ambient_scale = 1 + float(np.linalg.norm(model.x(active_target)))
        if defect > 8 * eps * ambient_scale:
            raise
        evidence = {'adjacent_endpoints': [emin, emax], 'lambda_candidates': [rec['bracket_lo'], rec['bracket_hi']], 'candidate_lengths': [c[3] for c in candidates], 'one_float_cell_arclength': cell_arc, 'arithmetic_margin': arithmetic_margin, 'nearest_endpoint_defect_bound': 0.5 * cell_arc + arithmetic_margin, 'absolute_materiality_cap': 8 * eps * ambient_scale, 'current_target_error': current_error, 'candidate_target_error': candidate_error, 'near_target_limit': 100 * active_target_tolerance, 'proof_scope': 'No float64 endpoint between a robust monotone bracketing pair; nearest endpoint within one rounding cell. Float analytic evaluator retained.'}
        rec.update(success=True, stop_reason='accepted_representational_roundoff_fallback', roundoff_fallback=True, lambda_selected_by_fallback=lam, endpoint_selected_by_fallback=ep, nominal_tolerance_met=False, length=length, signed_defect=length - target, relative_residual=defect / target, endpoint=ep, fallback_evidence=evidence)
        rec['lambda'] = lam
        return lam

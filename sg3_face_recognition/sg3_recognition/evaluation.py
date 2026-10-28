"""Finite open-set measurements and calibration bound to a frozen gallery."""
import math
import numpy as np


def wilson_upper(errors, count, z=1.6448536269514722):
    """One-sided 95% Wilson upper bound; requires independent Bernoulli probes."""
    if not count:
        return None
    fraction = errors/count
    return (fraction+z*z/(2*count)+z*math.sqrt(fraction*(1-fraction)/count+z*z/(4*count*count)))/(1+z*z/count)


def evaluate(gallery, vectors, labels, threshold, margin):
    if len(vectors) != len(labels):
        raise ValueError('Probe vectors/labels differ')
    if any(label is not None and label not in gallery.ids for label in labels):
        raise ValueError('Known evaluation labels must exist in the frozen gallery; unknown is null')
    matches = gallery.match(vectors, threshold, margin)
    unknown_count = sum(label is None for label in labels)
    known_count = len(labels)-unknown_count
    false_identifications = sum(label is None and match['student_id'] != 'UNKNOWN' for label,match in zip(labels,matches))
    missed_known = sum(label is not None and match['student_id'] != label for label,match in zip(labels,matches))
    wrong_known = sum(label is not None and match['student_id'] not in (label,'UNKNOWN') for label,match in zip(labels,matches))
    return {'threshold':threshold,'margin':margin,'gallery_digest':gallery.digest,
            'known_probes':known_count,'unknown_probes':unknown_count,
            'false_positive_identifications':false_identifications,'failed_known_identifications':missed_known,
            'wrong_known_identifications':wrong_known,
            'fpir':false_identifications/unknown_count if unknown_count else None,
            'fnir':missed_known/known_count if known_count else None,
            'fpir_one_sided_95pct_wilson_upper':wilson_upper(false_identifications,unknown_count),
            'confidence_assumption':'Independent probes; repeated frames/augmentations are correlated and do not satisfy this assumption',
            'matches':matches}


def calibrate(gallery, vectors, labels, target_fpir=.001, margin=.08, floor=.65):
    if not 0 <= target_fpir < 1:
        raise ValueError('Invalid FPIR target')
    unknown = [i for i,label in enumerate(labels) if label is None]
    if not unknown or not len(gallery.ids):
        raise ValueError('Calibration needs a nonempty gallery and explicitly unenrolled probes')
    unconstrained = gallery.match(vectors, 0., margin)
    scores = sorted((unconstrained[i]['cosine'] for i in unknown),reverse=True)
    allowed = math.floor(target_fpir*len(unknown))
    # Strictly greater than the next excluded observed impostor score.
    threshold = max(floor, float(np.nextafter(scores[allowed], math.inf)))
    if threshold > 1:
        raise ValueError('Observed impostor score is one; no feasible threshold. Review duplicate/mislabeled identities')
    report = evaluate(gallery,vectors,labels,threshold,margin)
    report.update(target_fpir=target_fpir, role='calibration_only', requires_disjoint_held_out_test=True,
                  calibrated_for_deployment=False,
                  explanation='Observed calibration FPIR is not a guarantee of future stranger rejection')
    return report

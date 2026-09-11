"""Independent algebra and gradient tests for the confidence-matched control."""
import json
import numpy as np
import torch
from label_smoothing_revision import confidence_matched_targets, gradient_check


def checks():
    output = {}
    rng = np.random.default_rng(403)
    for classes in [2, 3, 7]:
        labels = np.arange(35) % classes
        teacher = rng.dirichlet(np.ones(classes), len(labels))
        replacement, info = confidence_matched_targets(teacher, labels)
        logits = torch.tensor(rng.normal(size=teacher.shape), dtype=torch.float64,
                              requires_grad=True)
        result = gradient_check(logits.log_softmax(-1), torch.tensor(labels),
                                torch.tensor(replacement, dtype=torch.float64),
                                info['alpha'], [logits])
        assert result['gradient_norm'] > 0
        perfect, perfect_info = confidence_matched_targets(np.eye(classes)[labels], labels)
        assert perfect_info['alpha'] == 0
        np.testing.assert_array_equal(perfect, np.eye(classes)[labels])
        uniform, uniform_info = confidence_matched_targets(np.full(teacher.shape, 1/classes), labels)
        np.testing.assert_allclose(uniform_info['alpha'], .5, atol=1e-12)
        np.testing.assert_allclose(uniform, 1/classes, atol=1e-7)
        # The control retains only the global correct-label confidence. Swapping
        # two same-label teacher predictions cannot change its targets.
        shuffled = teacher.copy()
        ix = np.flatnonzero(labels == 0)[:2]
        shuffled[ix] = shuffled[ix[::-1]]
        np.testing.assert_array_equal(confidence_matched_targets(shuffled, labels)[0], replacement)
        output[str(classes)] = {**result, 'alpha': info['alpha'],
                               'perfect_teacher_alpha_zero': True,
                               'uniform_teacher_alpha_half': True,
                               'example_specific_teacher_removed': True}
    return output


if __name__ == '__main__':
    print(json.dumps(checks(), indent=2))

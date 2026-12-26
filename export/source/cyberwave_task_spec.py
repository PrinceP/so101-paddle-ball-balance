"""Cyberwave RL task scene spec (strict, generated).

This file is the canonical Python interchange for the RL task's
scene entities. It is regenerated deterministically from the
Cyberwave editable state and can be re-imported through the
task-spec import endpoint.

Task name: SO101 Paddle Ball Balance
Task uuid: 361e489e-d538-467b-9382-e6a60bf7041c
Environment uuid: 2aa2bbab-04e8-4582-9b04-57572b289f60
"""

TASK_SPEC = {
    'entities': [
        {
            'name': 'robot',
            'twin_uuid': 'a0f9c958-5f56-4ed9-ac75-a2e7d0bd2636',
            'entity_kind': 'articulation',
            'base_type': 'fixed',
            'zero_root_pose': True,
            'sort_order': 0,
            'initial_state': {
                'pose': {
                    'pos': [
                        0.0,
                        -1.0637074707210378e-16,
                        0.0,
                    ],
                    'quat': [
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                },
            },
        },
        {
            'name': 'ball',
            'twin_uuid': 'e181ac5b-8475-4c7b-9789-918da1b56431',
            'entity_kind': 'rigid_object',
            'base_type': 'free',
            'zero_root_pose': False,
            'sort_order': 1,
            'initial_state': {
                'pose': {
                    'pos': [
                        0.017544781921855445,
                        -0.4486829695855691,
                        0.30241569793690865,
                    ],
                    'quat': [
                        -0.09029349603414366,
                        0.7100241985360929,
                        -0.08810118002790845,
                        -0.6927848902399656,
                    ],
                },
            },
        },
    ],
    'schema_version': 1,
}

__all__ = ["TASK_SPEC"]

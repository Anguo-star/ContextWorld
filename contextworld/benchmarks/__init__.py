"""Public benchmark interfaces.

The reference runtime supports Stable-WorldModel LeWM and PLDM checkpoints.
Evaluators depend on small adapter contracts rather than project internals, so
other world-model implementations can reuse the same data and scores.

Import dataset readers from their task modules.
"""


from .adapters import (
    ActionDelayICLModelAdapter,
    ActionStrengthICLModelAdapter,
    AdapterProtocol,
    ContactFrictionICLModelAdapter,
    CubeGraspRuleICLModelAdapter,
    LatentWorldModelAdapter,
    MotionDampingICLModelAdapter,
    PortalExitICLModelAdapter,
    ReacherArmMassICLModelAdapter,
    DoorICLModelAdapter,
    SpeedICLModelAdapter,
)

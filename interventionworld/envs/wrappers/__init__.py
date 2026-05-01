"""Wrappers package for InterventionWorld.

All 8 intervention wrappers plus base class and severity parameter lookup.
"""

from interventionworld.envs.wrappers.base import (
    ALL_INTERVENTION_NAMES,
    DYNAMICS_INTERVENTIONS,
    OBSERVATION_INTERVENTIONS,
    SEVERITY_PARAMS,
    InterventionWrapper,
    get_severity_params,
)
from interventionworld.envs.wrappers.friction_scale import FrictionScaleWrapper
from interventionworld.envs.wrappers.mass_scale import MassScaleWrapper
from interventionworld.envs.wrappers.gravity_scale import GravityScaleWrapper
from interventionworld.envs.wrappers.action_delay import ActionDelayWrapper
from interventionworld.envs.wrappers.image_shift import ImageShiftWrapper
from interventionworld.envs.wrappers.pixel_noise import PixelNoiseWrapper
from interventionworld.envs.wrappers.occlusion_patch import OcclusionPatchWrapper
from interventionworld.envs.wrappers.frame_drop import FrameDropWrapper


# Registry mapping intervention name -> wrapper class
WRAPPER_REGISTRY = {
    "friction_scale": FrictionScaleWrapper,
    "mass_scale": MassScaleWrapper,
    "gravity_scale": GravityScaleWrapper,
    "action_delay": ActionDelayWrapper,
    "image_shift": ImageShiftWrapper,
    "pixel_noise": PixelNoiseWrapper,
    "occlusion_patch": OcclusionPatchWrapper,
    "frame_drop": FrameDropWrapper,
}

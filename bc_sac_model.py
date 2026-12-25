"""Convenience imports: the model and agent live in `wirin/`.
"""
from wirin.agent import BCSACAPFAgent  # noqa: F401
from wirin.config import Config, make_config  # noqa: F401
from wirin.model import Actor, CameraEncoder, ObservationEncoder, QNetwork, StateEncoder, TwinCritic  # noqa: F401
from wirin.state import STATE_DIM, STATE_LAYOUT, action_to_control, build_state, control_to_action  # noqa: F401

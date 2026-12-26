"""Gazebo system that moves and resizes the dynamic blocks. The world file carries their data."""

import json

from gz.math7 import Pose3d
from gz.sim8 import EntityComponentManager, EventManager, Model, UpdateInfo, World, world_entity
from sdformat14 import Element

from .gazebo import part_name
from .obstacle_map import blocks_from_dict


class GazeboMotion:
    """Poses follow simulation time, so pausing or resetting the world stays consistent."""

    def configure(self, entity: int, sdf: Element, ecm: EntityComponentManager,
                  event_manager: EventManager) -> None:
        self.blocks = blocks_from_dict(json.loads(sdf.get_string("blocks")))
        self.parts = self.blocks.parts()
        self.models: list[Model] | None = None

    def pre_update(self, info: UpdateInfo, ecm: EntityComponentManager) -> None:
        if info.paused:
            return
        if self.models is None:
            world = World(world_entity(ecm))
            self.models = [Model(world.model_by_name(ecm, part_name(k)))
                           for k in range(len(self.parts[0]))]
        centers = self.blocks.part_centers(info.sim_time.total_seconds(), *self.parts)
        for model, position in zip(self.models, centers.tolist()):
            model.set_world_pose_cmd(ecm, Pose3d(*position, 0.0, 0.0, 0.0))


def get_system() -> GazeboMotion:
    return GazeboMotion()

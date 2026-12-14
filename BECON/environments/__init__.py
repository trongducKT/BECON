from __future__ import annotations

import sys

from .gym_backend import is_registered, register

from comparison.building_envs import register_building_proxy_envs


sys.modules.setdefault("environments", sys.modules[__name__])


def register_aliases(ids, entry_point, max_episode_steps):
    for env_id in ids:
        if is_registered(env_id):
            continue
        try:
            register(
                id=env_id,
                entry_point=entry_point,
                max_episode_steps=max_episode_steps,
            )
        except Exception:
            # Re-imports can happen in interactive sessions; keep registration idempotent.
            pass


register_aliases(
    ids=('MO-Ant-v2', 'MO-Ant-2d'),
    entry_point='BECON.environments.ant:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Ant-v3', 'MO-Ant-3d'),
    entry_point='BECON.environments.ant_v3:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Ant-v4', 'MO-Ant-4d'),
    entry_point='BECON.environments.ant_v4:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Ant-v5', 'MO-Ant-5d'),
    entry_point='BECON.environments.ant_v5:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Hopper-v2', 'MO-Hopper-2d'),
    entry_point='BECON.environments.hopper:HopperEnv',
    max_episode_steps=500,
)


register_aliases(
    ids=('MO-HalfCheetah-v2', 'MO-HalfCheetah-2d'),
    entry_point='BECON.environments.half_cheetah:HalfCheetahEnv',
    max_episode_steps=500,
)


register_aliases(
    ids=('MO-HalfCheetah-v5', 'MO-HalfCheetah-5d'),
    entry_point='BECON.environments.half_cheetah_v5:HalfCheetahEnv',
    max_episode_steps=500,
)


register_aliases(
    ids=('MO-Humanoid-v2', 'MO-Humanoid-2d'),
    entry_point='BECON.environments.humanoid:HumanoidEnv',
    max_episode_steps=1000,
)


register_building_proxy_envs()

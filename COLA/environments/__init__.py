from environments.gym_backend import register
from comparison.building_envs import register_building_proxy_envs


def register_aliases(ids, entry_point, max_episode_steps):
    for env_id in ids:
        register(
            id=env_id,
            entry_point=entry_point,
            max_episode_steps=max_episode_steps,
        )


register_aliases(
    ids=('MO-Ant-v2', 'MO-Ant-2d'),
    entry_point='environments.ant:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Ant-v3', 'MO-Ant-3d'),
    entry_point='environments.ant_v3:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Ant-v4', 'MO-Ant-4d'),
    entry_point='environments.ant_v4:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Ant-v5', 'MO-Ant-5d'),
    entry_point='environments.ant_v5:AntEnv',
    max_episode_steps=500,
)

register_aliases(
    ids=('MO-Hopper-v2', 'MO-Hopper-2d'),
    entry_point='environments.hopper:HopperEnv',
    max_episode_steps=500,
)


register_aliases(
    ids=('MO-HalfCheetah-v2', 'MO-HalfCheetah-2d'),
    entry_point='environments.half_cheetah:HalfCheetahEnv',
    max_episode_steps=500,
)


register_aliases(
    ids=('MO-HalfCheetah-v5', 'MO-HalfCheetah-5d'),
    entry_point='environments.half_cheetah_v5:HalfCheetahEnv',
    max_episode_steps=500,
)


register_aliases(
    ids=('MO-Humanoid-v2', 'MO-Humanoid-2d'),
    entry_point='environments.humanoid:HumanoidEnv',
    max_episode_steps=1000,
)


register_building_proxy_envs()

from __future__ import annotations

from comparison.building_envs import register_building_proxy_envs


def register_standardized_benchmark_envs() -> None:
    try:
        import gymnasium as gym
        from gymnasium.envs.registration import register
    except ModuleNotFoundError:  # pragma: no cover - runtime env must provide gymnasium
        return

    specs = (
        ("MO-HalfCheetah-2d", "BECON.environments.half_cheetah:HalfCheetahEnv", 500),
        ("MO-Hopper-2d", "BECON.environments.hopper:HopperEnv", 500),
        ("MO-Ant-2d", "BECON.environments.ant:AntEnv", 500),
        ("MO-Humanoid-2d", "BECON.environments.humanoid:HumanoidEnv", 1000),
        ("MO-Ant-3d", "BECON.environments.ant_v3:AntEnv", 500),
        ("MO-Ant-4d", "BECON.environments.ant_v4:AntEnv", 500),
        ("MO-HalfCheetah-5d", "BECON.environments.half_cheetah_v5:HalfCheetahEnv", 500),
        ("MO-Ant-5d", "BECON.environments.ant_v5:AntEnv", 500),
    )
    for env_id, entry_point, max_episode_steps in specs:
        try:
            gym.spec(env_id)
            continue
        except Exception:
            pass
        try:
            register(
                id=env_id,
                entry_point=entry_point,
                max_episode_steps=max_episode_steps,
            )
        except Exception:
            pass


def ensure_envs_registered() -> None:
    from environments import (  # noqa: F401
        ant3d_v3,
        ant_v3,
        benchmark_ant,
        half_cheetah_v3,
        hopper_v3,
    )

    register_standardized_benchmark_envs()
    register_building_proxy_envs()

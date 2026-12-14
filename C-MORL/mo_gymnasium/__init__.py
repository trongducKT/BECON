try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility fallback
    import gym
from importlib import import_module
from pathlib import Path
import sys

import environments  # noqa: F401  Registers local MORL environments.

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from comparison.building_envs import register_building_proxy_envs


def register_standardized_benchmark_envs():
    try:
        import gymnasium as gymnasium_lib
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
            gymnasium_lib.spec(env_id)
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


register_standardized_benchmark_envs()
register_building_proxy_envs()


ENV_ID_MAP = {
    "mo-ant-2d-v4": "MO-Ant-v2",
    "mo-hopper-2d-v4": "MO-Hopper-v2",
    "mo-halfcheetah-2d-v4": "MO-HalfCheetah-v2",
    "mo-halfcheetah-v4": "MO-HalfCheetah-v2",
    "mo-humanoid-v4": "MO-Humanoid-v2",
}

ENTRY_POINT_MAP = {
    "MO-Ant-v2": "environments.ant:AntEnv",
    "MO-Hopper-v2": "environments.hopper:HopperEnv",
    "MO-HalfCheetah-v2": "environments.half_cheetah:HalfCheetahEnv",
    "MO-Humanoid-v2": "environments.humanoid:HumanoidEnv",
}


class GymToGymnasiumAdapter(gym.Wrapper):
    def __init__(self, env, max_episode_steps=None):
        super().__init__(env)
        spec = getattr(env, "spec", None)
        env_limit = getattr(spec, "max_episode_steps", None) if spec is not None else None
        self._max_episode_steps = int(max_episode_steps or env_limit or 500)
        self._elapsed_steps = 0

    def reset(self, *, seed=None, options=None):
        self._elapsed_steps = 0
        if seed is not None:
            try:
                obs = self.env.reset(seed=seed)
            except TypeError:
                if hasattr(self.env, "seed"):
                    self.env.seed(seed)
                obs = self.env.reset()
        else:
            obs = self.env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        return obs, {}

    def step(self, action):
        transition = self.env.step(action)
        self._elapsed_steps += 1
        if isinstance(transition, tuple) and len(transition) == 5:
            obs, reward, terminated, truncated, info = transition
        else:
            obs, reward, done, info = transition
            terminated = bool(done)
            truncated = False
        if not terminated and not truncated and self._elapsed_steps >= self._max_episode_steps:
            truncated = True
        return obs, reward, terminated, truncated, info


def make(env_id, *args, **kwargs):
    cost_objective = kwargs.pop("cost_objective", False)
    max_episode_steps = kwargs.pop("max_episode_steps", None)
    actual_env_id = ENV_ID_MAP.get(env_id, env_id)
    if cost_objective:
        # Multi-objective rewards are exposed through info["obj"].
        pass
    if actual_env_id in ENTRY_POINT_MAP:
        module_name, class_name = ENTRY_POINT_MAP[actual_env_id].split(":")
        env_cls = getattr(import_module(module_name), class_name)
        env = env_cls()
    else:
        try:
            make_kwargs = dict(kwargs)
            if getattr(gym, "__name__", "").startswith("gymnasium"):
                make_kwargs.setdefault("disable_env_checker", True)
            env = gym.make(actual_env_id, *args, **make_kwargs)
        except Exception:
            import gymnasium as gymnasium_lib

            gymnasium_kwargs = dict(kwargs)
            gymnasium_kwargs.setdefault("disable_env_checker", True)
            env = gymnasium_lib.make(actual_env_id, *args, **gymnasium_kwargs)
    return GymToGymnasiumAdapter(env, max_episode_steps=max_episode_steps)

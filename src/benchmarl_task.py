from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, cast

import torch
from benchmarl.environments.common import Task, TaskClass
from benchmarl.experiment import Experiment
from benchmarl.experiment.callback import Callback
from benchmarl.utils import DEVICE_TYPING
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Composite
from torchrl.envs import EnvBase

from src.simulation.communication import received_signals
from src.tunnel_env import GROUP, VIEW_DIRECTIONS, TunnelEnv
from src.tunnel_map import TunnelMap


class TunnelTaskClass(TaskClass):
    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: int | None,
        device: DEVICE_TYPING,
    ) -> Callable[[], EnvBase]:
        config = dict(self.config)
        config.pop("eval_maps", None)
        maps = [TunnelMap.from_name(name) for name in config.pop("maps")]
        return lambda: TunnelEnv(
            maps, num_envs=num_envs, seed=seed, device=device, **config
        )

    def supports_continuous_actions(self) -> bool:
        return False

    def supports_discrete_actions(self) -> bool:
        return True

    def has_render(self, env: EnvBase) -> bool:
        return False

    def max_steps(self, env: EnvBase) -> int:
        return self.config["max_steps"]

    def group_map(self, env: EnvBase) -> dict[str, list[str]]:
        n_agents = env.full_action_spec[GROUP, "action"].shape[-1]
        return {GROUP: [f"{GROUP}_{i}" for i in range(n_agents)]}

    def observation_spec(self, env: EnvBase) -> Composite:
        return self._group_spec(env, "observation")

    def info_spec(self, env: EnvBase) -> Composite | None:
        return self._group_spec(env, "info")

    def state_spec(self, env: EnvBase) -> Composite | None:
        if not self.config.get("global_state"):
            return None
        return Composite({"state": env.full_observation_spec_unbatched["state"].clone()})

    def action_spec(self, env: EnvBase) -> Composite:
        return env.full_action_spec_unbatched

    def action_mask_spec(self, env: EnvBase) -> Composite | None:
        return self._group_spec(env, "action_mask")

    def log_info(self, batch: TensorDictBase) -> dict[str, float]:
        done = batch.get(("next", "done")).squeeze(-1)
        if not done.any():
            return {}
        coverage = batch.get(("next", GROUP, "info", "coverage"))[done]
        return {"coverage_at_episode_end": coverage.float().mean().item()}

    @staticmethod
    def env_name() -> str:
        return "tunnel"

    def _group_spec(self, env: EnvBase, key: str) -> Composite:
        spec = env.full_observation_spec_unbatched.clone()
        if "state" in spec.keys():
            del spec["state"]
        for group in self.group_map(env):
            for k in list(spec[group].keys()):
                if k != key:
                    del spec[group][k]
        return spec


class TunnelTask(Task):
    TUNNEL = None

    @staticmethod
    def associated_class():
        return TunnelTaskClass


def unwrap(env: EnvBase) -> TunnelEnv:
    while not isinstance(env, TunnelEnv):
        env = cast(EnvBase, env.base_env)
    return env


def first_episode_coverage(rollout: TensorDictBase) -> float:
    done = rollout.get(("next", "done")).reshape(-1)
    step = int(done.float().argmax()) if done.any() else len(done) - 1
    return rollout.get(("next", GROUP, "info", "coverage"))[step].float().mean().item()


class EarlyStop(BaseException):
    pass


class TunnelExperiment(Experiment):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.best_coverage = float("-inf")
        self.coverage_history: list[float] = []
        self.best_average = float("-inf")
        self.best_average_validation = 0
        super().__init__(*args, **kwargs)

    def run(self) -> None:
        try:
            super().run()
        except EarlyStop:
            print(
                f"Early stop at {self.total_frames} frames: moving average "
                f"{self.best_average:.4f} not beaten since validation "
                f"{self.best_average_validation}"
            )
            self.logger.commit()
            self._save_experiment()
            self.close()

    def _setup_task(self) -> None:
        super()._setup_task()
        eval_maps = self.task.config.get("eval_maps")
        if eval_maps:
            test_env = unwrap(self.test_env)
            test_env.set_maps([TunnelMap.from_name(name) for name in eval_maps])
            test_env.fixed_maps = True
        test_comm = unwrap(self.test_env).comm
        if test_comm is not None:
            test_comm.noise = 0.0

    def _setup_algorithm(self) -> None:
        super()._setup_algorithm()
        if self.on_policy:
            for buffer in self.replay_buffers.values():
                buffer.storage.device = torch.device("cpu")

    def _on_evaluation_end(self, rollouts: list[TensorDictBase]) -> None:
        coverage = [first_episode_coverage(r) for r in rollouts]
        mean_coverage = sum(coverage) / len(coverage)
        window = getattr(self.config, "early_stop_window_length", 1)
        self.coverage_history.append(mean_coverage)
        recent = self.coverage_history[-window:]
        average = sum(recent) / len(recent)
        self.logger.log(
            {
                "eval/coverage_at_episode_end": mean_coverage,
                "eval/coverage_moving_average": average,
            },
            step=self.n_iters_performed,
        )
        if getattr(self.config, "checkpoint_method", "last") == "best":
            self._save_if_best(mean_coverage)
        super()._on_evaluation_end(rollouts)
        validation = len(self.coverage_history) - 1
        if average > self.best_average:
            self.best_average = average
            self.best_average_validation = validation
        patience = getattr(self.config, "early_stop_in_number_of_validation", 0)
        if patience and validation - self.best_average_validation >= patience:
            raise EarlyStop

    def _save_if_best(self, coverage: float) -> None:
        if coverage <= self.best_coverage:
            return
        self.best_coverage = coverage
        self._save_experiment()
        folder = self.folder_name / "checkpoints"
        (folder / "best.txt").write_text(f"checkpoint_{self.total_frames}.pt\n")


class SpeakerTrainer(Callback):
    def __init__(self, lr: float = 3e-4, clip_grad: float = 1.0) -> None:
        super().__init__()
        self.lr = lr
        self.clip_grad = clip_grad

    def __getstate__(self) -> dict[str, Any]:
        return {"lr": self.lr, "clip_grad": self.clip_grad}

    def on_setup(self) -> None:
        device = self.experiment.config.train_device
        self.speaker = copy.deepcopy(self._envs()[0].comm.speaker).to(device)
        self.optimizer = torch.optim.Adam(self.speaker.parameters(), lr=self.lr)
        self.sync()

    def _envs(self) -> list[TunnelEnv]:
        envs = [self.experiment.test_env]
        collector = getattr(self.experiment, "collector", None)
        if collector is not None:
            envs.append(collector.env)
        return [unwrap(env) for env in envs]

    def sync(self) -> None:
        state = self.speaker.state_dict()
        for env in self._envs():
            env.comm.speaker.load_state_dict(state)

    def on_train_step(self, batch: TensorDictBase, group: str) -> TensorDictBase:
        routing = batch.get((group, "routing"))
        heard = routing.amax((-1, -2)) > 0
        loss = torch.zeros((), device=routing.device)
        if heard.any():
            loss = self._loss(batch, group, heard)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.speaker.parameters(), self.clip_grad)
            self.optimizer.step()
        return TensorDict(
            {"loss_speaker": loss.detach(), "speaker_heard": heard.float().mean()}, []
        )

    def _loss(
        self, batch: TensorDictBase, group: str, heard: torch.Tensor
    ) -> torch.Tensor:
        messages = self.speaker(batch.get((group, "prev_observation")))
        messages_received_by_drones = received_signals(
            batch.get((group, "routing")), messages
        )
        observation = batch.get((group, "observation"))
        observation = torch.cat(
            [observation[..., : -len(VIEW_DIRECTIONS)], messages_received_by_drones],
            dim=-1,
        )
        inputs = TensorDict(
            {
                group: TensorDict(
                    {
                        "observation": observation,
                        "action_mask": batch.get((group, "action_mask")),
                    },
                    batch_size=observation.shape[:-1],
                )
            },
            batch_size=observation.shape[:-2],
        )

        actor = self.experiment.algorithm.get_policy_for_loss(group)
        params = [p for p in actor.parameters() if p.requires_grad]
        for p in params:
            p.requires_grad_(False)
        try:
            log_prob = actor.get_dist(inputs).log_prob(batch.get((group, "action")))
        finally:
            for p in params:
                p.requires_grad_(True)

        advantage = batch.get((group, "advantage")).squeeze(-1)[heard]
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        return -(advantage * log_prob[heard]).mean()

    def on_train_end(self, training_td: TensorDictBase, group: str) -> None:
        self.sync()

    def on_state_dict(self, state_dict: dict[str, Any]) -> None:
        state_dict["speaker"] = self.speaker.state_dict()
        state_dict["speaker_optimizer"] = self.optimizer.state_dict()

    def on_load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.speaker.load_state_dict(state_dict["speaker"])
        self.optimizer.load_state_dict(state_dict["speaker_optimizer"])
        self.sync()


def find_speaker(experiment: Experiment) -> SpeakerTrainer | None:
    for callback in experiment.callbacks:
        if isinstance(callback, SpeakerTrainer):
            return callback
    return None

"""TextWorldExpress adapter for Benchmark Selection."""
from __future__ import annotations

import os

from benchmark_selection.datasets.base import BatchSpec
from benchmark_selection.envs.base import EnvAdapter
from benchmark_selection.envs.textworldexpress.dataloader import TextWorldExpressDataLoader
from benchmark_selection.envs.textworldexpress.rollout import run_batch
from benchmark_selection.envs.textworldexpress.tasks import normalize_game_names


class TextWorldExpressAdapter(EnvAdapter):
    """Adapter for generated TextWorldExpress tasks such as Coin Collector."""

    def __init__(
        self,
        game_name: str = "coin",
        game_names: str | list[str] | None = None,
        game_params: str = "numLocations=3,numDistractorItems=0,includeDoors=0,limitInventorySize=0",
        game_params_by_name: dict[str, str] | str | None = None,
        train_games: int = 20,
        val_games: int = 20,
        test_games: int = 20,
        split_seed: int = 42,
        split_dir: str = "",
        split_output_dir: str = "",
        max_steps: int = 15,
        exec_timeout: int = 120,
        workers: int = 4,
        diagnostic_workers: int = 16,
        failure_only: bool = False,
        minibatch_size: int = 8,
        edit_budget: int = 4,
        seed: int = 42,
        limit: int = 0,
        max_completion_tokens: int = 16384,
        save_world_state: bool = False,
        structured_memory: bool = False,
        full_map_context: bool = True,
        history_window: int = 0,
        **_: object,
    ) -> None:
        self.max_steps = int(max_steps)
        self.exec_timeout = int(exec_timeout)
        self.workers = int(workers)
        self.max_completion_tokens = int(max_completion_tokens)
        self.save_world_state = bool(save_world_state)
        self.structured_memory = bool(structured_memory)
        self.full_map_context = bool(full_map_context)
        self.history_window = int(history_window)
        self.game_names = normalize_game_names(game_names or game_name, fallback=game_name)
        self.diagnostic_workers = int(diagnostic_workers)
        self.failure_only = bool(failure_only)
        self.minibatch_size = int(minibatch_size)
        self.edit_budget = int(edit_budget)
        self.dataloader = TextWorldExpressDataLoader(
            game_name=game_name,
            game_names=game_names,
            game_params=game_params,
            game_params_by_name=game_params_by_name,
            train_games=train_games,
            val_games=val_games,
            test_games=test_games,
            split_seed=split_seed,
            seed=seed,
            split_dir=split_dir,
            split_output_dir=split_output_dir,
            limit=limit,
        )

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)
        self.game_names = list(self.dataloader.game_names)

    def get_dataloader(self):
        return self.dataloader

    def build_env_from_batch(self, batch: BatchSpec, **kwargs):
        return list(batch.payload or [])

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        batch = self.dataloader.build_train_batch(batch_size=batch_size, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        batch = self.dataloader.build_eval_batch(env_num=env_num, split=split, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def rollout(self, env_manager, skill_content: str, out_dir: str, **kwargs) -> list[dict]:
        return run_batch(
            items=list(env_manager or []),
            out_root=out_dir,
            skill_content=skill_content,
            max_steps=self.max_steps,
            exec_timeout=self.exec_timeout,
            workers=self.workers,
            max_completion_tokens=self.max_completion_tokens,
            diagnostic_mode=kwargs.get("diagnostic_mode", False),
            diagnostic_instruction=kwargs.get("diagnostic_instruction", ""),
            save_world_state=self.save_world_state,
            structured_memory=self.structured_memory,
            full_map_context=self.full_map_context,
            history_window=self.history_window,
            task_timeout=max(self.exec_timeout + 60, self.max_steps * self.exec_timeout),
        )

    def get_task_types(self) -> list[str]:
        return list(self.game_names)

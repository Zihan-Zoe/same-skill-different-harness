"""Synthetic split planner for TextWorldExpress generated games."""
from __future__ import annotations

import json
import os
import random

from benchmark_selection.datasets.base import BaseDataLoader, BatchSpec
from benchmark_selection.envs.textworldexpress.tasks import (
    default_game_params,
    normalize_game_names,
    parse_game_params_by_name,
)

_SPLIT_ALIAS = {
    "train": "train",
    "valid_seen": "val",
    "selection": "val",
    "val": "val",
    "valid_unseen": "test",
    "test": "test",
}


class TextWorldExpressDataLoader(BaseDataLoader):
    """Generate deterministic TextWorldExpress game seeds for each split."""

    def __init__(
        self,
        *,
        game_name: str = "coin",
        game_names: str | list[str] | None = None,
        game_params: str = "numLocations=3,numDistractorItems=0,includeDoors=0,limitInventorySize=0",
        game_params_by_name: dict[str, str] | str | None = None,
        train_games: int = 20,
        val_games: int = 20,
        test_games: int = 20,
        split_seed: int = 42,
        seed: int = 42,
        split_dir: str = "",
        split_output_dir: str = "",
        limit: int = 0,
        **_: object,
    ) -> None:
        self.game_name = game_name
        self.game_names = normalize_game_names(game_names or game_name, fallback=game_name)
        self.game_params = game_params
        self.game_params_by_name = parse_game_params_by_name(game_params_by_name)
        self.train_games = int(train_games)
        self.val_games = int(val_games)
        self.test_games = int(test_games)
        self.split_seed = int(split_seed)
        self.seed = int(seed)
        self.split_dir = split_dir
        self.split_output_dir = split_output_dir
        self.limit = int(limit)
        self._splits: dict[str, list[dict]] = {}

    def setup(self, cfg: dict) -> None:
        self.split_dir = str(cfg.get("split_dir") or self.split_dir or "")
        self.game_name = str(cfg.get("game_name") or self.game_name)
        self.game_names = normalize_game_names(cfg.get("game_names") or self.game_names or self.game_name, fallback=self.game_name)
        self.game_params = str(cfg.get("game_params") or self.game_params)
        self.game_params_by_name = parse_game_params_by_name(
            cfg.get("game_params_by_name") or self.game_params_by_name
        )
        self.train_games = int(cfg.get("train_games") or self.train_games)
        self.val_games = int(cfg.get("val_games") or self.val_games)
        self.test_games = int(cfg.get("test_games") or self.test_games)
        self.split_seed = int(cfg.get("split_seed") or self.split_seed)
        self.seed = int(cfg.get("seed") or self.seed)
        self.split_output_dir = str(cfg.get("split_output_dir") or self.split_output_dir or "")
        self.limit = int(cfg.get("limit") or self.limit)

        if self.split_dir:
            self._splits = self._load_split_dir(self.split_dir)
        else:
            self._splits = {
                "train": self._make_items("train", self.train_games, game_fold="train", seed_offset=0),
                "val": self._make_items("val", self.val_games, game_fold="dev", seed_offset=10_000),
                "test": self._make_items("test", self.test_games, game_fold="test", seed_offset=20_000),
            }
        if self.limit:
            self._splits = {name: items[: self.limit] for name, items in self._splits.items()}
        self._write_manifest(cfg)
        counts = " ".join(f"{name}={len(items)}" for name, items in self._splits.items())
        games = ",".join(self.game_names)
        params = {
            name: self._params_for_game(name)
            for name in self.game_names
        }
        print(f"  [TextWorldExpressDataLoader] {counts}  ({games}: {params})")

    def _params_for_game(self, game_name: str) -> str:
        if game_name in self.game_params_by_name:
            return self.game_params_by_name[game_name]
        if len(self.game_names) == 1:
            return self.game_params or default_game_params(game_name)
        return default_game_params(game_name, fallback=self.game_params)

    def _make_items(self, split: str, count: int, *, game_fold: str, seed_offset: int) -> list[dict]:
        seeds = [self.split_seed + seed_offset + i for i in range(max(count, 0))]
        rng = random.Random(self.split_seed + seed_offset)
        rng.shuffle(seeds)
        games = list(self.game_names)
        items = []
        for idx, seed in enumerate(seeds):
            game_name = games[idx % len(games)]
            items.append({
                "id": f"{game_name}_{split}_{idx:04d}",
                "task_type": game_name,
                "game_name": game_name,
                "game_params": self._params_for_game(game_name),
                "game_fold": game_fold,
                "game_seed": seed,
                "max_score": 1.0,
            })
        return items

    def _load_split_dir(self, split_dir: str) -> dict[str, list[dict]]:
        splits: dict[str, list[dict]] = {}
        for name in ("train", "val", "test"):
            path = os.path.join(split_dir, name, "items.json")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing TextWorldExpress split file: {path}")
            with open(path, encoding="utf-8") as f:
                items = json.load(f)
            if not isinstance(items, list):
                raise ValueError(f"Expected JSON array in {path}")
            for item in items:
                item_id = str(item.get("id", ""))
                world_path = os.path.join(split_dir, "maps", item_id, "world_state.json")
                map_svg_path = os.path.join(split_dir, "maps", item_id, "map.svg")
                if os.path.isfile(world_path):
                    item["map_path"] = world_path
                if os.path.isfile(map_svg_path):
                    item["map_svg_path"] = map_svg_path
            splits[name] = items
        return splits

    def _write_manifest(self, cfg: dict) -> None:
        if self.split_dir:
            self.split_output_dir = self.split_dir
            return
        out_dir = self.split_output_dir
        if not out_dir:
            out_root = str(cfg.get("out_root") or "")
            if not out_root:
                return
            out_dir = os.path.join(out_root, "_generated_splits", "textworldexpress_coin_tiny")
        os.makedirs(out_dir, exist_ok=True)
        manifest = {
            "env": "textworldexpress",
            "game_name": self.game_name,
            "game_names": self.game_names,
            "game_params": self.game_params,
            "game_params_by_name": {
                name: self._params_for_game(name)
                for name in self.game_names
            },
            "split_seed": self.split_seed,
            "counts": {name: len(items) for name, items in self._splits.items()},
        }
        for name, items in self._splits.items():
            split_dir = os.path.join(out_dir, name)
            os.makedirs(split_dir, exist_ok=True)
            with open(os.path.join(split_dir, "items.json"), "w", encoding="utf-8") as f:
                json.dump(items, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        self.split_output_dir = out_dir

    @property
    def train_items(self) -> list[dict]:
        return self._splits.get("train", [])

    def get_train_size(self) -> int:
        return len(self.train_items)

    def get_split_items(self, split: str) -> list[dict]:
        canonical = _SPLIT_ALIAS.get(str(split), str(split))
        return list(self._splits.get(canonical, self._splits.get("val", [])))

    def plan_train_epoch(
        self,
        *,
        epoch: int,
        steps_per_epoch: int,
        accumulation: int,
        batch_size: int,
        seed: int,
        **kwargs,
    ) -> list[BatchSpec]:
        epoch_rng = random.Random(seed + epoch * 1000)
        items = list(self.train_items)
        epoch_rng.shuffle(items)
        total_batches = steps_per_epoch * accumulation
        batches: list[BatchSpec] = []
        cursor = 0
        for batch_idx in range(total_batches):
            batch_items = items[cursor: cursor + batch_size]
            cursor += len(batch_items)
            if not batch_items and items:
                batch_items = items[:batch_size]
            batches.append(
                BatchSpec(
                    phase="train",
                    split="train",
                    seed=seed + epoch * 1000 + batch_idx + 1,
                    batch_size=len(batch_items),
                    payload=batch_items,
                )
            )
        return batches

    def build_train_batch(self, batch_size: int, seed: int, **kwargs) -> BatchSpec:
        rng = random.Random(seed)
        items = list(self.train_items)
        rng.shuffle(items)
        items = items[:batch_size]
        return BatchSpec("train", "train", seed, len(items), items)

    def build_eval_batch(self, env_num: int, split: str, seed: int, **kwargs) -> BatchSpec:
        items = self.get_split_items(split)
        if env_num and env_num < len(items):
            items = items[:env_num]
        return BatchSpec("eval", split, seed, len(items), items)

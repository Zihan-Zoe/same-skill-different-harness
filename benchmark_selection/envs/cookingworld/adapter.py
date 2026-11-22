"""TextWorldExpress 'cookingworld' benchmark adapter.

Thin wrapper over the shared :class:`TextWorldExpressAdapter`: it fixes the game
to ``cookingworld`` and reuses the textworldexpress rollout, dataloader, and prompts.
"""
from __future__ import annotations

from benchmark_selection.envs.textworldexpress.adapter import TextWorldExpressAdapter
from benchmark_selection.envs.textworldexpress.tasks import default_game_params


class CookingworldAdapter(TextWorldExpressAdapter):
    """TextWorldExpress ``cookingworld`` task (shares the textworldexpress backend)."""

    GAME = "cookingworld"

    @property
    def _env_name(self) -> str:
        # Reuse the shared textworldexpress prompts (rollout/diagnostic) for reflect.
        return "textworldexpress"

    def setup(self, cfg: dict) -> None:
        cfg = dict(cfg)
        cfg["game_name"] = self.GAME
        cfg["game_names"] = self.GAME
        if not cfg.get("game_params"):
            cfg["game_params"] = default_game_params(self.GAME)
        super().setup(cfg)

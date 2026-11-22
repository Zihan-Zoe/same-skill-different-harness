"""Rollout harness for TextWorldExpress games."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import re
import threading
import time
from typing import Any

from benchmark_selection.model import chat_target
from benchmark_selection.prompts import load_prompt
from benchmark_selection.envs.textworldexpress.tasks import task_description_fallback

_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL | re.IGNORECASE)
_thread_local = threading.local()


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(text))


def _extract_action(response: str) -> str:
    match = _ACTION_RE.search(response or "")
    if match:
        return match.group(1).strip().strip("`\"'")
    lines = [line.strip().strip("`\"'") for line in (response or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _get_env(max_steps: int, game_name: str, game_params: str):
    from textworld_express import TextWorldExpressEnv

    key = (max_steps, game_name, game_params)
    cached = getattr(_thread_local, "env_cache", None)
    if cached and cached.get("key") == key:
        return cached["env"]
    old = cached.get("env") if cached else None
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
    env = TextWorldExpressEnv(envStepLimit=max_steps)
    env.load(gameName=game_name, gameParams=game_params)
    _thread_local.env_cache = {"key": key, "env": env}
    return env


def _build_system(skill_content: str) -> str:
    skill_section = f"## Skill\n{skill_content.strip()}\n\n" if skill_content.strip() else ""
    return load_prompt("rollout_system", env="textworldexpress").format(skill_section=skill_section)


def _build_user(
    *,
    item: dict,
    observation: str,
    valid_actions: list[str],
    history: list[dict[str, Any]],
    navigation_memory: dict[str, Any] | None = None,
    full_map_text: str = "",
    history_window: int = 0,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
) -> str:
    # history_window <= 0 injects the FULL episode history (no truncation);
    # a positive value keeps only the last N steps.
    recent = history if history_window <= 0 else history[-history_window:]
    history_text = "\n".join(
        f"{step['step']}. action={step['action']!r}; observation={step['observation']}"
        for step in recent
    )
    if not history_text:
        history_text = "(no previous actions)"
    memory_text = ""
    if navigation_memory:
        tried_exits = navigation_memory.get("tried_exits", {})
        observed_exits = navigation_memory.get("observed_exits", {})
        current_room = str(navigation_memory.get("current_room") or "unknown")
        current_tried = sorted(str(action) for action in tried_exits.get(current_room, []))
        current_observed = sorted(str(action) for action in observed_exits.get(current_room, []))
        current_untried = [action for action in current_observed if action not in set(current_tried)]
        room_lines = []
        for room in sorted(observed_exits):
            exits = ", ".join(sorted(observed_exits.get(room, []))) or "(none)"
            tried = ", ".join(sorted(tried_exits.get(room, []))) or "(none)"
            room_lines.append(f"- {room}: observed_exits=[{exits}]; tried_exits=[{tried}]")
        if not room_lines:
            room_lines = ["(no rooms recorded yet)"]
        memory_text = "\n".join([
            f"Current room: {current_room}",
            "Visited rooms: " + (", ".join(navigation_memory.get("visited_rooms", [])) or "(none)"),
            "Untried exits from current room: " + (", ".join(current_untried) or "(none)"),
            "Observed navigation graph:",
            *room_lines,
            "Use this memory only as a record of rooms and exits already observed during this episode.",
        ])
    parts = [
        f"Task: {item.get('task_description') or task_description_fallback(str(item.get('game_name') or 'coin'))}",
        f"Game: {item.get('game_name')} ({item.get('game_params')})",
        f"Observation:\n{observation}",
        "Recent history:\n" + history_text,
        "Valid actions:\n" + "\n".join(f"- {action}" for action in valid_actions),
        "Choose exactly one valid action. Return <think>short reason</think><action>valid action</action>.",
    ]
    if memory_text:
        parts.insert(4, "Structured navigation memory:\n" + memory_text)
    if full_map_text.strip():
        insert_at = 5 if memory_text else 4
        parts.insert(insert_at, "Full map context:\n" + full_map_text.strip())
    if diagnostic_mode and diagnostic_instruction.strip():
        parts.append(f"Training readout:\n{diagnostic_instruction.strip()}")
    return "\n\n".join(parts)


def _choose_executable_action(model_action: str, valid_actions: list[str]) -> tuple[str, bool]:
    if not valid_actions:
        return model_action, False
    by_norm = {_normalise(action): action for action in valid_actions}
    norm = _normalise(model_action)
    if norm in by_norm:
        return by_norm[norm], True
    if "look around" in by_norm:
        return by_norm["look around"], False
    return sorted(valid_actions)[0], False


_ROOM_RE = re.compile(r"\bYou are in (?:the )?([^.\n]+)\.", re.IGNORECASE)


def _parse_room_name(observation: str) -> str:
    match = _ROOM_RE.search(observation or "")
    if match:
        return match.group(1).strip()
    first_line = str(observation or "").strip().splitlines()[0:1]
    return first_line[0].strip() if first_line else "unknown"


def _room_signature(observation: str, valid_actions: list[str]) -> str:
    exits = [action for action in valid_actions if action.startswith("move ")]
    text = _normalise(observation)
    return json.dumps({"observation": text, "exits": sorted(exits)}, sort_keys=True)


def _move_actions(valid_actions: list[str]) -> list[str]:
    return sorted(action for action in valid_actions if action.startswith("move "))


def _update_navigation_memory(
    memory: dict[str, Any],
    *,
    observation: str,
    valid_actions: list[str],
    action: str | None = None,
) -> str:
    room = _parse_room_name(observation)
    memory.setdefault("visited_rooms", [])
    memory.setdefault("observed_exits", {})
    memory.setdefault("tried_exits", {})
    if room not in memory["visited_rooms"]:
        memory["visited_rooms"].append(room)
    memory["current_room"] = room
    memory["observed_exits"].setdefault(room, [])
    for move in _move_actions(valid_actions):
        if move not in memory["observed_exits"][room]:
            memory["observed_exits"][room].append(move)
    memory["tried_exits"].setdefault(room, [])
    if action and action.startswith("move ") and action not in memory["tried_exits"][room]:
        memory["tried_exits"][room].append(action)
    return room


def _state_snapshot(
    *,
    observation: str,
    infos: dict[str, Any],
    path: list[str],
    room_id: str,
) -> dict[str, Any]:
    valid_actions = sorted(str(action) for action in infos.get("validActions", []))
    has_coin = "take coin" in {_normalise(action) for action in valid_actions}
    if not has_coin:
        has_coin = bool(re.search(r"\bcoin\b", observation or "", re.IGNORECASE))
    return {
        "room_id": room_id,
        "room_name": _parse_room_name(observation),
        "observation": observation,
        "valid_actions": valid_actions,
        "move_actions": _move_actions(valid_actions),
        "path_from_start": path,
        "has_coin": has_coin,
        "score": float(infos.get("score", 0.0) or 0.0),
        "tasksuccess": bool(infos.get("tasksuccess")),
    }


def _collect_world_state(
    env: Any,
    *,
    initial_observation: str,
    initial_infos: dict[str, Any],
    max_nodes: int = 256,
) -> dict[str, Any]:
    """Discover the deterministic room graph without changing the live rollout env."""

    env_cls = env.__class__
    rooms: dict[str, dict[str, Any]] = {}
    signature_to_id: dict[str, str] = {}
    transitions: list[dict[str, Any]] = []
    queue: list[tuple[str, dict[str, Any], str, dict[str, Any], list[str]]] = []

    def _room_id(observation: str, valid_actions: list[str]) -> tuple[str, str]:
        signature = _room_signature(observation, valid_actions)
        if signature not in signature_to_id:
            signature_to_id[signature] = f"room_{len(signature_to_id):03d}"
        return signature_to_id[signature], signature

    initial_valid = sorted(str(action) for action in initial_infos.get("validActions", []))
    start_id, start_sig = _room_id(initial_observation, initial_valid)
    rooms[start_id] = _state_snapshot(
        observation=initial_observation,
        infos=initial_infos,
        path=[],
        room_id=start_id,
    )
    rooms[start_id]["signature"] = start_sig
    rooms[start_id]["exits"] = {}
    queue.append((start_id, env.serialize(), initial_observation, initial_infos, []))

    visited: set[str] = {start_sig}
    while queue and len(rooms) < max_nodes:
        room_id, state, observation, infos, path = queue.pop(0)
        valid_actions = sorted(str(action) for action in infos.get("validActions", []))
        rooms.setdefault(room_id, {}).setdefault("exits", {})

        for action in _move_actions(valid_actions):
            clone = None
            try:
                clone = env_cls.deserialize(state)
                next_obs, reward, done, next_infos = clone.step(action)
                next_valid = sorted(str(a) for a in next_infos.get("validActions", []))
                next_id, next_sig = _room_id(next_obs, next_valid)
                transition = {
                    "from": room_id,
                    "action": action,
                    "to": next_id,
                    "reward": reward,
                    "done": bool(done),
                    "score": float(next_infos.get("score", 0.0) or 0.0),
                }
                transitions.append(transition)
                rooms[room_id]["exits"][action] = next_id
                if next_sig not in visited:
                    visited.add(next_sig)
                    snapshot = _state_snapshot(
                        observation=next_obs,
                        infos=next_infos,
                        path=path + [action],
                        room_id=next_id,
                    )
                    snapshot["signature"] = next_sig
                    snapshot["exits"] = {}
                    rooms[next_id] = snapshot
                    if not done:
                        queue.append((next_id, clone.serialize(), next_obs, next_infos, path + [action]))
            except Exception as exc:  # noqa: BLE001
                transitions.append({
                    "from": room_id,
                    "action": action,
                    "to": None,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            finally:
                if clone is not None:
                    try:
                        clone.close()
                    except Exception:
                        pass

    coin_rooms = [
        {"room_id": room_id, "room_name": room["room_name"], "path_from_start": room["path_from_start"]}
        for room_id, room in rooms.items()
        if room.get("has_coin")
    ]
    start_room = rooms.get(start_id, {})
    return {
        "start": {
            "room_id": start_id,
            "room_name": start_room.get("room_name", "unknown"),
            "observation": initial_observation,
            "valid_actions": initial_valid,
        },
        "coin_locations": coin_rooms,
        "coin_location": coin_rooms[0] if coin_rooms else None,
        "rooms": rooms,
        "transitions": transitions,
        "num_discovered_rooms": len(rooms),
        "discovery_truncated": bool(queue),
        "note": (
            "Map is discovered by deterministic BFS over valid move actions from the same "
            "seed/params. It records observable room states and the first room where the coin "
            "is visible/takeable."
        ),
    }


def _load_json_file(path: str) -> dict[str, Any] | None:
    if not path:
        return None
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        row = json.load(f)
    return row if isinstance(row, dict) else None


def _map_summary_from_world(world_state: dict[str, Any]) -> dict[str, Any]:
    return {
        "start_location": world_state.get("start"),
        "coin_location": world_state.get("coin_location"),
        "coin_locations": world_state.get("coin_locations"),
        "goal_locations": world_state.get("coin_locations"),
        "num_discovered_rooms": world_state.get("num_discovered_rooms"),
        "discovery_truncated": world_state.get("discovery_truncated"),
    }


def _format_full_map_context(world_state: dict[str, Any]) -> str:
    rooms = world_state.get("rooms", {}) if isinstance(world_state, dict) else {}
    if not rooms:
        return ""
    start = world_state.get("start") or {}
    lines = [
        "This is the complete room graph for this episode.",
        "It does not reveal hidden goal/object locations.",
        f"Start room: {start.get('room_name', 'unknown')}",
        "Complete room graph:",
    ]
    for room_id, room in sorted(rooms.items(), key=lambda kv: str(kv[1].get("room_name") or kv[0])):
        room_name = str(room.get("room_name") or room_id)
        exits = room.get("exits") or {}
        if exits:
            exit_parts = []
            for action, target_id in sorted(exits.items()):
                target = rooms.get(target_id, {}) if target_id in rooms else {}
                target_name = target.get("room_name") or target_id
                exit_parts.append(f"{action} -> {target_name}")
            exit_text = "; ".join(exit_parts)
        else:
            exit_text = "(no movement exits)"
        marker = " [START]" if room_id == start.get("room_id") else ""
        lines.append(f"- {room_name}{marker}: {exit_text}")
    lines.append(
        "Use the full map to plan efficient exploration, but still choose only one currently valid action."
    )
    return "\n".join(lines)


def process_one(
    item: dict,
    out_root: str,
    skill_content: str,
    *,
    max_steps: int = 15,
    exec_timeout: int = 120,
    max_completion_tokens: int = 16384,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    save_world_state: bool = False,
    structured_memory: bool = False,
    full_map_context: bool = False,
    history_window: int = 0,
) -> dict:
    item_id = str(item["id"])
    pred_dir = os.path.join(out_root, "predictions", _safe_id(item_id))
    os.makedirs(pred_dir, exist_ok=True)

    result = {
        "id": item_id,
        "task_type": item.get("task_type", item.get("game_name", "coin")),
        "game_name": item.get("game_name", "coin"),
        "game_params": item.get("game_params", ""),
        "game_fold": item.get("game_fold", ""),
        "game_seed": item.get("game_seed"),
        "hard": 0,
        "soft": 0.0,
        "score": 0.0,
        "n_turns": 0,
        "invalid_actions": 0,
        "invalid_action_rate": 0.0,
        "agent_ok": False,
        "fail_reason": "",
    }
    conversation: list[dict[str, Any]] = []
    world_state: dict[str, Any] | None = None
    system = _build_system(skill_content)
    user_prompt = ""

    try:
        game_name = str(item.get("game_name") or "coin")
        game_params = str(item.get("game_params") or "")
        env = _get_env(max_steps=max_steps, game_name=game_name, game_params=game_params)
        obs, infos = env.reset(
            seed=int(item.get("game_seed")),
            gameFold=str(item.get("game_fold") or "test"),
            generateGoldPath=True,
        )
        task_description = env.getTaskDescription()
        item["task_description"] = task_description
        result["task_description"] = task_description
        result["generation_properties"] = env.getGenerationProperties()
        try:
            result["gold_path"] = list(env.getGoldActionSequence())
        except Exception:
            result["gold_path"] = []
        map_path = str(item.get("map_path") or "")
        map_svg_path = str(item.get("map_svg_path") or "")
        cached_world = _load_json_file(map_path)
        if cached_world:
            world_state = cached_world
            result["map_path"] = map_path
            if map_svg_path:
                result["map_svg_path"] = map_svg_path
            result.update(_map_summary_from_world(cached_world))
        else:
            valid_actions = sorted(str(action) for action in infos.get("validActions", []))
            result["start_location"] = {
                "room_id": None,
                "room_name": _parse_room_name(obs),
                "observation": obs,
                "valid_actions": valid_actions,
            }

        if save_world_state or full_map_context:
            try:
                if not world_state:
                    world_state = _collect_world_state(
                        env,
                        initial_observation=obs,
                        initial_infos=infos,
                    )
                if save_world_state:
                    result["world_state_path"] = "world_state.json"
                result.update(_map_summary_from_world(world_state))
            except Exception as exc:  # noqa: BLE001
                world_state = {"error": f"{type(exc).__name__}: {exc}"}
                if save_world_state:
                    result["world_state_path"] = "world_state.json"
                result["world_state_error"] = world_state["error"]
        full_map_text = _format_full_map_context(world_state or {}) if full_map_context else ""

        history: list[dict[str, Any]] = []
        navigation_memory: dict[str, Any] = {}
        score = 0.0
        done = False
        for step in range(1, max_steps + 1):
            valid_actions = sorted(str(action) for action in infos.get("validActions", []))
            if structured_memory:
                _update_navigation_memory(
                    navigation_memory,
                    observation=obs,
                    valid_actions=valid_actions,
                )
            user_prompt = _build_user(
                item=item,
                observation=obs,
                valid_actions=valid_actions,
                history=history,
                navigation_memory=navigation_memory if structured_memory else None,
                full_map_text=full_map_text,
                history_window=history_window,
                diagnostic_mode=diagnostic_mode,
                diagnostic_instruction=diagnostic_instruction,
            )
            response, _ = chat_target(
                system=system,
                user=user_prompt,
                max_completion_tokens=max_completion_tokens,
                retries=5,
                stage="rollout",
                timeout=exec_timeout,
            )
            model_action = _extract_action(response)
            action, valid = _choose_executable_action(model_action, valid_actions)
            if not valid:
                result["invalid_actions"] += 1
            if structured_memory:
                _update_navigation_memory(
                    navigation_memory,
                    observation=obs,
                    valid_actions=valid_actions,
                    action=action,
                )
            next_obs, reward, done, infos = env.step(action)
            score = float(infos.get("score", score) or 0.0)
            step_row = {
                "step": step,
                "observation": obs,
                "valid_actions": valid_actions,
                "response": response,
                "model_action": model_action,
                "action": action,
                "action_was_valid": valid,
                "reward": reward,
                "score": score,
                "done": done,
                "next_observation": next_obs,
            }
            conversation.append(step_row)
            history.append({
                "step": step,
                "action": action,
                "observation": next_obs,
            })
            obs = next_obs
            if structured_memory:
                next_valid_actions = sorted(str(action) for action in infos.get("validActions", []))
                _update_navigation_memory(
                    navigation_memory,
                    observation=obs,
                    valid_actions=next_valid_actions,
                )
            if done:
                break

        result["agent_ok"] = True
        result["score"] = score
        result["soft"] = max(0.0, min(score, 1.0))
        result["hard"] = int(score >= 1.0 or bool(infos.get("tasksuccess")))
        result["n_turns"] = len(conversation)
        result["invalid_action_rate"] = (
            result["invalid_actions"] / result["n_turns"] if result["n_turns"] else 0.0
        )
        if not result["hard"]:
            result["fail_reason"] = (
                f"score={score:.3f}; steps={result['n_turns']}; "
                f"invalid_actions={result['invalid_actions']}"
            )
    except Exception as exc:  # noqa: BLE001
        result["fail_reason"] = f"error: {type(exc).__name__}: {exc}"

    with open(os.path.join(pred_dir, "target_system_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(system)
    with open(os.path.join(pred_dir, "target_user_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(user_prompt)
    with open(os.path.join(pred_dir, "conversation.json"), "w", encoding="utf-8") as f:
        json.dump(conversation, f, ensure_ascii=False, indent=2)
    if save_world_state:
        with open(os.path.join(pred_dir, "world_state.json"), "w", encoding="utf-8") as f:
            json.dump(world_state or {}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(pred_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def run_batch(
    *,
    items: list[dict],
    out_root: str,
    skill_content: str,
    max_steps: int = 15,
    exec_timeout: int = 120,
    workers: int = 4,
    max_completion_tokens: int = 16384,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    save_world_state: bool = False,
    structured_memory: bool = False,
    full_map_context: bool = False,
    history_window: int = 0,
    task_timeout: int = 600,
) -> list[dict]:
    os.makedirs(out_root, exist_ok=True)
    results_path = os.path.join(out_root, "results.jsonl")
    done_ids: set[str] = set()
    results: list[dict] = []
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done_ids.add(str(row.get("id")))
                results.append(row)

    pending = [item for item in items if str(item.get("id")) not in done_ids]
    total = len(results) + len(pending)
    completed = len(results)
    correct = sum(1 for row in results if row.get("hard"))
    if results:
        print(f"    [rollout] resuming: {completed}/{total} already done", flush=True)

    def _timeout_result(item: dict) -> dict:
        return {
            "id": str(item.get("id")),
            "task_type": item.get("task_type", item.get("game_name", "coin")),
            "game_name": item.get("game_name", "coin"),
            "game_params": item.get("game_params", ""),
            "hard": 0,
            "soft": 0.0,
            "score": 0.0,
            "n_turns": 0,
            "invalid_actions": 0,
            "invalid_action_rate": 0.0,
            "agent_ok": False,
            "fail_reason": f"task-timeout-{task_timeout}s",
        }

    started_at: dict[str, float] = {}

    def _run_one(item: dict) -> dict:
        started_at[str(item["id"])] = time.time()
        return process_one(
            item,
            out_root,
            skill_content,
            max_steps=max_steps,
            exec_timeout=exec_timeout,
            max_completion_tokens=max_completion_tokens,
            diagnostic_mode=diagnostic_mode,
            diagnostic_instruction=diagnostic_instruction,
            save_world_state=save_world_state,
            structured_memory=structured_memory,
            full_map_context=full_map_context,
            history_window=history_window,
        )

    with open(results_path, "a", encoding="utf-8") as outf:
        ex = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        try:
            futs = {ex.submit(_run_one, item): item for item in pending}
            pending_futs = set(futs)
            while pending_futs:
                done, _ = wait(pending_futs, timeout=5, return_when=FIRST_COMPLETED)
                now = time.time()
                timed_out = [
                    fut for fut in pending_futs - done
                    if str(futs[fut]["id"]) in started_at
                    and now - started_at[str(futs[fut]["id"])] >= task_timeout
                ]
                for fut in done:
                    pending_futs.remove(fut)
                    item = futs[fut]
                    try:
                        row = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        row = _timeout_result(item)
                        row["fail_reason"] = f"unexpected: {type(exc).__name__}: {exc}"
                    results.append(row)
                    completed += 1
                    correct += int(bool(row.get("hard")))
                    print(
                        f"    [rollout] {completed}/{total} "
                        f"(acc={correct / completed:.3f}) id={row['id']} "
                        f"hard={row.get('hard')} steps={row.get('n_turns')}",
                        flush=True,
                    )
                    outf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    outf.flush()
                for fut in timed_out:
                    pending_futs.remove(fut)
                    fut.cancel()
                    row = _timeout_result(futs[fut])
                    results.append(row)
                    completed += 1
                    print(
                        f"    [rollout] {completed}/{total} "
                        f"(acc={correct / completed:.3f}) id={row['id']} TIMEOUT",
                        flush=True,
                    )
                    outf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    outf.flush()
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
    return results

"""Estimate state values after a finished episode using a caller-supplied critic."""

import re
import zlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from .credit import CreditHistory, TurnCredit, decision_turns, turn_credit


@dataclass(frozen=True)
class Episode:
    """The environment supplies executed actions, resulting observations, and return."""

    task: str
    task_type: str
    initial_observation: str
    steps: Sequence[tuple[str, str]]
    valid: Sequence[bool]
    reward: float
    terminal_reason: str
    max_steps: int
    reward_description: str = "The terminal task score, normalized to [0, 1]."


@dataclass(frozen=True)
class CriticReply:
    text: str
    prompt_truncated: bool = False


_VALUE_LINE = re.compile(
    r"(?m)^[ \t>*`-]*C_(\d+)[ \t]*[=:][ \t]*([0-9]+(?:\.[0-9]+)?|\.[0-9]+)[ \t*`]*$"
)


def parse_values(text: str, turns: int) -> list[float] | None:
    """Read the last complete ordered block of C_0 through C_T."""
    _, marker, answer = text.rpartition("</think>")
    if not marker:
        if "<think>" in text:
            return None
        answer = text
    block = _VALUE_LINE.findall(answer)[-(turns + 1):]
    try:
        if [int(index) for index, _ in block] != list(range(turns + 1)):
            return None
        values = [float(value) for _, value in block]
    except ValueError:
        return None
    return values if all(0 <= value <= 1 for value in values) else None


def build_prompt(episode: Episode, baseline: float) -> str:
    """Render the hindsight prompt from an episode without student reasoning."""
    if len(episode.steps) != len(episode.valid):
        raise ValueError("Actions, observations, and validity flags must align")
    turns = decision_turns(episode.valid)
    if not 2 <= turns <= episode.max_steps:
        raise ValueError("The critic requires two or more decision turns within the step budget")
    steps = "\n".join(
        f"Step {k}: Action: {action or '(none)'}. Observation: {observation}"
        for k, (action, observation) in enumerate(episode.steps[:turns], 1)
    )
    return f"""You are reviewing a finished episode of an agent interacting with an environment.
Task: {episode.task}
Initial observation: {episode.initial_observation}
The agent may take at most {episode.max_steps} steps. The episode can also end early.
Score definition: {episode.reward_description}
The agent's typical terminal score on tasks of this type is {baseline:.0%}.
Execution record ({turns} steps, actions and environment observations only):
{steps}
Outcome: {episode.terminal_reason} Terminal score: {episode.reward:.6g}.

For every k from 0 to {turns}, estimate C_k, the expected terminal score if the same agent keeps acting at its usual level from the state right after step k. C_0 refers to the initial state.
- Judge the state itself: what has already been accomplished, what remains, and how much of the episode remains. Do not reward or punish luck.
- Use the observed outcome to understand which steps mattered. C_k describes the state after step k, not the final result.
- First list every task requirement and check it against the execution record.
- Only changes to task-relevant state count as progress. Search and movement count when they reveal information the agent uses later.
- A step that undoes earlier progress is a regression.

Give your final answer as exactly {turns + 1} lines, from C_0 to C_{turns}, each of the form "C_k = x" with x in [0, 1]. Output nothing after those lines."""


async def assign_episode_credit(
    episode: Episode,
    history: CreditHistory,
    batch: int,
    episode_id: str,
    generate: Callable[..., Awaitable[CriticReply]],
    *,
    max_tokens: int = 10240,
) -> TurnCredit:
    """Score, normalize and report one finished episode.

    The async generate callback receives the plain prompt and sampling keyword
    arguments. It can apply the model's chat template and report prompt
    truncation. Generation exceptions propagate to the rollout coordinator.
    """
    if len(episode.steps) != len(episode.valid):
        raise ValueError("Actions, observations, and validity flags must align")
    turns = decision_turns(episode.valid)
    stats = history.snapshot(batch)
    baseline = stats.baselines[episode.task_type]
    values = None
    if turns >= 2:
        prompt = build_prompt(episode, baseline)
        seed = zlib.crc32(f"{batch}|{episode_id}".encode())
        for attempt in range(2):
            reply = await generate(
                prompt, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                max_tokens=max_tokens, seed=seed + 1000 * attempt,
            )
            if not reply.prompt_truncated:
                values = parse_values(reply.text, turns)
                if values is not None:
                    break
    credit = turn_credit(values, baseline, episode.reward, episode.valid, stats.scale)
    history.report(batch, episode_id, episode.task_type, episode.reward, credit)
    return credit

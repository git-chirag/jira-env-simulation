"""Thread-safe, process-local storage for REST episode resources.

Training rollouts create environments directly and do not use this registry.
The store exists for deployed HTTP clients that must address several independent
episodes by id. A production multi-worker deployment would replace it with
shared storage such as Redis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from time import monotonic
from uuid import uuid4

try:
    from ..models import JiraTaskAction, JiraTaskObservation, JiraTaskState
    from .jira_environment import JiraTaskEnvironment
except ImportError:
    from models import JiraTaskAction, JiraTaskObservation, JiraTaskState
    from server.jira_environment import JiraTaskEnvironment


# Step metadata that names the environment's preferred ticket. Training code reads
# it in-process, but a neutral API client must not receive it.
HINT_METADATA_KEYS = frozenset(
    {"focus_ticket_id", "focus_priority", "selected_recommended_ticket"}
)


class EpisodeNotFoundError(KeyError):
    """Raised when an episode does not exist or has expired."""


class EpisodeCapacityError(RuntimeError):
    """Raised when the in-memory episode store is at capacity."""


@dataclass
class EpisodeRecord:
    """Environment plus lifecycle metadata and its per-episode step lock."""

    environment: JiraTaskEnvironment
    created_at: float
    last_accessed_at: float
    observation_mode: str = "neutral"
    lock: RLock = field(default_factory=RLock)


class EpisodeStore:
    """Thread-safe in-memory registry of isolated Jira environment episodes."""

    def __init__(self, ttl_seconds: int = 3600, max_episodes: int = 1000) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_episodes = max_episodes
        self._episodes: dict[str, EpisodeRecord] = {}
        self._lock = RLock()

    def create(
        self,
        task_id: str,
        seed: int | None = None,
        observation_mode: str = "neutral",
    ) -> tuple[str, JiraTaskObservation]:
        """Allocate and reset a new isolated environment under a random id."""

        now = monotonic()
        with self._lock:
            self._remove_expired(now)
            if len(self._episodes) >= self.max_episodes:
                raise EpisodeCapacityError("Episode capacity reached; retry after an episode expires.")

            episode_id = uuid4().hex
            environment = JiraTaskEnvironment()
            observation = environment.reset(
                seed=seed,
                episode_id=episode_id,
                task_id=task_id,
                observation_mode=observation_mode,
            )
            self._episodes[episode_id] = EpisodeRecord(
                environment=environment,
                created_at=now,
                last_accessed_at=now,
                observation_mode=observation_mode,
            )
        return episode_id, observation

    def step(self, episode_id: str, action: JiraTaskAction) -> JiraTaskObservation:
        """Serialize mutations within one episode while allowing others to run."""

        record = self._get_record(episode_id)
        with record.lock:
            result = record.environment.step(action)
            record.last_accessed_at = monotonic()
        if record.observation_mode == "neutral":
            result.metadata = {
                key: value
                for key, value in (result.metadata or {}).items()
                if key not in HINT_METADATA_KEYS
            }
        return result

    def state(self, episode_id: str) -> JiraTaskState:
        record = self._get_record(episode_id)
        with record.lock:
            record.last_accessed_at = monotonic()
            return record.environment.state

    def delete(self, episode_id: str) -> None:
        with self._lock:
            if self._episodes.pop(episode_id, None) is None:
                raise EpisodeNotFoundError(episode_id)

    def _get_record(self, episode_id: str) -> EpisodeRecord:
        now = monotonic()
        with self._lock:
            self._remove_expired(now)
            record = self._episodes.get(episode_id)
            if record is None:
                raise EpisodeNotFoundError(episode_id)
            record.last_accessed_at = now
            return record

    def _remove_expired(self, now: float) -> None:
        """Lazily reclaim inactive episodes whenever the registry is accessed."""

        expired = [
            episode_id
            for episode_id, record in self._episodes.items()
            if now - record.last_accessed_at >= self.ttl_seconds
        ]
        for episode_id in expired:
            del self._episodes[episode_id]

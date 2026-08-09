"""FastAPI application for the Jira environment."""

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi.responses import HTMLResponse

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import (
        JiraEpisodeStepRequest,
        JiraResetRequest,
        JiraStepRequest,
        JiraTaskAction,
        JiraTaskObservation,
    )
    from ..tasks.definitions import TASKS
    from .episode_store import EpisodeCapacityError, EpisodeNotFoundError, EpisodeStore
    from .jira_environment import JiraTaskEnvironment
except (ModuleNotFoundError, ImportError):
    from models import (
        JiraEpisodeStepRequest,
        JiraResetRequest,
        JiraStepRequest,
        JiraTaskAction,
        JiraTaskObservation,
    )
    from tasks.definitions import TASKS
    from server.episode_store import EpisodeCapacityError, EpisodeNotFoundError, EpisodeStore
    from server.jira_environment import JiraTaskEnvironment


app = create_app(
    JiraTaskEnvironment,
    JiraTaskAction,
    JiraTaskObservation,
    env_name="jira-env",
    max_concurrent_envs=10,
)


def _remove_generated_route(path: str) -> None:
    app.router.routes = [
        route for route in app.router.routes
        if getattr(route, "path", None) != path
    ]


_remove_generated_route("/state")
_remove_generated_route("/ws")
_remove_generated_route("/step")
_remove_generated_route("/reset")

router = APIRouter()
episode_store = EpisodeStore()


def _render_task_cards() -> str:
    cards: list[str] = []
    reference_scores = {
        "easy": "0.650",
        "medium": "0.481",
        "hard": "0.373",
    }
    for task_id, definition in TASKS.items():
        cards.append(
            f"""
            <article class="task-card">
              <div class="task-header">
                <h3>{task_id.title()}</h3>
                <span>{len(definition["steps"])} step budget</span>
              </div>
              <p>{definition["description"]}</p>
              <div class="task-metric">
                <strong>Latest local baseline</strong>
                <span>{reference_scores.get(task_id, "n/a")}</span>
              </div>
            </article>
            """
        )
    return "\n".join(cards)


@router.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>Jira Env Simulation</title>
      <style>
        :root {{
          --bg: #f4f1e8;
          --panel: #fffaf1;
          --ink: #1d2a33;
          --muted: #5f6b72;
          --accent: #0b6e4f;
          --accent-soft: #dff3ea;
          --line: #d9d2c5;
        }}
        * {{ box-sizing: border-box; }}
        body {{
          margin: 0;
          font-family: Georgia, "Times New Roman", serif;
          color: var(--ink);
          background:
            radial-gradient(circle at top left, #fff4cf 0, transparent 28%),
            linear-gradient(135deg, #f7f2e7 0%, #eef3ea 100%);
        }}
        .shell {{
          max-width: 1080px;
          margin: 0 auto;
          padding: 32px 20px 48px;
        }}
        .hero {{
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 24px;
          padding: 28px;
          box-shadow: 0 18px 40px rgba(35, 46, 56, 0.08);
        }}
        .eyebrow {{
          display: inline-block;
          margin-bottom: 12px;
          padding: 6px 12px;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          font-size: 13px;
          letter-spacing: 0.04em;
          text-transform: uppercase;
        }}
        h1 {{
          margin: 0;
          font-size: clamp(32px, 6vw, 58px);
          line-height: 0.95;
        }}
        .lede {{
          max-width: 720px;
          margin: 16px 0 0;
          font-size: 18px;
          line-height: 1.5;
          color: var(--muted);
        }}
        .metrics, .task-grid, .endpoint-grid {{
          display: grid;
          gap: 16px;
          margin-top: 24px;
        }}
        .narrative-grid {{
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
          gap: 16px;
          margin-top: 24px;
        }}
        .metrics {{
          grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        }}
        .metric, .task-card, .endpoint, .narrative-card {{
          background: rgba(255, 255, 255, 0.82);
          border: 1px solid var(--line);
          border-radius: 18px;
          padding: 18px;
        }}
        .metric strong, .task-header h3, .narrative-card strong {{
          display: block;
          font-size: 18px;
        }}
        .metric span, .task-card p, .endpoint p, .narrative-card p, .narrative-card li {{
          color: var(--muted);
          line-height: 1.45;
        }}
        .narrative-card ul {{
          margin: 12px 0 0;
          padding-left: 18px;
        }}
        .difficulty-row {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          margin-top: 12px;
          padding-top: 12px;
          border-top: 1px solid var(--line);
        }}
        .difficulty-tag {{
          display: inline-block;
          padding: 4px 10px;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          font-size: 12px;
          text-transform: uppercase;
          letter-spacing: 0.04em;
        }}
        .task-grid {{
          grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
        }}
        .task-header {{
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 12px;
        }}
        .task-metric {{
          display: flex;
          justify-content: space-between;
          margin-top: 16px;
          padding-top: 12px;
          border-top: 1px solid var(--line);
        }}
        .endpoint-grid {{
          grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        }}
        code {{
          font-family: "Courier New", monospace;
          font-size: 14px;
          color: var(--accent);
        }}
        a {{
          color: var(--accent);
          text-decoration: none;
        }}
      </style>
    </head>
    <body>
      <main class="shell">
        <section class="hero">
          <div class="eyebrow">OpenEnv Space</div>
          <h1>Jira Env Simulation</h1>
          <p class="lede">
            A read-only Hugging Face Space dashboard for an OpenEnv-compatible Jira workflow benchmark.
            Agents must prioritize urgent tickets, respect dependencies, and resolve work efficiently under SLA pressure.
          </p>

          <div class="metrics">
            <div class="metric">
              <strong>Status</strong>
              <span>Running and ready for evaluation</span>
            </div>
            <div class="metric">
              <strong>Supported actions</strong>
              <span><code>assign_ticket</code>, <code>start_work</code>, <code>resolve_ticket</code>, <code>change_priority</code>, <code>add_comment</code></span>
            </div>
            <div class="metric">
              <strong>API</strong>
              <span><a href="/docs">Interactive docs</a> and standard <code>/reset</code>, <code>/step</code>, <code>/state</code> endpoints</span>
            </div>
          </div>

          <div class="task-grid">
            {_render_task_cards()}
          </div>

          <div class="narrative-grid">
            <section class="narrative-card">
              <strong>Difficulty Ladder</strong>
              <p>The benchmark increases difficulty by queue size, workflow burden, and dependency handling rather than by random hidden rules.</p>
              <div class="difficulty-row">
                <span class="difficulty-tag">Easy</span>
                <span>Single urgent ticket, visible backlog, clean 3-step workflow</span>
              </div>
              <div class="difficulty-row">
                <span class="difficulty-tag">Medium</span>
                <span>Mixed queue with several follow-up tickets that must be cleared efficiently</span>
              </div>
              <div class="difficulty-row">
                <span class="difficulty-tag">Hard</span>
                <span>Crowded queue with blockers, dependency clearing, and longer operational trajectory</span>
              </div>
            </section>

            <section class="narrative-card">
              <strong>What Strong Agents Do</strong>
              <p>High-performing agents look operationally disciplined, not merely API-compliant.</p>
              <ul>
                <li>Assign the highest-priority ready ticket first.</li>
                <li>Move assigned work into active status before resolving it.</li>
                <li>Clear blockers before attempting dependent follow-up work.</li>
                <li>Avoid wasting steps on low-value comments or unnecessary reprioritization.</li>
              </ul>
            </section>

            <section class="narrative-card">
              <strong>How To Read The Scores</strong>
              <p>The displayed values are latest local baseline trajectory means, not abstract difficulty ratings.</p>
              <ul>
                <li>Higher scores indicate cleaner workflow progression and fewer wasted steps.</li>
                <li>Lower hard-task scores are expected because the queue is larger and more operationally constrained.</li>
                <li>All step rewards are clipped into the validator-safe range of <code>0.01</code> to <code>0.99</code>.</li>
              </ul>
            </section>
          </div>

          <div class="endpoint-grid">
            <section class="endpoint">
              <strong><code>POST /reset</code></strong>
              <p>Starts an isolated task episode and returns its ID and first Jira observation.</p>
            </section>
            <section class="endpoint">
              <strong><code>POST /step</code></strong>
              <p>Applies one workflow action to the explicitly identified episode.</p>
            </section>
            <section class="endpoint">
              <strong><code>GET /state</code></strong>
              <p>Returns state for the supplied <code>episode_id</code> without affecting other agents.</p>
            </section>
            <section class="endpoint">
              <strong><code>GET /docs</code></strong>
              <p>FastAPI documentation for manual testing and quick API inspection.</p>
            </section>
          </div>
        </section>
      </main>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


def _episode_not_found(episode_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Episode '{episode_id}' does not exist or has expired.",
    )


def _create_episode(payload: JiraResetRequest) -> dict[str, Any]:
    try:
        episode_id, observation = episode_store.create(payload.task_id, seed=payload.seed)
    except EpisodeCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    scenario_seed = (observation.metadata or {}).get("seed")
    return {
        "episode_id": episode_id,
        "seed": scenario_seed,
        "observation": {
            "text": observation.text,
            "task_id": observation.task_id,
        },
        "reward": 0.0,
        "done": False,
        "info": {
            "episode_id": episode_id,
            "task_id": observation.task_id,
            "seed": scenario_seed,
        },
    }


def _step_episode(episode_id: str, action: JiraTaskAction) -> dict[str, Any]:
    try:
        result = episode_store.step(episode_id, action)
    except EpisodeNotFoundError as exc:
        raise _episode_not_found(episode_id) from exc
    return {
        "episode_id": episode_id,
        "observation": {
            "text": result.text,
            "task_id": result.task_id,
        },
        "reward": result.reward,
        "done": result.done,
        "info": {"episode_id": episode_id, **(result.metadata or {})},
    }


def _get_episode_state(episode_id: str) -> dict[str, Any]:
    try:
        state_value = episode_store.state(episode_id)
    except EpisodeNotFoundError as exc:
        raise _episode_not_found(episode_id) from exc
    state_payload = (
        state_value.model_dump()
        if hasattr(state_value, "model_dump")
        else state_value.dict()
    )
    return {**state_payload, "episode_id": episode_id}


@router.post("/episodes", status_code=status.HTTP_201_CREATED)
def create_episode(payload: JiraResetRequest) -> dict[str, Any]:
    """Create an isolated Jira episode resource."""
    return _create_episode(payload)


@router.get("/episodes/{episode_id}")
def get_episode(episode_id: str) -> dict[str, Any]:
    """Return one episode's current state."""
    return _get_episode_state(episode_id)


@router.post("/episodes/{episode_id}/steps")
def step_episode(episode_id: str, payload: JiraStepRequest) -> dict[str, Any]:
    """Apply an action to one isolated episode."""
    return _step_episode(episode_id, payload.action)


@router.delete("/episodes/{episode_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_episode(episode_id: str) -> Response:
    """Explicitly release an episode before its inactivity timeout."""
    try:
        episode_store.delete(episode_id)
    except EpisodeNotFoundError as exc:
        raise _episode_not_found(episode_id) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/reset")
def reset(payload: JiraResetRequest) -> dict[str, Any]:
    """OpenEnv-compatible alias for creating an episode."""
    return _create_episode(payload)


@router.get("/state")
def get_state(episode_id: str = Query(...)) -> dict[str, Any]:
    """OpenEnv-compatible alias for reading an episode resource."""
    return _get_episode_state(episode_id)


@router.post("/step")
def step(payload: JiraEpisodeStepRequest) -> dict[str, Any]:
    """OpenEnv-compatible step endpoint with an explicit episode id."""
    return _step_episode(payload.episode_id, payload.action)


app.include_router(router)


def main():
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        python -m jira_env_simulation.server.app

    The bundled episode store is process-local, so run one Uvicorn worker.
    Horizontal deployments should replace EpisodeStore with shared storage.
    """
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

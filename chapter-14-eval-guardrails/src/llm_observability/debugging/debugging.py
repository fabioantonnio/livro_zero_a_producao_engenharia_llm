"""
Debugging distribuído: Traces, Logs, Replay, Time-travel
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime
import uuid
import time


@dataclass
class TraceEvent:
    timestamp: datetime
    event_type: str
    component: str
    input: Dict
    output: Dict
    duration_ms: float
    success: bool
    error: str = ""
    metadata: Dict = field(default_factory=dict)


@dataclass
class TraceSession:
    session_id: str
    user_id: str
    query: str
    start_time: datetime
    end_time: datetime = None
    events: List[TraceEvent] = field(default_factory=list)
    final_answer: str = ""
    status: str = "running"


class TraceStore:
    def __init__(self):
        self.sessions: Dict[str, TraceSession] = {}

    def start_session(self, user_id: str, query: str) -> str:
        session_id = str(uuid.uuid4())[:8]
        session = TraceSession(
            session_id=session_id,
            user_id=user_id,
            query=query,
            start_time=datetime.now(),
        )
        self.sessions[session_id] = session
        return session_id

    def add_event(self, session_id: str, event: TraceEvent):
        if session_id in self.sessions:
            self.sessions[session_id].events.append(event)

    def end_session(self, session_id: str, answer: str, status: str = "completed"):
        if session_id in self.sessions:
            session = self.sessions[session_id]
            session.end_time = datetime.now()
            session.final_answer = answer
            session.status = status

    def get_session(self, session_id: str) -> Optional[TraceSession]:
        return self.sessions.get(session_id)

    def export_trace(self, session_id: str) -> Dict:
        session = self.sessions.get(session_id)
        if not session:
            return {}

        return {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "query": session.query,
            "start_time": session.start_time.isoformat(),
            "end_time": session.end_time.isoformat() if session.end_time else None,
            "status": session.status,
            "final_answer": session.final_answer,
            "duration_ms": (session.end_time - session.start_time).total_seconds() * 1000 if session.end_time else 0,
            "events": [
                {
                    "timestamp": e.timestamp.isoformat(),
                    "type": e.event_type,
                    "component": e.component,
                    "input": e.input,
                    "output": e.output,
                    "duration_ms": e.duration_ms,
                    "success": e.success,
                    "error": e.error,
                    "metadata": e.metadata,
                }
                for e in session.events
            ],
        }


class ReplayEngine:
    def __init__(self, trace_store: TraceStore, llm_generate: Callable, tools: Dict):
        self.store = trace_store
        self.llm = llm_generate
        self.tools = tools

    def replay(self, session_id: str, from_event: int = 0,
               modify: Dict[int, Dict] = None) -> TraceSession:
        original = self.store.get_session(session_id)
        if not original:
            raise ValueError(f"Session {session_id} not found")

        replay_id = self.store.start_session(original.user_id, f"REPLAY: {original.query}")

        for i, event in enumerate(original.events):
            if i < from_event:
                self.store.add_event(replay_id, event)
                continue

            modified_input = event.input
            if modify and i in modify:
                modified_input = {**event.input, **modify[i]}

            new_event = self._replay_event(event, modified_input)
            self.store.add_event(replay_id, new_event)

            if not new_event.success and event.success:
                break

        return self.store.get_session(replay_id)

    def _replay_event(self, event: TraceEvent, modified_input: Dict) -> TraceEvent:
        start = time.time()
        try:
            if event.component.startswith("llm"):
                output = self.llm(modified_input.get("prompt", ""))
            elif event.component.startswith("tool:"):
                tool_name = event.component[5:]
                output = self.tools[tool_name](**modified_input)
            else:
                output = {"error": f"Unknown component: {event.component}"}

            return TraceEvent(
                timestamp=datetime.now(),
                event_type=event.event_type,
                component=event.component,
                input=modified_input,
                output=output,
                duration_ms=(time.time() - start) * 1000,
                success=True,
            )
        except Exception as e:
            return TraceEvent(
                timestamp=datetime.now(),
                event_type=event.event_type,
                component=event.component,
                input=modified_input,
                output={},
                duration_ms=(time.time() - start) * 1000,
                success=False,
                error=str(e),
            )


class TimeTravelDebugger:
    def __init__(self, trace_store: TraceStore):
        self.store = trace_store

    def inspect_state_at(self, session_id: str, event_index: int) -> Dict:
        session = self.store.get_session(session_id)
        if not session or event_index >= len(session.events):
            return {}

        state = {
            "query": session.query,
            "events_so_far": [],
            "current_context": {},
            "tools_used": [],
            "llm_calls": [],
            "errors": [],
        }

        for i, event in enumerate(session.events[:event_index+1]):
            state["events_so_far"].append({
                "index": i,
                "type": event.event_type,
                "component": event.component,
                "success": event.success,
            })

            if event.component.startswith("llm"):
                state["llm_calls"].append({
                    "input": event.input,
                    "output": event.output,
                })
            elif event.component.startswith("tool:"):
                state["tools_used"].append({
                    "tool": event.component[5:],
                    "input": event.input,
                    "output": event.output,
                })

            if not event.success:
                state["errors"].append({
                    "index": i,
                    "component": event.component,
                    "error": event.error,
                })

        return state

    def diff_states(self, session_id: str, index_a: int, index_b: int) -> Dict:
        state_a = self.inspect_state_at(session_id, index_a)
        state_b = self.inspect_state_at(session_id, index_b)

        return {
            "added_llm_calls": len(state_b["llm_calls"]) - len(state_a["llm_calls"]),
            "added_tool_calls": len(state_b["tools_used"]) - len(state_a["tools_used"]),
            "new_errors": len(state_b["errors"]) - len(state_a["errors"]),
            "context_changes": "TODO: diff context",
        }

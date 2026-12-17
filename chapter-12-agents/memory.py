"""
Sistemas de Memória para Agentes
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from abc import ABC, abstractmethod
import uuid


@dataclass
class MemoryItem:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    content: Any = None
    metadata: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 1.0
    access_count: int = 0
    last_accessed: datetime = field(default_factory=datetime.now)


class MemoryStore(ABC):
    @abstractmethod
    def add(self, item: MemoryItem) -> str:
        pass

    @abstractmethod
    def get(self, id: str) -> Optional[MemoryItem]:
        pass

    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> List[MemoryItem]:
        pass

    @abstractmethod
    def delete(self, id: str) -> bool:
        pass


# ---------------------------------------------------------
# 1. SHORT-TERM MEMORY (Context Window)
# ---------------------------------------------------------
class ShortTermMemory:
    def __init__(self, max_tokens: int = 8000, max_messages: int = 20):
        self.max_tokens = max_tokens
        self.max_messages = max_messages
        self.messages: List[Dict] = []

    def add(self, role: str, content: str, metadata: Dict = None):
        self.messages.append({
            'role': role,
            'content': content,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat(),
        })
        self._trim()

    def _trim(self):
        # Trim por número de mensagens
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
        # TODO: Trim por tokens (usar tokenizer)

    def get_context(self, max_messages: int = None) -> List[Dict]:
        n = max_messages or self.max_messages
        return self.messages[-n:]

    def clear(self):
        self.messages = []


# ---------------------------------------------------------
# 2. LONG-TERM MEMORY (Vector DB)
# ---------------------------------------------------------
class LongTermMemory(MemoryStore):
    def __init__(self, vector_store, embedder):
        self.vector_store = vector_store
        self.embedder = embedder
        self.metadata_store: Dict[str, MemoryItem] = {}

    def add(self, item: MemoryItem) -> str:
        # Embed content
        if isinstance(item.content, str):
            embedding = self.embedder.encode([item.content])[0]
        else:
            embedding = self.embedder.encode([str(item.content)])[0]

        # Store in vector DB
        self.vector_store.add(embedding[None, :], [item.id], [item.metadata])
        self.metadata_store[item.id] = item
        return item.id

    def get(self, id: str) -> Optional[MemoryItem]:
        return self.metadata_store.get(id)

    def search(self, query: str, top_k: int = 10) -> List[MemoryItem]:
        q_emb = self.embedder.encode([query])[0]
        results = self.vector_store.search(q_emb[None, :], k=top_k)[0]

        items = []
        for r in results:
            item = self.metadata_store.get(r['id'])
            if item:
                item.access_count += 1
                item.last_accessed = datetime.now()
                items.append(item)
        return items

    def delete(self, id: str) -> bool:
        # Vector stores geralmente não suportam delete fácil
        # Marcar como deletado na metadata
        if id in self.metadata_store:
            self.metadata_store[id].metadata['deleted'] = True
            return True
        return False


# ---------------------------------------------------------
# 3. EPISODIC MEMORY (Trajetórias)
# ---------------------------------------------------------
@dataclass
class Episode:
    id: str
    task: str
    trajectory: List[Dict]  # [{thought, action, observation, reward}]
    outcome: str  # success, failure, partial
    timestamp: datetime
    duration: float
    lessons_learned: List[str] = field(default_factory=list)


class EpisodicMemory:
    def __init__(self, vector_store, embedder, max_episodes: int = 1000):
        self.vector_store = vector_store
        self.embedder = embedder
        self.episodes: Dict[str, Episode] = {}
        self.max_episodes = max_episodes

    def add_episode(self, episode: Episode):
        # Embed task + outcome para retrieval
        text = f"Task: {episode.task}\nOutcome: {episode.outcome}\nLessons: {episode.lessons_learned}"
        embedding = self.embedder.encode([text])[0]

        self.vector_store.add(embedding[None, :], [episode.id], [{
            'task': episode.task,
            'outcome': episode.outcome,
            'timestamp': episode.timestamp.isoformat(),
        }])
        self.episodes[episode.id] = episode

        # Eviction se necessário
        if len(self.episodes) > self.max_episodes:
            oldest = min(self.episodes.values(), key=lambda e: e.timestamp)
            del self.episodes[oldest.id]

    def retrieve_similar(self, task: str, top_k: int = 3) -> List[Episode]:
        q_emb = self.embedder.encode([task])[0]
        results = self.vector_store.search(q_emb[None, :], k=top_k)[0]
        return [self.episodes[r['id']] for r in results if r['id'] in self.episodes]

    def get_lessons(self, task: str) -> List[str]:
        episodes = self.retrieve_similar(task)
        lessons = []
        for ep in episodes:
            lessons.extend(ep.lessons_learned)
        return list(set(lessons))  # Unique


# ---------------------------------------------------------
# 4. SEMANTIC MEMORY (Knowledge Graph / Facts)
# ---------------------------------------------------------
@dataclass
class Fact:
    subject: str
    predicate: str
    object: str
    confidence: float
    source: str
    timestamp: datetime


class SemanticMemory:
    def __init__(self, vector_store, embedder):
        self.vector_store = vector_store
        self.embedder = embedder
        self.facts: Dict[str, Fact] = {}  # id -> Fact

    def add_fact(self, fact: Fact):
        # Embed fact as text
        text = f"{fact.subject} {fact.predicate} {fact.object}"
        embedding = self.embedder.encode([text])[0]

        fact_id = f"{fact.subject}_{fact.predicate}_{fact.object}"
        self.vector_store.add(embedding[None, :], [fact_id], [{
            'subject': fact.subject,
            'predicate': fact.predicate,
            'object': fact.object,
            'confidence': fact.confidence,
        }])
        self.facts[fact_id] = fact

    def query(self, query: str, top_k: int = 5) -> List[Fact]:
        q_emb = self.embedder.encode([query])[0]
        results = self.vector_store.search(q_emb[None, :], k=top_k)[0]
        return [self.facts[r['id']] for r in results if r['id'] in self.facts]

    def get_related(self, entity: str) -> List[Fact]:
        return [f for f in self.facts.values()
                if f.subject == entity or f.object == entity]


# ---------------------------------------------------------
# 5. PROCEDURAL MEMORY (Skills / Policies)
# ---------------------------------------------------------
@dataclass
class Skill:
    name: str
    description: str
    preconditions: List[str]
    steps: List[Dict]  # [{tool, args, expected_outcome}]
    success_rate: float = 0.0
    usage_count: int = 0


class ProceduralMemory:
    def __init__(self):
        self.skills: Dict[str, Skill] = {}

    def add_skill(self, skill: Skill):
        self.skills[skill.name] = skill

    def get_skill(self, name: str) -> Optional[Skill]:
        return self.skills.get(name)

    def find_skills_for_task(self, task: str) -> List[Skill]:
        # Simple keyword matching (could use embedding)
        return [s for s in self.skills.values()
                if any(kw in task.lower() for kw in s.description.lower().split())]

    def update_success(self, skill_name: str, success: bool):
        if skill_name in self.skills:
            s = self.skills[skill_name]
            s.usage_count += 1
            # Running average
            s.success_rate = (s.success_rate * (s.usage_count - 1) + (1 if success else 0)) / s.usage_count

from __future__ import annotations
from pydantic import BaseModel, Field, validator
from typing import Any, Dict, List, Optional, Tuple
import random

class Observation(BaseModel):
    step: int
    ticket: Optional[Dict[str, Any]]
    task_id: str
    task_description: str
    progress: Dict[str, Any]

class Action(BaseModel):
    action_type: str = Field(..., description="one of 'classify', 'respond', 'plan', 'noop'")
    classification: Optional[str] = None
    response: Optional[str] = None
    plan: Optional[str] = None

    @validator('action_type')
    def check_action_type(cls, v):
        if v not in {'classify', 'respond', 'plan', 'noop'}:
            raise ValueError('invalid action_type')
        return v

class Reward(BaseModel):
    value: float
    reason: str

class Task(BaseModel):
    id: str
    name: str
    description: str
    difficulty: str
    initial_tickets: List[Dict[str, Any]]
    target_outputs: Dict[str, Any]

class CustomerSupportEnv:
    def __init__(self, task: Task):
        self.task = task
        self.step_count = 0
        self.max_steps = 8
        self.done = False
        self.current_index = 0
        self.history: List[Dict[str, Any]] = []
        self.status = 'initialized'

    def reset(self) -> Observation:
        self.step_count = 0
        self.current_index = 0
        self.done = False
        self.history = []
        self.status = 'running'
        return self._current_obs()

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError('Environment is done. Call reset().')

        self.step_count += 1
        ticket = self.task.initial_tickets[self.current_index]
        reward = 0.0
        reason = ''

        if action.action_type == 'noop':
            reward -= 0.05
            reason = 'No-op step'
        elif action.action_type == 'classify':
            correct = ticket['priority']
            guessed = (action.classification or '').strip().lower()
            if guessed == correct.lower():
                reward += 0.3
                reason = 'Correct classification'
            else:
                reward -= 0.2
                reason = f'Wrong classification, expected {correct}'

        elif action.action_type == 'respond':
            if not action.response:
                reward -= 0.4
                reason = 'Empty response'
            else:
                score = self._response_score(action.response, ticket['keywords'])
                reward += score * 0.6
                reason = f'Response match {score:.2f}'

        elif action.action_type == 'plan':
            if self.task.id != 'hard':
                reward -= 0.2
                reason = 'Planning is not needed for this task'
            else:
                score = self._plan_score(action.plan)
                reward += score * 0.8
                reason = f'Plan match {score:.2f}'

        self.history.append({
            'step': self.step_count,
            'action': action.dict(),
            'reward': reward,
            'ticket_id': ticket['id'],
        })

        # move to next ticket only after classify + respond for medium/hard
        advance = False
        if self.task.id == 'easy':
            if action.action_type == 'classify':
                advance = True
        elif self.task.id == 'medium':
            if action.action_type == 'respond':
                advance = True
        else:
            if action.action_type in {'classify', 'respond', 'plan'}:
                advance = True

        if advance:
            self.current_index += 1
            if self.current_index >= len(self.task.initial_tickets):
                self.done = True

        if self.step_count >= self.max_steps:
            self.done = True
            reason += '; max_steps reached'

        total_future = self._partial_progress()
        reward += total_future

        obs = self._current_obs()
        done = self.done
        info = {'grader_score': self._grader_score()}
        return obs, Reward(value=round(reward, 4), reason=reason), done, info

    def state(self) -> Dict[str, Any]:
        return {
            'task_id': self.task.id,
            'step': self.step_count,
            'current_index': self.current_index,
            'done': self.done,
            'history': self.history,
        }

    def _current_obs(self) -> Observation:
        ticket = None
        if self.current_index < len(self.task.initial_tickets):
            ticket = self.task.initial_tickets[self.current_index]

        return Observation(
            step=self.step_count,
            ticket=ticket,
            task_id=self.task.id,
            task_description=self.task.description,
            progress={'current_ticket': self.current_index, 'total': len(self.task.initial_tickets)},
        )

    def _response_score(self, response: str, keywords: List[str]) -> float:
        if not response:
            return 0.0
        text = response.lower()
        hits = sum(1 for kw in keywords if kw.lower() in text)
        return min(1.0, hits / max(1.0, len(keywords)))

    def _plan_score(self, plan: Optional[str]) -> float:
        if not plan:
            return 0.0
        must = ['ticket', 'priority', 'deadline', 'dependencies']
        hits = sum(1 for m in must if m in plan.lower())
        return min(1.0, hits / len(must))

    def _partial_progress(self) -> float:
        if self.task.id == 'easy':
            return 0.1 * (self.current_index / len(self.task.initial_tickets))
        if self.task.id == 'medium':
            return 0.15 * (self.current_index / len(self.task.initial_tickets))
        return 0.2 * (self.current_index / len(self.task.initial_tickets))

    def _grader_score(self) -> float:
        completed = self.current_index / len(self.task.initial_tickets)
        return min(1.0, completed)


def get_tasks() -> List[Task]:
    return [
        Task(
            id='easy',
            name='Priority Classification',
            description='Label tickets as high/medium/low priority',
            difficulty='easy',
            initial_tickets=[
                {'id': 'T1', 'content': 'Production API is down for multiple customers', 'priority': 'High', 'keywords': ['production', 'down', 'urgent']},
                {'id': 'T2', 'content': 'Typo in documentation page', 'priority': 'Low', 'keywords': ['documentation', 'typo']},
                {'id': 'T3', 'content': 'Intermittent 500 errors during peak load', 'priority': 'Medium', 'keywords': ['500', 'intermittent', 'peak']},
            ],
            target_outputs={'priority_accuracy': 1.0},
        ),
        Task(
            id='medium',
            name='Response Drafting',
            description='Write good customer-facing responses with triage and next steps',
            difficulty='medium',
            initial_tickets=[
                {'id': 'T4', 'content': 'Cannot reset password via email link', 'priority': 'High', 'keywords': ['reset', 'password', 'link']},
                {'id': 'T5', 'content': 'Feature request: add CSV export', 'priority': 'Low', 'keywords': ['feature request', 'CSV', 'export']},
            ],
            target_outputs={'response_quality': 1.0},
        ),
        Task(
            id='hard',
            name='Sprint Planning',
            description='Triage, respond and create an execution plan containing priorities and dependencies',
            difficulty='hard',
            initial_tickets=[
                {'id': 'T6', 'content': 'Data sync job fails daily with 503', 'priority': 'High', 'keywords': ['sync', '503', 'daily']},
                {'id': 'T7', 'content': 'Email notification lag for new signups', 'priority': 'Medium', 'keywords': ['email', 'lag', 'signup']},
                {'id': 'T8', 'content': 'Requesting audit log for billing events', 'priority': 'Low', 'keywords': ['audit log', 'billing']},
            ],
            target_outputs={'end_to_end_score': 1.0},
        ),
    ]

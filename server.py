from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openenv_env import get_tasks, CustomerSupportEnv, Action, Observation, Reward

app = FastAPI(title='Customer Support OpenEnv', version='0.1.0')

# We'll keep one environment per process for demo; in production, track session IDs.
active_env = None

class StepRequest(BaseModel):
    action_type: str
    classification: str | None = None
    response: str | None = None
    plan: str | None = None

@app.get('/health')
def health():
    return {
        'status': 'ok',
        'message': 'Server running; use http://127.0.0.1:8080/health from client',
        'tips': ['Dont call http://0.0.0.0 from browser; use 127.0.0.1 or localhost']
    }

@app.get('/debug')
def debug():
    global active_env
    state_info = active_env.state() if active_env else None
    return {
        'active_env': active_env.task.id if active_env else None,
        'state': state_info,
        'task': active_env.task.name if active_env else None,
    }

@app.post('/reset')
def reset(task_id: str = 'easy'):
    global active_env
    tasks = {t.id: t for t in get_tasks()}
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail='Task id not found')

    active_env = CustomerSupportEnv(tasks[task_id])
    obs = active_env.reset()
    return {'observation': obs.dict(), 'state': active_env.state()}

@app.post('/step')
def step(req: StepRequest):
    global active_env
    if active_env is None:
        raise HTTPException(status_code=400, detail='Environment not reset')

    action = Action(**req.dict())
    obs, reward, done, info = active_env.step(action)
    return {
        'observation': obs.dict(),
        'reward': reward.dict(),
        'done': done,
        'info': info,
        'state': active_env.state(),
    }

@app.get('/state')
def state():
    global active_env
    if active_env is None:
        raise HTTPException(status_code=400, detail='Environment not reset')
    return active_env.state()

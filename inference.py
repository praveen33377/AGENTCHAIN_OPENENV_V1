import os
import json
from openai import OpenAI
from openenv_env import get_tasks, CustomerSupportEnv, Action

API_BASE_URL = os.getenv('API_BASE_URL', 'https://api.openai.com/v1')
MODEL_NAME = os.getenv('MODEL_NAME', 'gpt-4o-mini')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
HF_TOKEN = os.getenv('HF_TOKEN')
LOCAL_IMAGE_NAME = os.getenv('LOCAL_IMAGE_NAME')

if not OPENAI_API_KEY:
    raise RuntimeError('OPENAI_API_KEY must be set')

client = OpenAI(api_key=OPENAI_API_KEY, base_url=API_BASE_URL)

PROMPTS = {
    'easy': 'Please classify the following support ticket priority as High, Medium, or Low.',
    'medium': 'Please write a concise, empathetic support response that addresses the customer issue and next actions.',
    'hard': 'Please plan a short sprint strategy for the following ticket set including priorities and dependencies. Include an explicit table of steps.'
}


def _llm_call(prompt_text: str) -> str:
    resp = client.responses.create(model=MODEL_NAME, input=prompt_text, max_tokens=300, temperature=0.0)
    if not resp or not hasattr(resp, 'output'):
        raise RuntimeError('Empty LLM response')

    if isinstance(resp.output, list):
        return ''.join([str(o.get('content', '')) for o in resp.output if isinstance(o, dict)])

    return str(resp.output)


def run_task(task_id: str):
    tasks = {t.id: t for t in get_tasks()}
    task = tasks[task_id]
    env = CustomerSupportEnv(task)
    observation = env.reset()

    total_reward = 0.0
    steps = []

    while True:
        current = env.state()
        if current['done']:
            break

        if task_id == 'easy':
            ticket_text = observation.ticket['content']
            prompt = f"{PROMPTS['easy']}\nTicket: {ticket_text}\nAnswer:" 
            classification = _llm_call(prompt).strip().split('\n')[0]
            action = Action(action_type='classify', classification=classification)

        elif task_id == 'medium':
            ticket_text = observation.ticket['content']
            prompt = f"{PROMPTS['medium']}\nTicket: {ticket_text}\nDraft response:" 
            response = _llm_call(prompt).strip()
            action = Action(action_type='respond', response=response)

        else:
            if current['current_index'] < len(task.initial_tickets):
                ticket = observation.ticket
                # first classify
                prompt = f"{PROMPTS['easy']}\nTicket: {ticket['content']}\nAnswer:" 
                classification = _llm_call(prompt).strip().split('\n')[0]
                action = Action(action_type='classify', classification=classification)
            else:
                prompt = f"{PROMPTS['hard']}\nTickets: {json.dumps(task.initial_tickets, indent=2)}\nPlan:"
                plan = _llm_call(prompt).strip()
                action = Action(action_type='plan', plan=plan)

        observation, reward, done, info = env.step(action)
        total_reward += reward.value
        steps.append({'action': action.dict(), 'reward': reward.value, 'info': info})
        print(json.dumps({
            'STEP': {
                'task_id': task_id,
                'step': current['step'] + 1,
                'action_type': action.action_type,
                'reward': reward.value,
                'done': done,
                'grader_score': info['grader_score'],
            }
        }))

        if done:
            break

    return {
        'task_id': task_id,
        'total_reward': round(total_reward, 4),
        'grader_score': env._grader_score(),
        'steps': steps,
    }


def main():
    results = []
    print(json.dumps({
        'START': {
            'api_base_url': API_BASE_URL,
            'model_name': MODEL_NAME,
            'hf_token_present': bool(HF_TOKEN),
            'local_image_name': LOCAL_IMAGE_NAME,
            'tasks': ['easy', 'medium', 'hard'],
        }
    }))
    for task_id in ['easy', 'medium', 'hard']:
        r = run_task(task_id)
        results.append(r)

    print(json.dumps({'END': {'results': results}}, indent=2))


if __name__ == '__main__':
    main()

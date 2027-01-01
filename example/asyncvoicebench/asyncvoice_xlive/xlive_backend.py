import json
import os
from pathlib import Path
import urllib.request

from xlive.application import XLiveApplicationComponents
from xlive.frontend_model import FrontendModelConfig, create_frontend_model_adapter
from xlive.speech.tts import BreezeVoiceProfile

def sandbox_request(path, body=None):
    url = os.environ['ASYNCBENCH_SANDBOX_URL'].rstrip('/') + path
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def create_frontend(session_id):
    adapter = create_frontend_model_adapter(FrontendModelConfig.from_env())
    context = sandbox_request('/context')
    adapter.system_prompt += ('\nSpeak English. Session context: ' + json.dumps(context['agent_context'])
        + '\nYour ONLY callable tools are delegate(task), update(task_id,instruction), inspect(task_id), and cancel(task_id). '
        'Use delegate with a natural-language task to request backend work. '
        'Describe only the user-requested task and constraints; results and failures arrive asynchronously. '
        'Answer ordinary knowledge questions directly. '
        'Do not claim a result until the backend provides it. Backend needs_input is a request for clarification. '
        'The session context is authoritative for the current date, weekday, location and timezone. '
        'Resolve relative dates against that context, never the host machine date. '
        'When the reference is ambiguous, preserve the relative wording or ask for clarification.')
    adapter.restore_history([])
    return adapter


def create_components():
    from .codex_backend import create_backend
    audio = Path(os.environ['BREEZE_REFERENCE_AUDIO'])
    return XLiveApplicationComponents(agent_backend_factory=create_backend,
        frontend_model_factory=create_frontend,
        breeze_voice_profile=BreezeVoiceProfile(reference_audio=audio.read_bytes(),
            reference_filename=audio.name, reference_text=os.environ['BREEZE_REFERENCE_TEXT']))

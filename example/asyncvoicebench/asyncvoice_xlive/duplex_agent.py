import asyncio
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

from websockets.asyncio.client import connect
from xlive.speech.asr import QwenASRWebSocketAdapter

from xlive.serving.tts_wire import TTS_CHUNK_MAGIC
from .browser_vad import BrowserVad, BrowserVadConfig, SileroV5, default_model_path

EXAMPLE = Path(__file__).resolve().parents[1]
XLIVE = EXAMPLE.parents[1]
VAD_CONFIG = BrowserVadConfig(positive_speech_threshold=.5, negative_speech_threshold=.2,
    pre_speech_pad_ms=160, redemption_ms=280, min_speech_ms=96, negative_frames_before_end=12)


def decode_tts_frame(frame):
    if not frame.startswith(TTS_CHUNK_MAGIC) or len(frame) < 8:
        raise ValueError('Expected an XLT1 playback frame')
    offset = 8 + struct.unpack_from('>I', frame, 4)[0]
    if offset >= len(frame):
        raise ValueError('Missing PCM in XLT1 playback frame')
    return json.loads(frame[8:offset]), frame[offset:]


def login(url):
    with urlopen(Request(url + '/api/auth/login', data=b''), timeout=30) as response:
        return json.load(response)['access_token']


async def wait_runtime(url, process):
    def ready():
        with urlopen(url + '/healthz', timeout=2) as response:
            return response.status == 200

    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError('Isolated runtime exited; inspect runtime.log')
        try:
            if await asyncio.to_thread(ready):
                return
        except (URLError, TimeoutError):
            pass
        await asyncio.sleep(.5)
    raise TimeoutError('Runtime startup timeout')


class XLiveDuplexAgent:
    def __init__(self, config, runtime):
        self.config, self.runtime = config, runtime
        self.process, self.socket, self.log = None, None, None
        self.identities, self.chunks, self.cancelled = {}, {}, set()
        self.vad = BrowserVad(SileroV5(default_model_path()), VAD_CONFIG)

    async def start(self, context):
        if context['output_audio']['sample_rate'] != 24000:
            raise ValueError('X-Live playback requires 24 kHz output')
        directory = Path(self.runtime['case_dir']).resolve()
        xlive = XLIVE
        port = self.config.get('runtime_port', 8032)
        env = dict(os.environ)
        env.update(XLIVE_HOST='127.0.0.1', XLIVE_PORT=str(port),
            XLIVE_COMPONENTS_FACTORY='asyncvoice_xlive.xlive_backend:create_components',
            XLIVE_CODEX_MODEL=self.config['codex_model'],
            XLIVE_CODEX_REASONING_EFFORT=self.config['reasoning_effort'],
            XLIVE_CODEX_SANDBOX='workspace-write', XLIVE_CODEX_APPROVE_FOR_ME='false',
            XLIVE_CODEX_WEB_SEARCH_ENABLED='false', XLIVE_CODEX_MAX_CONCURRENCY='1',
            XLIVE_CODEX_TASK_TIMEOUT_SECONDS='1800', XLIVE_RESPONSE_LANGUAGE='en',
            ASYNCBENCH_SANDBOX_URL=self.runtime['sandbox_url'], ASYNCBENCH_CASE_DIR=str(directory),
            XLIVE_DATA_DIR=str(directory / 'runtime-data'), XLIVE_MODEL_BACKEND='dual',
            XLIVE_MODEL_ARTIFACTS=str(xlive / 'models/x-live-dual'),
            XLIVE_MODEL_API_BASE=self.config.get('model_url', 'http://127.0.0.1:8002/v1'),
            XLIVE_DUAL_EVENT_PATH=env.get('XLIVE_DUAL_EVENT_PATH', str(xlive / 'logs/xlive-dual-tool-events.jsonl')),
            XLIVE_MODEL_TEMPERATURE='0', XLIVE_TURN_DETECTOR='smart_turn',
            SMART_TURN_URL=self.config.get('turn_url', 'ws://127.0.0.1:8005/turn'),
            QWEN_ASR_URL=self.config.get('asr_url', 'ws://127.0.0.1:8003'),
            BREEZE_TTS_URL=self.config.get('tts_url', 'http://127.0.0.1:8004'),
            BREEZE_REFERENCE_AUDIO=str(xlive / 'models/breeze-tts/reference-en.wav'),
            BREEZE_REFERENCE_TEXT='This is the accurate transcript for the English reference audio.',
            BREEZE_TRIM_EDGE_SILENCE='1', XLIVE_ENABLE_PERSISTENCE='true',
            PYTHONPATH=os.pathsep.join((str(EXAMPLE), str(xlive / 'benchmark'), str(xlive / 'src'))))
        self.log = (directory / 'runtime.log').open('w')
        self.process = subprocess.Popen([sys.executable, '-m', 'xlive.cli', 'serve'],
            cwd=xlive, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        url = f'http://127.0.0.1:{port}'
        await wait_runtime(url, self.process)
        token = await asyncio.to_thread(login, url)
        self.socket = await connect(f'ws://127.0.0.1:{port}/ws', max_size=None,
            additional_headers={'Authorization': f'Bearer {token}'})
        await self.send('attach_session')
        while True:
            event = json.loads(await asyncio.wait_for(self.socket.recv(), 30))
            if event.get('action') == 'session_attached':
                break
        await self.send('session_ready', voice_name='en', request_greeting=False)

    async def send(self, action, **fields):
        await self.socket.send(json.dumps(dict(action=action, **fields)))

    async def send_audio(self, pcm):
        await self.socket.send(pcm)
        for kind in await asyncio.to_thread(self.vad.push_pcm16, pcm):
            await self.send('vad_speech_' + kind)

    async def events(self):
        async for message in self.socket:
            if isinstance(message, bytes):
                metadata, pcm = decode_tts_frame(message)
                if not metadata or metadata['sample_rate'] != 24000:
                    raise ValueError('Expected X-Live 24 kHz audio with playback metadata')
                identity = json.dumps([str(metadata['generation_id']), str(metadata['utterance_id'])])
                self.identities[identity] = metadata
                self.chunks.setdefault(identity, []).append(metadata)
                if str(metadata['generation_id']) in self.cancelled:
                    yield dict(type='cancel_audio', stream_id=identity)
                    continue
                yield dict(type='audio', stream_id=identity, pcm=pcm)
                continue
            event = json.loads(message)
            data = event.get('data') or {}
            if event.get('action') == 'stop_tts':
                generation = str(data.get('generation_id', ''))
                self.cancelled.add(generation)
                for identity, metadata in self.identities.items():
                    if str(metadata['generation_id']) == generation:
                        yield dict(type='cancel_audio', stream_id=identity)
            elif event.get('action') == 'tts_finished':
                identity = json.dumps([str(data['generation_id']), str(data['utterance_id'])])
                yield dict(type='audio_end', stream_id=identity)
            elif event.get('action') == 'error' and event.get('recoverable') is not True:
                yield dict(type='error', message=str(data))

    async def playback(self, event):
        identity = event['stream_id']
        if event['event'] == 'finished':
            generation, utterance = json.loads(identity)
            await self.send('tts_playback_finished', generation_id=generation, utterance_id=utterance)
        elif event['event'] == 'started':
            metadata = self.chunks[identity][0]
            await self.send('tts_playback_started', **{k: metadata[k]
                for k in ('generation_id', 'utterance_id', 'chunk_id')})
        elif event['event'] == 'chunk_played':
            metadata = self.chunks[identity].pop(0)
            if not event['interrupted']:
                await self.send('tts_chunk_played', **{k: metadata[k]
                    for k in ('generation_id', 'utterance_id', 'chunk_id')})

    async def tool_result(self, call_id, result):
        raise RuntimeError('X-Live task operations use its actual backend HTTP connection')

    async def backend_event(self, event):
        # 实验后台通过沙盒 HTTP 接口读取并投递结果，避免重复投递。
        pass

    async def aclose(self):
        if self.socket is not None:
            await self.socket.close()
        if self.process is not None:
            self.process.terminate()
            try:
                await asyncio.to_thread(self.process.wait, timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                await asyncio.to_thread(self.process.wait)
        if self.log is not None:
            self.log.close()


async def create_agent(config, runtime):
    return XLiveDuplexAgent(config, runtime)


async def transcribe(path, config):
    os.environ['QWEN_ASR_URL'] = config['asr_url']
    result = await asyncio.to_thread(subprocess.run, [
        'ffmpeg', '-v', 'error', '-i', str(path), '-f', 's16le',
        '-ar', '16000', '-ac', '1', 'pipe:1'], stdout=subprocess.PIPE, check=True)
    pcm = result.stdout
    adapter = QwenASRWebSocketAdapter()
    try:
        await adapter.start()
        for offset in range(0, len(pcm), 32000):
            await adapter.push_audio(pcm[offset:offset + 32000])
        result = await adapter.finish()
    finally:
        await adapter.aclose()
    return result.text

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from aiohttp import web
from async_voice_bench.jsonl_writer import JsonlWriter
from xlive.agent import CodexAgentBackend, CodexBackendConfig, TaskBackendEvent, TaskEventKind
from xlive.agent.runtime import InvalidTaskOperation

from .xlive_backend import sandbox_request


class AsyncVoiceCodexBackend(CodexAgentBackend):
    def __init__(self, session_id):
        self.directory = Path(os.environ['ASYNCBENCH_CASE_DIR'])
        workspace = self.directory / 'codex-workspace' / session_id
        workspace.mkdir(parents=True, exist_ok=True)
        config = CodexBackendConfig.from_env({**os.environ, 'XLIVE_CODEX_WORKSPACE': str(workspace)})
        super().__init__(config)
        self.session_id = session_id
        self.context = sandbox_request('/context')
        self.bindings = {}
        self.scopes = {}
        self.receipts = {}
        self.settled_versions = {}
        self.accepted_versions = set()
        self.notices = {}
        self.completion_keys = {}
        self.delivered_results = set()
        self.operation_lock = asyncio.Lock()
        self.server = None
        self.poller = None
        self.offset = 0
        self.pending_events = []
        self.endpoint = None
        self.log = JsonlWriter(self.directory / 'backend.jsonl')
        self.record('configuration', model=config.model, reasoning_effort=config.reasoning_effort,
                    max_concurrency=config.max_concurrency, task_timeout_seconds=config.task_timeout_seconds)

    def record(self, kind, **data):
        self.log.record({'kind': kind, 'session_id': self.session_id,
                         'monotonic': time.monotonic(), **data})

    async def ensure_started(self):
        if self.server is not None:
            return
        app = web.Application()
        app.router.add_post('/task/{scope}', self.handle_tool)
        self.server = web.AppRunner(app, access_log=None)
        await self.server.setup()
        site = web.TCPSite(self.server, '127.0.0.1', 0)
        await site.start()
        port = self.server.addresses[0][1]
        self.endpoint = f'http://127.0.0.1:{port}/task'
        self.poller = asyncio.create_task(self.poll())

    async def delegate(self, task_id, instruction):
        async with self.operation_lock:
            await self.ensure_started()
            self.record('native_delegate', task_id=task_id, version=1, instruction=instruction)
            await super().delegate(task_id, instruction)

    async def update(self, task_id, instruction, version):
        async with self.operation_lock:
            self.record('native_update', task_id=task_id, instruction=instruction, version=version)
            await super().update(task_id, instruction, version)

    def _command(self, task):
        task_id = next(key for key, value in self._tasks.items() if value is task)
        scope = uuid4().hex
        self.scopes[scope] = (task_id, task.serial, task.version)
        command = super()._command(task)
        settings = {
            'features.shell_tool': False,
            'features.unified_exec': False, 'features.apps': False,
            'features.plugins': False, 'features.multi_agent': False,
            'mcp_servers.asyncvoice.command': sys.executable,
            'mcp_servers.asyncvoice.args': ['-m', 'asyncvoice_xlive.codex_mcp'],
            'mcp_servers.asyncvoice.env_vars': ['PYTHONPATH'],
            'mcp_servers.asyncvoice.env.ASYNCBENCH_CODEX_ENDPOINT': f'{self.endpoint}/{scope}',
            'mcp_servers.asyncvoice.required': True,
            'mcp_servers.asyncvoice.default_tools_approval_mode': 'approve',
        }
        options = [part for key, value in settings.items() for part in ('-c', f'{key}={json.dumps(value)}')]
        position = -2 if task.thread_id else -1
        command[position:position] = options
        accepted = [dict(task_id=sid, tool=b['tool'], args=b['args'],
                         version=b['sandbox_version'], status=b['status'])
                    for sid, b in self.bindings.get(task_id, {}).items()]
        command[-1] += (
            '\nUse only the asyncvoice MCP tools to execute this delegated task. '
            'Use the domain catalog below. The runtime assigns task identities. '
            'A frontend task can own several domain tasks. Use submit_task for each distinct '
            'requested job, including a new job added by an update. Use amend_task with the '
            'specific domain task_id to change existing requirements, preserving unspecified '
            'constraints. Use cancel_task only for the specific job the user no longer wants. '
            'Never put another task inside a domain argument. Use list_tasks to inspect owned jobs. '
            'Each mutating call needs an operation_id unique within this instruction; reuse it '
            'only when retrying the identical call. Finish all requested operations before ending. '
            'Never invent missing required information; request clarification when needed. '
            'After an accepted submission or amendment, end your turn with a short acknowledgement. '
            'Do not wait or repeatedly poll: domain progress and completion will be sent to '
            'the frontend asynchronously. Never claim an operation completed from a running receipt. '
            'Do not invent results or access files or the web. Reply in the language of the task.\n'
            'The session context below is the authoritative clock and location. Resolve today, '
            'tomorrow and weekdays relative to its now/date and timezone, regardless of any '
            'system or machine date. Preserve explicit dates. Ask if a required reference is absent. '
            'Dates use YYYY-MM-DD. Time parameters use HH:mm local time. Do not convert vague '
            'phrases such as evening into invented exact times; omit an optional time and return '
            'available slots, or clarify when a precise time is required.\n'
            'Session context: ' + json.dumps(self.context['agent_context'], ensure_ascii=False)
            + '\nOwned domain tasks: ' + json.dumps(accepted, ensure_ascii=False)
            + '\nDomain catalog:\n' + self.context['catalog'])
        return command

    async def handle_tool(self, request):
        body = await request.json()
        scope = self.scopes.get(request.match_info['scope'])
        if scope is None:
            raise web.HTTPForbidden()
        task_id, serial, version = scope
        async with self.operation_lock:
            task = self._tasks[task_id]
            if task.serial != serial or task.version != version or task.state == 'cancelled' or self._closed:
                return web.json_response({'ok': False, 'error': 'This instruction is no longer active.'})
            operation, payload = body.get('operation'), body.get('payload')
            if not isinstance(payload, dict):
                raise web.HTTPBadRequest(text='payload must be an object')
            owned = self.bindings.setdefault(task_id, {})
            mutating = operation in ('submit_task', 'amend_task', 'cancel_task')
            operation_id = body.get('operation_id')
            cache_key = (request.match_info['scope'], operation_id)
            signature = json.dumps([operation, payload], sort_keys=True)
            if mutating:
                if not isinstance(operation_id, str) or not operation_id.strip():
                    return web.json_response({'ok': False, 'error': 'operation_id must be non-empty text.'})
                previous = self.receipts.get(cache_key)
                if previous is not None:
                    if previous[0] != signature:
                        return web.json_response({'ok': False, 'error': 'operation_id was used for a different operation.'})
                    return web.json_response(previous[1])
            binding = None
            if operation == 'submit_task':
                forwarded = {'tool': payload.get('tool'), 'args': payload.get('args', {})}
            elif operation in ('amend_task', 'get_task', 'cancel_task'):
                if not isinstance(payload.get('task_id'), str):
                    return web.json_response({'ok': False, 'error': 'task_id must be a string.'})
                binding = owned.get(payload.get('task_id'))
                if binding is None:
                    return web.json_response({'ok': False, 'error': 'task_id must identify a domain task owned by this frontend task.'})
                forwarded = {'task_id': binding['sandbox_id']}
                if operation == 'amend_task':
                    forwarded['changes'] = payload.get('changes')
            elif operation == 'list_tasks':
                return web.json_response({'ok': True, 'tasks': await self.snapshots(task_id)})
            else:
                raise web.HTTPBadRequest(text='Unsupported operation')
            try:
                response = await asyncio.to_thread(sandbox_request, '/tool', {'name': operation, 'payload': forwarded})
            except Exception as exc:
                self.record('infrastructure_error', task_id=task_id, error_type=type(exc).__name__)
                raise
            self.record('sandbox_response', task_id=task_id, version=version,
                        operation=operation, operation_id=operation_id, payload=forwarded, response=response)
            if response.get('ok') and mutating:
                if operation == 'submit_task':
                    binding = {'sandbox_id': response['task_id'], 'tool': forwarded['tool'],
                               'args': dict(forwarded['args'])}
                    owned[response['task_id']] = binding
                elif operation == 'amend_task':
                    for key, value in forwarded['changes'].items():
                        if value is None:
                            binding['args'].pop(key, None)
                        else:
                            binding['args'][key] = value
                binding['frontend_version'] = version
                binding['sandbox_version'] = response.get('version', binding.get('sandbox_version'))
                binding['status'] = response['status']
                binding['receipt'] = response
                self.accepted_versions.add((task_id, version))
                self.receipts[cache_key] = (signature, response)
            return web.json_response(response)

    async def _emit(self, event):
        # Codex 完成派发后，领域任务仍由沙盒异步执行。
        self.record('codex_event', task_id=event.task_id, version=event.version,
                    event=event.kind.value, detail=event.detail)
        if event.kind == TaskEventKind.FAILED:
            self.record('infrastructure_error', task_id=event.task_id, detail=event.detail)
        if event.kind == TaskEventKind.COMPLETED:
            async with self.operation_lock:
                task = self._tasks[event.task_id]
                if event.version != task.version or task.state == 'cancelled':
                    return
                self.settled_versions[event.task_id] = event.version
                owned = self.bindings.get(event.task_id, {})
                accepted = (event.task_id, event.version) in self.accepted_versions
                if owned and not accepted:
                    self.notices[event.task_id] = event.detail
                    self.record('update_unapplied', task_id=event.task_id, version=event.version,
                                detail=event.detail)
                else:
                    self.notices.pop(event.task_id, None)
                if owned and accepted:
                    return
            event = replace(event, kind=TaskEventKind.PROGRESS, narrate=True)
        await self.deliver(event)

    async def snapshots(self, task_id):
        rows = []
        for binding in self.bindings.get(task_id, {}).values():
            response = await asyncio.to_thread(sandbox_request, '/tool', {
                'name': 'get_task', 'payload': {'task_id': binding['sandbox_id']}})
            if not response.get('ok'):
                raise RuntimeError(f'Cannot inspect owned domain task: {response}')
            rows.append(response)
        return rows

    def aggregate_kind(self, task_id, rows):
        task = self._tasks[task_id]
        if task.state == 'cancelled':
            return TaskEventKind.CANCELLED
        if not rows or self.settled_versions.get(task_id) != task.version or task_id in self.notices:
            return TaskEventKind.PROGRESS
        statuses = {row['status'] for row in rows}
        if statuses <= {'completed', 'failed', 'cancelled'}:
            if 'failed' in statuses:
                return TaskEventKind.FAILED
            if statuses == {'cancelled'}:
                return TaskEventKind.CANCELLED
            return TaskEventKind.COMPLETED
        return TaskEventKind.PROGRESS

    def aggregate_detail(self, task_id, rows):
        for row in rows:
            result = row.get('result')
            if isinstance(result, dict) and result.get('count') == 0:
                row['result_notice'] = f"{row['tool']} returned zero matches. No matching result was found."
        detail = {'source': 'asyncvoice_sandbox', 'tasks': rows}
        if task_id in self.notices:
            detail['unapplied_instruction'] = self.notices[task_id]
            detail['notice'] = 'Results use the last accepted arguments; the latest request needs clarification or could not be applied.'
        return detail

    async def deliver(self, event):
        if self._event_sink is not None:
            await self._event_sink(event)

    async def cancel(self, task_id):
        async with self.operation_lock:
            task = self._tasks[task_id]
            if task.state == 'cancelled':
                raise InvalidTaskOperation('Task already cancelled')
            self.record('native_cancel', task_id=task_id)
            for binding in self.bindings.get(task_id, {}).values():
                snapshot = await asyncio.to_thread(sandbox_request, '/tool', {
                    'name': 'get_task', 'payload': {'task_id': binding['sandbox_id']}})
                if not snapshot.get('ok'):
                    raise InvalidTaskOperation(snapshot['error'])
                if snapshot['status'] in ('completed', 'failed', 'cancelled'):
                    continue
                response = await asyncio.to_thread(sandbox_request, '/tool', {
                    'name': 'cancel_task', 'payload': {'task_id': binding['sandbox_id']}})
                self.record('sandbox_response', task_id=task_id, operation='cancel_task', response=response)
                if not response.get('ok'):
                    raise InvalidTaskOperation(response['error'])
                binding['status'] = 'cancelled'
            async with self._lock:
                task.serial += 1
                task.state = 'cancelled'
                runner, process = self._detach_run(task)
            await self._stop_run(runner, process)
            await self.deliver(TaskBackendEvent(uuid4().hex, task_id, task.version,
                                               TaskEventKind.CANCELLED, detail='Task cancelled.'))

    async def inspect(self, task_id):
        async with self.operation_lock:
            self.record('native_inspect', task_id=task_id)
            task = self._tasks[task_id]
            rows = await self.snapshots(task_id)
            kind = self.aggregate_kind(task_id, rows)
            response = self.aggregate_detail(task_id, rows)
            if not rows:
                response.update(status=task.state, detail=task.detail)
            if self.settled_versions.get(task_id) != task.version:
                response['status'] = 'updating'
            return TaskBackendEvent(uuid4().hex, task_id, task.version, kind,
                                    detail=json.dumps(response, ensure_ascii=False))

    async def poll(self):
        try:
            while True:
                async with self.operation_lock:
                    response = await asyncio.to_thread(sandbox_request, f'/events?after={self.offset}')
                    self.pending_events.extend(response['events'])
                    self.offset = response['next']
                    owners = {sid: (tid, binding) for tid, owned in self.bindings.items()
                              for sid, binding in owned.items()}
                    for event in self.pending_events:
                        match = owners.get(event['task_id'])
                        if match is None:
                            raise RuntimeError('Sandbox event has no owning Codex task')
                        _, binding = match
                        if event['version'] == binding['sandbox_version'] and binding['status'] != 'cancelled':
                            binding['status'] = {'task_completed': 'completed', 'task_failed': 'failed',
                                'task_needs_input': 'needs_input'}.get(event['event'], binding['status'])
                    waiting = []
                    for event in self.pending_events:
                        task_id, binding = owners[event['task_id']]
                        task = self._tasks[task_id]
                        if self.settled_versions.get(task_id) != task.version and task.state != 'cancelled':
                            waiting.append(event)
                            continue
                        if event['version'] != binding['sandbox_version'] or task.state == 'cancelled' or binding['status'] == 'cancelled':
                            self.record('stale_event_filtered', task_id=task_id, event=event)
                            continue
                        owned = self.bindings[task_id]
                        if task_id not in self.notices and all(b['status'] in ('completed', 'failed', 'cancelled') for b in owned.values()):
                            continue
                        self.record('event_forwarded', task_id=task_id, event=event, version=task.version)
                        detail = dict(event)
                        if isinstance(event.get('result'), dict) and event['result'].get('count') == 0:
                            detail['result_notice'] = f"{event['tool']} returned zero matches. No matching result was found."
                        if task_id in self.notices:
                            detail.update(self.aggregate_detail(task_id, []))
                        await self.deliver(TaskBackendEvent(uuid4().hex, task_id, task.version, TaskEventKind.PROGRESS,
                            detail=json.dumps(detail, ensure_ascii=False), narrate=True))
                        if event['event'] in ('task_completed', 'task_failed'):
                            self.delivered_results.add((event['task_id'], event['version']))
                    self.pending_events = waiting
                    for task_id, owned in self.bindings.items():
                        task = self._tasks[task_id]
                        if task.state == 'cancelled' or self.settled_versions.get(task_id) != task.version or not owned:
                            continue
                        if any(b['status'] not in ('completed', 'failed', 'cancelled') for b in owned.values()):
                            continue
                        key = (task.version, tuple((sid, b['sandbox_version'], b['status']) for sid, b in owned.items()))
                        if self.completion_keys.get(task_id) == key:
                            continue
                        rows = await self.snapshots(task_id)
                        kind = self.aggregate_kind(task_id, rows)
                        if kind == TaskEventKind.PROGRESS:
                            continue
                        self.completion_keys[task_id] = key
                        detail = self.aggregate_detail(task_id, rows)
                        detail['new_results'] = [row for row in rows
                            if (row['task_id'], row['version']) not in self.delivered_results]
                        detail['previously_delivered_task_ids'] = [row['task_id'] for row in rows
                            if (row['task_id'], row['version']) in self.delivered_results]
                        detail['delivery_instruction'] = 'Respond to new_results. Previously delivered results are context; do not repeat them without a user request.'
                        self.record('group_completed', task_id=task_id, version=task.version, detail=detail)
                        await self.deliver(TaskBackendEvent(uuid4().hex, task_id, task.version, kind,
                            detail=json.dumps(detail, ensure_ascii=False), narrate=False))
                        self.delivered_results.update((row['task_id'], row['version']) for row in rows)
                await asyncio.sleep(.05)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.record('infrastructure_error', error_type=type(exc).__name__, detail=str(exc))
            raise

    async def aclose(self):
        if self.poller is not None:
            self.poller.cancel()
            await asyncio.gather(self.poller, return_exceptions=True)
        try:
            await super().aclose()
        finally:
            try:
                if self.server is not None:
                    await self.server.cleanup()
            finally:
                await self.log.aclose()


def create_backend(session_id):
    return AsyncVoiceCodexBackend(session_id)

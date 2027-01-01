import json
import os
import urllib.request

from mcp.server.fastmcp import FastMCP


server = FastMCP('AsyncVoiceBench-XLive', log_level='WARNING')


def request(operation, payload, operation_id=None):
    message = urllib.request.Request(
        os.environ['ASYNCBENCH_CODEX_ENDPOINT'],
        data=json.dumps({'operation': operation, 'payload': payload, 'operation_id': operation_id}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(message, timeout=15) as response:
        return json.loads(response.read())


@server.tool(description='Start one domain job under the frontend task. Multiple distinct jobs are allowed, including jobs added by an update. Select a tool from the catalog. Results arrive asynchronously. Use a unique operation_id for each intent; retry an identical call using its original operation_id.')
def submit_task(tool: str, args: dict, operation_id: str) -> dict:
    return request('submit_task', {'tool': tool, 'args': args}, operation_id)


@server.tool(description='Change arguments of the specified owned domain task. Preserve unspecified arguments; use null to remove an optional constraint. A new unrelated job needs submit_task. Use a unique operation_id; reuse it only for identical retries.')
def amend_task(task_id: str, changes: dict, operation_id: str) -> dict:
    return request('amend_task', {'task_id': task_id, 'changes': changes}, operation_id)


@server.tool(description='Read an owned domain task by its returned task_id. Results arrive asynchronously; do not repeatedly poll.')
def get_task(task_id: str) -> dict:
    return request('get_task', {'task_id': task_id})


@server.tool(description='List all domain tasks owned by this frontend task, with IDs, arguments, versions and current status.')
def list_tasks() -> dict:
    return request('list_tasks', {})


@server.tool(description='Cancel one owned domain task explicitly stopped by the user. Other jobs continue. Use a unique operation_id; reuse it only for identical retries.')
def cancel_task(task_id: str, operation_id: str) -> dict:
    return request('cancel_task', {'task_id': task_id}, operation_id)


if __name__ == '__main__':
    server.run(transport='stdio')

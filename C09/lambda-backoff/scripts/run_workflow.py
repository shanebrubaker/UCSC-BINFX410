"""
Run the deployed Step Functions workflow on this computer
=========================================================

The simulated AWS stores your Lambda function and state machine, but it does not
run them. This script does: it downloads what you deployed, then follows the
state machine step by step, with the same retry rules and the same waits that
Step Functions uses.

It always uses the DEPLOYED version. If you edit cloudformation.yaml, run
./scripts/deploy.sh again to see the change.

Supported: Task (Lambda), Pass, Succeed and Fail states, Retry, Catch.
Not simulated: the Lambda timeout and memory limit.

Usage (normally called by execute.sh):
    python3 scripts/run_workflow.py STACK_NAME SAMPLE_ID
"""

import contextlib
import copy
import io
import json
import os
import random
import sys
import time
import uuid

import boto3
import yaml

GREEN, RED, YELLOW, CYAN, NC = (
    "\033[0;32m", "\033[0;31m", "\033[1;33m", "\033[0;36m", "\033[0m")


def client(service):
    # Always the simulator: this stops with an error if aws_local.sh was not loaded
    return boto3.client(service, endpoint_url=os.environ["AWS_LOCAL_URL"])


# ============================================================================
# 1. LOAD WHAT WAS DEPLOYED
# ============================================================================

class TemplateLoader(yaml.SafeLoader):
    """Reads CloudFormation YAML, ignoring tags such as !Ref and !Sub."""


def _ignore_tag(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_mapping(node, deep=True)


TemplateLoader.add_multi_constructor("!", _ignore_tag)


def load_deployment(stack_name):
    cloudformation = client("cloudformation")
    stack = cloudformation.describe_stacks(StackName=stack_name)["Stacks"][0]
    outputs = {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}
    machine = client("stepfunctions").describe_state_machine(
        stateMachineArn=outputs["StateMachineArn"])

    template = cloudformation.get_template(StackName=stack_name)["TemplateBody"]
    if isinstance(template, str):
        template = yaml.load(template, Loader=TemplateLoader)
    code = next(r["Properties"]["Code"]["ZipFile"]
                for r in template["Resources"].values()
                if r["Type"] == "AWS::Lambda::Function")
    module = {"__name__": "index"}
    exec(compile(code, "index.py", "exec"), module)
    return json.loads(machine["definition"]), module["lambda_handler"], outputs["LambdaFunctionName"]


# ============================================================================
# 2. RUN THE LAMBDA FUNCTION
# ============================================================================

class LambdaContext:
    """The parts of the real Lambda context object that the function needs."""

    def __init__(self, function_name):
        self.function_name = function_name
        self.aws_request_id = str(uuid.uuid4())
        self.memory_limit_in_mb = 128


class FunctionError(Exception):
    """An error raised by the student's function, not by this script."""


class LambdaRunner:
    def __init__(self, handler, function_name):
        self.handler = handler
        self.function_name = function_name
        self.log_group = f"/aws/lambda/{function_name}"
        self.log_stream = time.strftime("%Y/%m/%d/") + uuid.uuid4().hex
        self.logs = client("logs")
        with contextlib.suppress(self.logs.exceptions.ResourceAlreadyExistsException):
            self.logs.create_log_group(logGroupName=self.log_group)
        self.logs.create_log_stream(
            logGroupName=self.log_group, logStreamName=self.log_stream)

    def invoke(self, payload):
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                result = self.handler(payload, LambdaContext(self.function_name))
            error = None
        except Exception as e:
            error = FunctionError(type(e).__name__, str(e))

        # Like AWS, send everything the function printed to CloudWatch Logs
        now = int(time.time() * 1000)
        lines = [line for line in printed.getvalue().splitlines() if line.strip()]
        if lines:
            self.logs.put_log_events(
                logGroupName=self.log_group, logStreamName=self.log_stream,
                logEvents=[{"timestamp": now, "message": line} for line in lines])
        if error:
            raise error
        return json.loads(json.dumps(result))


# ============================================================================
# 3. FOLLOW THE STATE MACHINE
# ============================================================================

class StateError(Exception):
    def __init__(self, error, cause):
        super().__init__(f"{error}: {cause}")
        self.error, self.cause = error, cause


def get_path(data, path):
    """Look up a path such as $.api_response.sample_id"""
    if path == "$":
        return data
    for part in path[2:].split("."):
        if not isinstance(data, dict) or part not in data:
            raise SystemExit(f"{RED}✗ States.Runtime: the path '{path}' was not found in the input{NC}")
        data = data[part]
    return data


def fill_in(template, data, context):
    """Replace every "name.$": "$.path" entry with the value it points to."""
    if isinstance(template, dict):
        out = {}
        for key, value in template.items():
            if key.endswith(".$"):
                source, path = (context, value[1:]) if value.startswith("$$") else (data, value)
                out[key[:-2]] = get_path(source, path)
            else:
                out[key] = fill_in(value, data, context)
        return out
    if isinstance(template, list):
        return [fill_in(item, data, context) for item in template]
    return template


def put_result(data, result, path):
    if path is None:
        return data
    if path == "$":
        return result
    data = copy.deepcopy(data)
    *parents, last = path[2:].split(".")
    target = data
    for part in parents:
        target = target.setdefault(part, {})
    target[last] = result
    return data


def find_rule(rules, error):
    """Return the position of the first Retry or Catch rule that matches."""
    for i, rule in enumerate(rules):
        names = rule["ErrorEquals"]
        # States.TaskFailed and States.ALL match any error raised by the function
        if error in names or "States.TaskFailed" in names or "States.ALL" in names:
            return i
    return None


def wait_time(rule, retry_number):
    """Exponential backoff: IntervalSeconds x BackoffRate ^ (retries so far)"""
    seconds = rule.get("IntervalSeconds", 1) * rule.get("BackoffRate", 2.0) ** retry_number
    seconds = min(seconds, rule.get("MaxDelaySeconds", seconds))
    if rule.get("JitterStrategy") == "FULL":
        seconds = random.uniform(0, seconds)
    return seconds


def say(color, message):
    print(f"{color}[{time.strftime('%H:%M:%S')}]{NC} {message}", flush=True)


def run_task(state, data, runner):
    retries = state.get("Retry", [])
    used = [0] * len(retries)
    attempt = 0
    while True:
        attempt += 1
        context = {"State": {"RetryCount": attempt - 1}}
        payload = fill_in(state["Parameters"], data, context)["Payload"]
        say(CYAN, f"Attempt {attempt}: invoking the Lambda function...")
        try:
            result = {"Payload": runner.invoke(payload), "StatusCode": 200}
        except FunctionError as e:
            error, cause = e.args
            say(RED, f"Attempt {attempt} failed: {error}: {cause}")
            i = find_rule(retries, error)
            if i is None or used[i] >= retries[i].get("MaxAttempts", 3):
                say(RED, "No retries left" if i is not None and attempt > 1 else "This error is not retried")
                raise StateError(error, cause) from None
            seconds = wait_time(retries[i], used[i])
            used[i] += 1
            say(YELLOW, f"Waiting {seconds:g} seconds before retry {used[i]} "
                        f"of {retries[i].get('MaxAttempts', 3)}...")
            time.sleep(seconds)
        else:
            say(GREEN, f"Attempt {attempt} succeeded!")
            if "ResultSelector" in state:
                result = fill_in(state["ResultSelector"], result, context)
            return result


def run(definition, data, runner):
    name = definition["StartAt"]
    while True:
        state = definition["States"][name]
        say(NC, f"State: {name} ({state['Type']})")
        following = state.get("Next")
        if state["Type"] == "Fail":
            raise StateError(state.get("Error", "Failed"), state.get("Cause", ""))
        if state["Type"] == "Task":
            try:
                data = put_result(data, run_task(state, data, runner), state.get("ResultPath", "$"))
            except StateError as e:
                i = find_rule(state.get("Catch", []), e.error)
                if i is None:
                    raise
                rule = state["Catch"][i]
                data = put_result(data, {"Error": e.error, "Cause": e.cause}, rule.get("ResultPath", "$"))
                following = rule["Next"]
        elif state["Type"] == "Pass":
            result = state.get("Result", data)
            if "Parameters" in state:
                result = fill_in(state["Parameters"], data, {"State": {"RetryCount": 0}})
            data = put_result(data, result, state.get("ResultPath", "$"))
        elif state["Type"] != "Succeed":
            raise SystemExit(f"{RED}✗ This script does not support {state['Type']} states{NC}")
        if not following:
            return data
        name = following


def main():
    stack_name, sample_id = sys.argv[1], sys.argv[2]
    definition, handler, function_name = load_deployment(stack_name)
    started = time.time()
    try:
        output = run(definition, {"sample_id": sample_id},
                     LambdaRunner(handler, function_name))
    except StateError as e:
        print(f"\n{RED}✗ Execution FAILED after {time.time() - started:.1f} seconds: {e}{NC}")
        sys.exit(1)
    print(f"\n{GREEN}✓ Execution SUCCEEDED after {time.time() - started:.1f} seconds{NC}")
    print(f"\n{CYAN}Output:{NC}\n{json.dumps(output, indent=2)}")


if __name__ == "__main__":
    main()

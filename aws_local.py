"""Run the AWS exercises against a simulated AWS on your own computer.

No AWS account is needed and nothing can be billed. The simulator is Moto
(https://docs.getmoto.org). In a notebook one folder below this file:

    import sys; sys.path.insert(0, "..")
    import aws_local
    aws_local.start()
    s3 = boto3.client("s3", endpoint_url=aws_local.endpoint())

Everything you create disappears when the notebook kernel stops.

For the exercises that use shell scripts (C08 and C09), run this file in its own
Terminal and leave it open:

    python aws_local.py
"""
import logging
import os
import socket
import time
import urllib.request

HOST = "127.0.0.1"
PORT = 5055  # Moto's default, 5000, is often taken by AirPlay on macOS
FAKE_ACCOUNT = "123456789012"

# None means "unset": these could otherwise override the simulator settings.
_SETTINGS = {
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-west-2",
    "AWS_REGION": None,
    "AWS_SESSION_TOKEN": None,
    "AWS_PROFILE": None,
    "AWS_DEFAULT_PROFILE": None,
    "AWS_IGNORE_CONFIGURED_ENDPOINT_URLS": None,
}

_server = None
_url = None


def _port_in_use(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((HOST, port)) == 0


def _is_moto(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/moto-api/", timeout=10) as r:
            return b"moto" in r.read().lower()
    except OSError:
        return False


def _reset_boto3():
    """Make boto3 forget any credentials it has already loaded."""
    import boto3
    boto3.DEFAULT_SESSION = None


def _use_simulator_settings(url):
    for key in [k for k in os.environ if k.startswith("AWS_ENDPOINT_URL")]:
        del os.environ[key]
    for key, value in _SETTINGS.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    os.environ["AWS_ENDPOINT_URL"] = url


def start(port=PORT):
    """Start the simulator (or reuse a running one) and point AWS tools at it."""
    global _server, _url
    url = f"http://{HOST}:{port}"
    _use_simulator_settings(url)
    try:
        import boto3
        from moto.server import ThreadedMotoServer
    except ImportError as e:
        raise ImportError(
            'Missing packages. Run:  pip install "moto[server]" boto3 awscli'
        ) from e
    _reset_boto3()

    if not _port_in_use(port):
        # Keep one log line per request out of the notebook output
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        try:
            import aws_local_aurora
            aws_local_aurora.install()
        except Exception as e:  # only the C08 CloudFormation exercise needs this
            print(f"Note: Aurora is not available in CloudFormation ({e!r})")
        _server = ThreadedMotoServer(ip_address=HOST, port=port, verbose=False)
        _server.start()
    elif not _is_moto(url):
        raise RuntimeError(
            f"Port {port} is used by another program. Close it, or try "
            f"aws_local.start(port={port + 1}) and use that port number in "
            "any `aws --endpoint-url` commands."
        )

    account = boto3.client("sts", endpoint_url=url).get_caller_identity()["Account"]
    if account != FAKE_ACCOUNT:
        raise RuntimeError("Not connected to the simulator.")
    _url = url

    print(f"✓ Simulated AWS is running at {url}")
    print(f"  See what you create: {url}/moto-api/")


def endpoint():
    """Return the simulator's address, for boto3's endpoint_url argument."""
    if _url is None:
        raise RuntimeError("The simulator is not running. Run aws_local.start() first.")
    return _url


def terminal_setup():
    """Print the commands that point a Terminal window at the simulator."""
    endpoint()  # stops here if the simulator is not running
    keys = ["AWS_ENDPOINT_URL"] + [k for k, v in _SETTINGS.items() if v]
    print("# macOS / Linux: paste into your Terminal")
    print("unset AWS_PROFILE AWS_SESSION_TOKEN")
    for key in keys:
        print(f"export {key}={os.environ[key]}")
    print("\n# Windows PowerShell: paste this instead")
    print("Remove-Item Env:AWS_PROFILE, Env:AWS_SESSION_TOKEN -ErrorAction Ignore")
    for key in keys:
        print(f'$env:{key}="{os.environ[key]}"')


def stop():
    """Stop the simulator. AWS calls will fail until you run start() again."""
    global _server, _url
    if _server is not None:
        _server.stop()
        _server = None
    _url = None
    print("Simulated AWS stopped. Run aws_local.start() to use it again.")


def main():
    """Run the simulator until Ctrl-C."""
    start(int(os.environ.get("AWS_LOCAL_PORT", PORT)))
    if _server is None:
        print("The simulator was already running, so there is nothing to keep open here.")
        return
    print("\nLeave this Terminal open, and use another one for the exercise.")
    print("Press Ctrl-C to stop. Everything you created will be deleted.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop()


if __name__ == "__main__":
    main()

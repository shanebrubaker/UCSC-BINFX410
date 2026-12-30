# Point `aws` commands in this Terminal at the simulated AWS.
#
# First start the simulator in another Terminal:   python aws_local.py
# Then, in the Terminal where you do the exercise:  source aws_local.sh
#
# The C08 and C09 scripts load this file themselves. After loading it, every
# `aws` command is sent to the simulator, whatever AWS settings you have.

export AWS_LOCAL_URL="http://127.0.0.1:${AWS_LOCAL_PORT:-5055}"

unset AWS_PROFILE AWS_DEFAULT_PROFILE AWS_SESSION_TOKEN
export AWS_ACCESS_KEY_ID=testing
export AWS_SECRET_ACCESS_KEY=testing
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
export AWS_ENDPOINT_URL="$AWS_LOCAL_URL"
export AWS_PAGER=""

aws() {
    command aws --endpoint-url "$AWS_LOCAL_URL" "$@"
}

_aws_local_check() {
    if ! (unset -f aws; command -v aws) > /dev/null 2>&1; then
        echo 'The AWS CLI is not installed. Run:  pip install "moto[server]" boto3 awscli' >&2
        return 1
    fi
    if ! curl -s --noproxy '*' --max-time 10 "$AWS_LOCAL_URL/moto-api/" | grep -qi moto; then
        echo "The simulated AWS is not running." >&2
        echo "Open another Terminal in the course folder (the one with aws_local.py) and run:" >&2
        echo "    python aws_local.py" >&2
        return 1
    fi
    echo "Using the simulated AWS at $AWS_LOCAL_URL"
}
_aws_local_check

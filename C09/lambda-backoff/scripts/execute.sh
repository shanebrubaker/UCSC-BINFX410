#!/bin/bash

################################################################################
# Step Functions Execution Script
################################################################################
#
# This script runs the deployed Step Functions workflow and shows the retries.
#
# The simulated AWS stores the workflow but does not run it, so this script
# calls run_workflow.py, which follows the same steps on your computer.
# On AWS you would use:  aws stepfunctions start-execution
#
# Usage:
#   ./scripts/execute.sh [stack-name] [sample-id]
#
# Example:
#   ./scripts/execute.sh bioinfo-stepfunctions-demo SAMPLE_RNA_SEQ_001
#
################################################################################

set -e  # Exit on error
set -u  # Exit on undefined variable

# Color codes
RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
BLUE=$'\033[0;34m'
NC=$'\033[0m'

# Configuration
STACK_NAME="${1:-bioinfo-stepfunctions-demo}"
SAMPLE_ID="${2-SAMPLE_$(date +%s)_RNA_SEQ}"
REGION="${AWS_DEFAULT_REGION:-us-east-1}"

################################################################################
# Helper Functions
################################################################################

print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Send every aws command to the simulated AWS (stops here if it is not running)
source "$(dirname "${BASH_SOURCE[0]}")/../../../aws_local.sh"

################################################################################
# Get State Machine ARN
################################################################################

print_header "Executing Step Functions State Machine"

print_info "Retrieving state machine ARN from stack: $STACK_NAME"

STATE_MACHINE_ARN=$(aws cloudformation describe-stacks \
    --stack-name "$STACK_NAME" \
    --region "$REGION" \
    --query 'Stacks[0].Outputs[?OutputKey==`StateMachineArn`].OutputValue' \
    --output text 2>/dev/null)

if [ -z "$STATE_MACHINE_ARN" ]; then
    print_error "Could not find state machine ARN"
    print_info "Make sure the stack is deployed: ./scripts/deploy.sh"
    exit 1
fi

print_success "State Machine ARN: $STATE_MACHINE_ARN"

################################################################################
# Run the Workflow
################################################################################

print_header "Running the Workflow"

print_info "Sample ID: $SAMPLE_ID"
print_info "This takes up to about 65 seconds, depending on the number of retries"
echo ""

# Note when we started, so we only show logs from this run
START_MS=$(($(date +%s) * 1000))

# A failed workflow is a normal result here, so keep going to show the logs
python3 "$(dirname "${BASH_SOURCE[0]}")/run_workflow.py" "$STACK_NAME" "$SAMPLE_ID" \
    || print_info "The workflow did not succeed (see above)"

################################################################################
# CloudWatch Logs
################################################################################

print_header "CloudWatch Logs"

LAMBDA_NAME=$(aws cloudformation describe-stacks \
    --stack-name "$STACK_NAME" \
    --region "$REGION" \
    --query 'Stacks[0].Outputs[?OutputKey==`LambdaFunctionName`].OutputValue' \
    --output text 2>/dev/null)

LOG_GROUP="/aws/lambda/$LAMBDA_NAME"

print_info "Lambda logs from this run:"
echo ""

aws logs filter-log-events \
    --log-group-name "$LOG_GROUP" \
    --start-time "$START_MS" \
    --region "$REGION" \
    --query 'events[*].message' \
    --output json | jq -r '.[]'

################################################################################
# Summary
################################################################################

print_header "Summary"

cat << EOF

${YELLOW}View Details:${NC}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. View all logs for this function:
   source ../../aws_local.sh
   aws logs filter-log-events --log-group-name ${LOG_GROUP} --query 'events[*].[message]' --output text

2. Run the workflow again:
   ./scripts/execute.sh ${STACK_NAME} SAMPLE_NEW_001

${YELLOW}Learning Points:${NC}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Notice the time intervals between retry attempts (exponential backoff)
- Observe how failures are automatically retried up to 5 times
- Check CloudWatch logs to see detailed attempt information
- Read TUTORIAL.md for more about retry patterns in bioinformatics

EOF

print_success "Done!"

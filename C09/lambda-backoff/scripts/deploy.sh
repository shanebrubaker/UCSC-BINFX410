#!/bin/bash

################################################################################
# Bioinformatics Step Functions Deployment Script
################################################################################
#
# This script deploys the project to the simulated AWS using CloudFormation.
#
# Prerequisites:
# - The simulated AWS is running (python aws_local.py, in another Terminal)
# - AWS CLI and jq installed
#
# Usage:
#   ./scripts/deploy.sh [stack-name]
#
# Example:
#   ./scripts/deploy.sh bioinfo-stepfunctions-demo
#
################################################################################

set -e  # Exit on error
set -u  # Exit on undefined variable

# Color codes for output
RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
BLUE=$'\033[0;34m'
NC=$'\033[0m' # No Color

# Configuration
STACK_NAME="${1:-bioinfo-stepfunctions-demo}"
REGION="${AWS_DEFAULT_REGION:-us-east-1}"
TEMPLATE_FILE="infrastructure/cloudformation.yaml"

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

################################################################################
# Pre-deployment Checks
################################################################################

print_header "Pre-Deployment Checks"

# Send every aws command to the simulated AWS (stops here if it is not running)
source "$(dirname "${BASH_SOURCE[0]}")/../../../aws_local.sh"

if ! command -v jq &> /dev/null; then
    print_error "jq is not installed (see README.md)"
    exit 1
fi
print_info "Region: $REGION"

# Check if template file exists
if [ ! -f "$TEMPLATE_FILE" ]; then
    print_error "CloudFormation template not found: $TEMPLATE_FILE"
    exit 1
fi
print_success "CloudFormation template found"

# Validate CloudFormation template
print_info "Validating CloudFormation template..."
if aws cloudformation validate-template --template-body file://$TEMPLATE_FILE &> /dev/null; then
    print_success "Template validation passed"
else
    print_error "Template validation failed"
    exit 1
fi

################################################################################
# Deployment
################################################################################

print_header "Deploying Stack: $STACK_NAME"

# Check if stack already exists
if aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$REGION" &> /dev/null; then
    print_info "Stack already exists. Updating..."
    OPERATION="update-stack"
    WAIT_CONDITION="stack-update-complete"
else
    print_info "Creating new stack..."
    OPERATION="create-stack"
    WAIT_CONDITION="stack-create-complete"
fi

# Deploy CloudFormation stack
print_info "Deploying CloudFormation stack..."

aws cloudformation $OPERATION \
    --stack-name "$STACK_NAME" \
    --template-body file://$TEMPLATE_FILE \
    --capabilities CAPABILITY_NAMED_IAM \
    --region "$REGION" \
    --tags \
        Key=Project,Value=BioinformaticsStepFunctions \
        Key=Environment,Value=Learning \
        Key=ManagedBy,Value=Script

# Wait for stack operation to complete
print_info "Waiting for stack operation to complete..."
if aws cloudformation wait $WAIT_CONDITION \
    --stack-name "$STACK_NAME" \
    --region "$REGION"; then
    print_success "Stack deployment completed successfully!"
else
    print_error "Stack deployment failed"
    print_info "See the reasons with: aws cloudformation describe-stack-events --stack-name $STACK_NAME"
    exit 1
fi

################################################################################
# Retrieve Outputs
################################################################################

print_header "Deployment Information"

# Get stack outputs
OUTPUTS=$(aws cloudformation describe-stacks \
    --stack-name "$STACK_NAME" \
    --region "$REGION" \
    --query 'Stacks[0].Outputs' \
    --output json)

# Extract specific outputs
LAMBDA_NAME=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="LambdaFunctionName") | .OutputValue')
STATE_MACHINE_ARN=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="StateMachineArn") | .OutputValue')

print_success "Lambda Function: $LAMBDA_NAME"
print_success "State Machine ARN: $STATE_MACHINE_ARN"

################################################################################
# Next Steps
################################################################################

print_header "Deployment Complete!"

cat << EOF

${GREEN}✓ All resources deployed successfully!${NC}

${YELLOW}Next Steps:${NC}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Run the workflow and watch the retries:
   ./scripts/execute.sh

2. See what you created:
   ${AWS_LOCAL_URL}/moto-api/

3. Read the tutorial:
   cat TUTORIAL.md

${YELLOW}Cleanup:${NC}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
When finished learning, remove all resources:
   ./scripts/cleanup.sh ${STACK_NAME}

${YELLOW}Support:${NC}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Questions? Check README.md and TUTORIAL.md

EOF

print_success "Setup complete! Happy learning! 🧬"

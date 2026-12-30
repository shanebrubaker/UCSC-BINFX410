#!/bin/bash

# Aurora Serverless v2 CloudFormation Deployment Script
# This script helps you deploy, update, and manage your Aurora Serverless stack
#
# Everything runs on the simulated AWS on your own computer. Start it first, in
# another Terminal:  python aws_local.py
#
# The simulator creates the stack and all of its resources, but no database
# server is started, so you cannot connect to the cluster with psql.
#
# On a real AWS account this stack would cost about $43-$100+ per month.

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
STACK_NAME="${STACK_NAME:-aurora-serverless-stack}"
TEMPLATE_FILE="aurora-serverless.yaml"
PARAMETERS_FILE="parameters.json"
REGION="${AWS_REGION:-us-east-1}"

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Send every aws command to the simulated AWS (stops here if it is not running)
use_simulator() {
    source "$(dirname "${BASH_SOURCE[0]}")/../../aws_local.sh"
}

# Function to validate template
# Checks the template for errors. This does not create any resources.
validate_template() {
    print_info "Validating CloudFormation template..."

    if aws cloudformation validate-template \
        --template-body file://${TEMPLATE_FILE} \
        --region ${REGION} > /dev/null; then
        print_success "Template is valid"
    else
        print_error "Template validation failed"
        exit 1
    fi
}

# Function to check if stack exists
stack_exists() {
    aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${REGION} > /dev/null 2>&1
}

# Function to create stack
# Submits the template to CloudFormation, which creates:
#   - 1 VPC with 2 private subnets across different Availability Zones
#   - 1 Internet Gateway and route table
#   - 1 Security Group for database access control
#   - 1 RDS DB Subnet Group
#   - 1 Aurora Serverless v2 PostgreSQL cluster
#   - 1 Aurora DB Instance (db.serverless class)
#   - 1 Secrets Manager secret
#
# The `wait stack-create-complete` call blocks until all resources are ready.
# That is immediate here, but takes 5-15 minutes for a real Aurora cluster.
create_stack() {
    print_info "Creating stack: ${STACK_NAME}"

    aws cloudformation create-stack \
        --stack-name ${STACK_NAME} \
        --template-body file://${TEMPLATE_FILE} \
        --parameters file://${PARAMETERS_FILE} \
        --region ${REGION} \
        --tags Key=Environment,Value=Development Key=ManagedBy,Value=CloudFormation

    print_info "Stack creation initiated. Waiting for completion..."

    # This blocks until the stack reaches CREATE_COMPLETE or CREATE_FAILED status
    aws cloudformation wait stack-create-complete \
        --stack-name ${STACK_NAME} \
        --region ${REGION}

    print_success "Stack created successfully!"
    get_outputs
}

# Function to update stack
# update-stack applies a new version of the template to an existing stack. CloudFormation computes a diff between the current template
# and the new one and only modifies resources that changed.
# Some changes (e.g., engine version, encryption settings) cause a resource
# replacement, which means the old resource is deleted and a new one is created.
# This can cause downtime for database resources.
update_stack() {
    print_info "Updating stack: ${STACK_NAME}"

    # On AWS, an update that changes nothing is reported as an error
    if ! RESULT=$(aws cloudformation update-stack \
        --stack-name ${STACK_NAME} \
        --template-body file://${TEMPLATE_FILE} \
        --parameters file://${PARAMETERS_FILE} \
        --region ${REGION} 2>&1); then
        if echo "${RESULT}" | grep -q "No updates are to be performed"; then
            print_warning "No updates are to be performed"
            return 0
        fi
        print_error "${RESULT}"
        exit 1
    fi

    print_info "Stack update initiated. Waiting for completion..."

    aws cloudformation wait stack-update-complete \
        --stack-name ${STACK_NAME} \
        --region ${REGION}

    print_success "Stack updated successfully!"
}

# Function to delete stack
# delete-stack removes all resources in the stack in reverse dependency order.
# Because the Aurora cluster has DeletionPolicy: Snapshot, AWS would first take a
# final DB snapshot, which is billed until you delete it. The simulator does not.
delete_stack() {
    print_warning "Are you sure you want to delete stack ${STACK_NAME}? (yes/no)"
    read -r response

    if [[ "$response" != "yes" ]]; then
        print_info "Deletion cancelled"
        return 0
    fi

    print_info "Deleting stack: ${STACK_NAME}"

    aws cloudformation delete-stack \
        --stack-name ${STACK_NAME} \
        --region ${REGION}

    print_info "Stack deletion initiated. Waiting for completion..."

    aws cloudformation wait stack-delete-complete \
        --stack-name ${STACK_NAME} \
        --region ${REGION}

    print_success "Stack deleted successfully!"
}

# Function to get stack outputs
get_outputs() {
    print_info "Stack outputs for ${STACK_NAME}:"
    echo ""

    aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${REGION} \
        --query 'Stacks[0].Outputs[*].[OutputKey,OutputValue,Description]' \
        --output table
}

# Function to get stack status
get_status() {
    print_info "Stack status for ${STACK_NAME}:"

    STATUS=$(aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${REGION} \
        --query 'Stacks[0].StackStatus' \
        --output text)

    echo ""
    echo "Status: ${STATUS}"
    echo ""

    # Show recent events
    print_info "Recent stack events:"
    aws cloudformation describe-stack-events \
        --stack-name ${STACK_NAME} \
        --region ${REGION} \
        --max-items 10 \
        --query 'StackEvents[*].[Timestamp,ResourceStatus,ResourceType,LogicalResourceId]' \
        --output table
}

# Function to get connection info
get_connection_info() {
    print_info "Database connection information:"
    echo ""

    OUTPUTS=$(aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${REGION} \
        --query 'Stacks[0].Outputs')

    ENDPOINT=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="ClusterEndpoint") | .OutputValue')
    PORT=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="ClusterPort") | .OutputValue')
    DATABASE=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="DatabaseName") | .OutputValue')

    echo "Endpoint: ${ENDPOINT}"
    echo "Port: ${PORT}"
    echo "Database: ${DATABASE}"
    echo ""
    echo "On AWS, you would connect with this command (there is no database here):"
    echo "psql -h ${ENDPOINT} -p ${PORT} -U dbadmin -d ${DATABASE}"
}

# Function to display usage
usage() {
    cat << EOF
Aurora Serverless v2 CloudFormation Deployment Script

Runs on the simulated AWS. Start it first, in another Terminal:
    python aws_local.py

Usage: $0 [COMMAND] [OPTIONS]

Commands:
    create      Create a new stack
    update      Update an existing stack
    delete      Delete the stack
    status      Show stack status and recent events
    outputs     Show stack outputs
    connect     Show database connection information
    validate    Validate the CloudFormation template
    help        Show this help message

Options:
    --stack-name NAME       Name of the CloudFormation stack (default: aurora-serverless-stack)
    --region REGION         AWS region (default: us-east-1)
    --parameters FILE       Parameters file (default: parameters.json)

Environment Variables:
    STACK_NAME              Override default stack name
    AWS_REGION              Override default region

Examples:
    $0 validate
    $0 create
    $0 status
    $0 outputs
    $0 update
    $0 delete

EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --stack-name)
            STACK_NAME="$2"
            shift 2
            ;;
        --region)
            REGION="$2"
            shift 2
            ;;
        --parameters)
            PARAMETERS_FILE="$2"
            shift 2
            ;;
        create|update|delete|status|outputs|connect|validate|help)
            COMMAND="$1"
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Main execution
main() {
    case ${COMMAND} in
        help|"") ;;
        *) use_simulator ;;
    esac

    case ${COMMAND} in
        create)
            validate_template
            if stack_exists; then
                print_error "Stack ${STACK_NAME} already exists. Use 'update' to modify it."
                exit 1
            fi
            create_stack
            ;;
        update)
            validate_template
            if ! stack_exists; then
                print_error "Stack ${STACK_NAME} does not exist. Use 'create' to create it."
                exit 1
            fi
            update_stack
            ;;
        delete)
            if ! stack_exists; then
                print_error "Stack ${STACK_NAME} does not exist."
                exit 1
            fi
            delete_stack
            ;;
        status)
            if ! stack_exists; then
                print_error "Stack ${STACK_NAME} does not exist."
                exit 1
            fi
            get_status
            ;;
        outputs)
            if ! stack_exists; then
                print_error "Stack ${STACK_NAME} does not exist."
                exit 1
            fi
            get_outputs
            ;;
        connect)
            if ! stack_exists; then
                print_error "Stack ${STACK_NAME} does not exist."
                exit 1
            fi
            get_connection_info
            ;;
        validate)
            validate_template
            ;;
        help|"")
            usage
            ;;
        *)
            print_error "Unknown command: ${COMMAND}"
            usage
            exit 1
            ;;
    esac
}

main

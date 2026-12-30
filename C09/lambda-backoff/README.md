# AWS Step Functions Educational Project: Exponential Backoff Retry Pattern

## 🧬 For Bioinformatics Students Learning Cloud Orchestration

This educational project demonstrates **exponential backoff retry logic** using AWS Step Functions and Lambda, a critical pattern for building resilient bioinformatics pipelines that interact with unreliable external APIs.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Learning Objectives](#learning-objectives)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Deployment Options](#deployment-options)
- [Usage Examples](#usage-examples)
- [Troubleshooting](#troubleshooting)
- [Learning Resources](#learning-resources)
- [Cleanup](#cleanup)

---

## 🎯 Overview

This project simulates a common bioinformatics scenario: **calling an unreliable external API** (such as NCBI, UniProt, or UCSC Genome Browser) that may fail due to:
- Rate limiting (HTTP 429)
- Temporary service unavailability (HTTP 503)
- Network timeouts
- Internal server errors (HTTP 500)

Everything runs on a **simulated AWS on your own computer**, so you do not need an AWS account and nothing can be billed. You deploy with the same CloudFormation template and AWS CLI commands you would use on AWS. The simulator stores the workflow but does not run it, so `scripts/run_workflow.py` runs it for you, with the same retry rules and waits.

You'll learn how AWS Step Functions automatically handles these failures using **exponential backoff retry logic**, preventing overwhelming the failing service while maximizing success rates.

### Why This Matters in Bioinformatics

Real-world genomics workflows often involve:
- Fetching sequences from NCBI Entrez API
- Querying protein databases (UniProt, PDB)
- Accessing cloud-based analysis services
- Retrieving reference genomes from UCSC

These APIs have **rate limits** and can experience **transient failures**. Without proper retry logic, your entire pipeline could fail due to a single temporary network issue.

---

## 🎓 Learning Objectives

By completing this project, you will:

1. **Understand exponential backoff** and its mathematical properties
2. **Deploy AWS Step Functions** with retry policies
3. **Create Lambda functions** with proper error handling
4. **Monitor executions** using CloudWatch Logs
5. **Implement Infrastructure as Code** with CloudFormation
6. **Apply cloud patterns** to bioinformatics workflows

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Step Functions                           │
│                  State Machine with                         │
│                 Exponential Backoff                         │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Retry Configuration:                                │   │
│  │ • IntervalSeconds: 2                                │   │
│  │ • MaxAttempts: 5                                    │   │
│  │ • BackoffRate: 2.0                                  │   │
│  │                                                     │   │
│  │ Timeline:                                           │   │
│  │   Attempt 1: Immediate                              │   │
│  │   Attempt 2: Wait 2s                                │   │
│  │   Attempt 3: Wait 4s                                │   │
│  │   Attempt 4: Wait 8s                                │   │
│  │   Attempt 5: Wait 16s                               │   │
│  │   Attempt 6: Wait 32s                               │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│                           │ Invokes (with retries)          │
│                           ▼                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │           Lambda Function                           │   │
│  │    Unreliable API Simulator                         │   │
│  │    (60% failure rate)                               │   │
│  │                                                     │   │
│  │  Simulates:                                         │   │
│  │  • HTTP 503 (Service Unavailable)                   │   │
│  │  • HTTP 429 (Rate Limit Exceeded)                   │   │
│  │  • HTTP 500 (Internal Server Error)                 │   │
│  │  • Network timeouts                                 │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│                           │ Logs                            │
│                           ▼                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │          CloudWatch Logs                            │   │
│  │    • Execution history                              │   │
│  │    • Retry attempts                                 │   │
│  │    • Timestamps                                     │   │
│  │    • Error details                                  │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## ✅ Prerequisites

### Required

1. **Python 3** with these packages, which include the simulated AWS (Moto) and the AWS CLI:
   ```bash
   pip install "moto[server]" boto3 awscli
   ```

2. **jq** (JSON processor for scripts)
   ```bash
   # macOS
   brew install jq

   # Linux
   sudo apt-get install jq

   # Windows
   # Download from: https://stedolan.github.io/jq/
   ```

### Recommended

- Basic understanding of Python
- Familiarity with command-line interfaces

---

## 🚀 Quick Start

### 1. Start the Simulated AWS

In a separate Terminal, go to the course folder (the one with `aws_local.py`) and run:

```bash
pip install "moto[server]" boto3 awscli
python aws_local.py
```

Leave that Terminal open while you work. Closing it deletes everything you created in the simulator.

Then, in your first Terminal, go to this folder (`C09/lambda-backoff`).

### 2. Make Scripts Executable

```bash
chmod +x scripts/*.sh
```

### 3. Deploy the Infrastructure

```bash
./scripts/deploy.sh
```

This will:
- Check that the simulated AWS is running
- Create CloudFormation stack
- Deploy Lambda function
- Create Step Functions state machine
- Configure IAM roles
- Set up CloudWatch logging

### 4. Execute the State Machine

```bash
./scripts/execute.sh
```

This will:
- Run the deployed workflow
- Display retry attempts
- Show final results

### 5. View Results

Open http://127.0.0.1:5055/moto-api/ in your browser to see everything you created in the simulator.

### 6. Clean Up (When Finished)

```bash
./scripts/cleanup.sh
```

This removes all of the resources. On a real AWS account, this is what stops charges.

---

## 📁 Project Structure

```
.
├── README.md                           # This file
├── TUTORIAL.md                         # Detailed learning guide
│
├── lambda/
│   └── unreliable_api_simulator.py     # Lambda function (Python 3.12)
│
├── infrastructure/
│   ├── cloudformation.yaml             # Complete IaC template
│   ├── state-machine-definition.json   # Production state machine
│   └── state-machine-definition-commented.json  # Educational version
│
├── scripts/
│   ├── deploy.sh                       # Deployment automation
│   ├── execute.sh                      # Runs the workflow and shows the logs
│   ├── run_workflow.py                 # Follows the state machine, with retries
│   └── cleanup.sh                      # Resource cleanup
│
└── examples/
    └── sample-output.txt               # Expected execution output
```

---

## 🔧 Deployment Options

### Option 1: Automated Script (Recommended)

```bash
./scripts/deploy.sh [stack-name]
```

**Pros:** Simple, automated, includes validation
**Best for:** Most students

### Option 2: Manual CloudFormation

```bash
source ../../aws_local.sh   # sends aws commands in this Terminal to the simulator

aws cloudformation create-stack \
  --stack-name bioinfo-stepfunctions-demo \
  --template-body file://infrastructure/cloudformation.yaml \
  --capabilities CAPABILITY_NAMED_IAM \
  --region us-east-1
```

**Pros:** More control, good for learning AWS CLI
**Best for:** Students comfortable with AWS CLI

---

## 💡 Usage Examples

### Execute with Custom Sample ID

```bash
./scripts/execute.sh bioinfo-stepfunctions-demo SAMPLE_RNA_SEQ_001
```

### View CloudWatch Logs

```bash
source ../../aws_local.sh   # once per Terminal

aws logs filter-log-events --log-group-name /aws/lambda/bioinfo-stepfunctions-demo-unreliable-api \
  --query 'events[*].[message]' --output text
```

### Execute via AWS CLI

On AWS, you would start the workflow with this command. The simulator accepts it but does not run your function, so use `./scripts/execute.sh` instead.

```bash
aws stepfunctions start-execution \
  --state-machine-arn arn:aws:states:us-east-1:123456789012:stateMachine:bioinfo-stepfunctions-demo-retry-demo \
  --input '{"sample_id":"SAMPLE_12345"}'
```

### Test Lambda Locally

```bash
cd lambda
python3 unreliable_api_simulator.py
```

---

## 🐛 Troubleshooting

### Issue: "The simulated AWS is not running"

**Solution:** Start it in another Terminal, from the course folder, and leave it open:
```bash
python aws_local.py
```

### Issue: "Could not find state machine ARN"

**Cause:** The workflow is not deployed. This also happens after the simulator restarts, because it starts empty.

**Solution:**
```bash
./scripts/deploy.sh
```

### Issue: The execution succeeds immediately

**Cause:** This is normal. With a 60% failure rate, about 40% of runs succeed on the first try.

**Solution:** Run it a few more times.

### Issue: jq command not found

**Solution:** Install jq
```bash
# macOS
brew install jq

# Linux
sudo apt-get install jq
```

---

## 📚 Learning Resources

### Included in This Project

1. **TUTORIAL.md** - Comprehensive learning guide covering:
   - Exponential backoff mathematics
   - Step Functions concepts
   - Real-world bioinformatics applications
   - CloudWatch log analysis

2. **Commented Code** - All files include detailed educational comments

3. **Sample Output** - `examples/sample-output.txt` shows expected results

### External Resources

**AWS Documentation:**
- [Step Functions Developer Guide](https://docs.aws.amazon.com/step-functions/latest/dg/)
- [Lambda Developer Guide](https://docs.aws.amazon.com/lambda/latest/dg/)
- [CloudWatch Logs](https://docs.aws.amazon.com/cloudwatch/latest/logs/)

**Bioinformatics APIs:**
- [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/)
- [UniProt REST API](https://www.uniprot.org/help/api)
- [UCSC Genome Browser API](https://genome.ucsc.edu/goldenPath/help/api.html)

**Retry Patterns:**
- [AWS Architecture Blog - Retry Strategies](https://aws.amazon.com/blogs/architecture/)
- [Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)

---

## 🧹 Cleanup

### Quick Cleanup

```bash
./scripts/cleanup.sh
```

This removes:
- CloudFormation stack
- Lambda function
- Step Functions state machine
- IAM roles
- CloudWatch log groups (optional)

### Manual Cleanup

If the script fails, remove the resources manually, or just restart the simulator:

```bash
source ../../aws_local.sh

# 1. Delete CloudFormation stack
aws cloudformation delete-stack --stack-name bioinfo-stepfunctions-demo

# 2. Wait for deletion
aws cloudformation wait stack-delete-complete --stack-name bioinfo-stepfunctions-demo

# 3. Delete log groups (if needed)
aws logs delete-log-group --log-group-name /aws/lambda/bioinfo-stepfunctions-demo-unreliable-api
aws logs delete-log-group --log-group-name /aws/vendedlogs/states/bioinfo-stepfunctions-demo-retry-demo
```

### Verification

Confirm all resources deleted:

```bash
source ../../aws_local.sh

# Should return error: Stack not found
aws cloudformation describe-stacks --stack-name bioinfo-stepfunctions-demo
```

---

## 🤝 Contributing

This is an educational project. Suggestions for improvements:

1. Fork the repository
2. Make your changes
3. Test thoroughly
4. Submit a pull request

Areas for contribution:
- Additional bioinformatics use cases
- Different retry strategies
- Integration with other AWS services
- Multi-region examples

---

## 📄 License

MIT License - Free to use for educational purposes

---

## 🎓 Next Steps

After completing this project:

1. **Read TUTORIAL.md** for deeper understanding
2. **Modify retry parameters** and observe behavior changes
3. **Integrate with real APIs** (NCBI, UniProt)
4. **Add S3 storage** for results
5. **Implement parallel processing** with Map states
6. **Build complete genomics pipeline**

---

## 📧 Support

Questions or issues?

1. Check `TUTORIAL.md` for detailed explanations
2. Review CloudWatch logs for execution details
3. Consult AWS documentation links above
4. Open an issue in the repository

---

## 🏆 Learning Checkpoints

Mark your progress:

- [ ] Successfully deployed infrastructure
- [ ] Executed state machine and observed retries
- [ ] Reviewed CloudWatch logs
- [ ] Understood exponential backoff calculations
- [ ] Modified retry parameters
- [ ] Read complete tutorial
- [ ] Cleaned up all resources
- [ ] Applied pattern to own project

**Congratulations on learning AWS Step Functions!** 🎉

---

**Last Updated:** 2026-01-05
**AWS SDK Version:** boto3 (Python 3.12)
**Region:** us-east-1 (simulated)

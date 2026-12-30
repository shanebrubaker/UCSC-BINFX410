# Quick Start Guide

## 5-Minute Setup

### Step 1: Start the Simulated AWS

No AWS account is needed. In a separate Terminal, go to the course folder (the one with `aws_local.py`) and run:

```bash
pip install "moto[server]" boto3 awscli
python aws_local.py
```

Leave that Terminal open while you work. Closing it deletes everything you created in the simulator.

You also need `jq` (see `README.md`). Run the remaining steps from this folder, in your first Terminal.

### Step 2: Deploy
```bash
chmod +x scripts/*.sh
./scripts/deploy.sh
```

### Step 3: Execute
```bash
./scripts/execute.sh
```
**Watch:** Retry attempts in real-time

### Step 4: View Logs
```bash
source ../../aws_local.sh   # once per Terminal
aws logs filter-log-events --log-group-name /aws/lambda/bioinfo-stepfunctions-demo-unreliable-api \
  --query 'events[*].[message]' --output text
```

### Step 5: Clean Up
```bash
./scripts/cleanup.sh
```

---

## Common Commands

### Deploy
```bash
./scripts/deploy.sh [stack-name]
```

### Execute
```bash
./scripts/execute.sh [stack-name] [sample-id]
```

### View Logs
```bash
aws logs filter-log-events --log-group-name /aws/lambda/<function-name> \
  --query 'events[*].[message]' --output text
```

### Cleanup
```bash
./scripts/cleanup.sh [stack-name]
```

---

## What You'll Learn

✓ Exponential backoff retry logic
✓ AWS Step Functions orchestration
✓ Lambda error handling
✓ CloudWatch monitoring
✓ Infrastructure as Code

---

## Next Steps

1. Read `README.md` for complete overview
2. Study `TUTORIAL.md` for deep dive
3. Check `examples/sample-output.txt` for expected results
4. Modify retry parameters and observe changes

---

## Support

Check `README.md` troubleshooting section or review CloudWatch logs.

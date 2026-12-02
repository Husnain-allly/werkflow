"""Build and deploy the API to AWS Lambda (container image + public Function URL).

Usage:
  python scripts/deploy_aws_lambda.py --profile werkflow --region eu-north-1 [--model qwen/qwen3.8-27b]

Idempotent: creates on the first run, updates afterwards. Steps:
  1. stage files and build an arm64 image (Docker)
  2. ECR repository + push
  3. IAM execution role (CloudWatch Logs only)
  4. Lambda function (create or update code/config)
  5. Function URL (public) + the two invoke permissions it needs
GROQ_API_KEY is read from the environment or .env and set as a Lambda environment
variable (encrypted at rest); it is never written into the image.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from deploy_hf_space import read_env_key, stage  # noqa: E402

NAME = "werkflow-api"
TRUST = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}],
}


def aws(args: list[str], ctx: dict, check: bool = True, quiet: bool = False) -> dict | None:
    cmd = ["aws", *args, "--profile", ctx["profile"], "--region", ctx["region"], "--output", "json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if check:
            sys.exit(f"aws {' '.join(args[:2])} failed:\n{r.stderr}")
        if not quiet:
            print(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "error")
        return None
    return json.loads(r.stdout) if r.stdout.strip() else {}


def wait_ready(ctx: dict) -> None:
    for _ in range(120):
        c = aws(["lambda", "get-function-configuration", "--function-name", NAME], ctx)
        if c["State"] == "Active" and c.get("LastUpdateStatus") in (None, "Successful"):
            return
        if c.get("LastUpdateStatus") == "Failed" or c["State"] == "Failed":
            sys.exit(f"function update failed: {c.get('LastUpdateStatusReason') or c.get('StateReason')}")
        time.sleep(5)
    sys.exit("timed out waiting for the function")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="werkflow")
    p.add_argument("--region", default="eu-north-1")
    p.add_argument("--model", default=None, help="Groq model id (WERKFLOW_LLM_MODEL)")
    p.add_argument("--memory", type=int, default=3008)
    p.add_argument("--cors", default="*", help="allowed origins, comma-separated (set to the Amplify URL later)")
    args = p.parse_args()
    ctx = {"profile": args.profile, "region": args.region}

    key = read_env_key("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not found in the environment or .env")
    account = aws(["sts", "get-caller-identity"], ctx)["Account"]
    registry = f"{account}.dkr.ecr.{args.region}.amazonaws.com"
    image = f"{registry}/{NAME}:{time.strftime('%Y%m%d-%H%M%S')}"

    # 1. build
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        shutil.copy(ROOT / "deploy/aws/Dockerfile.lambda", Path(tmp) / "Dockerfile")
        print(f"building {image} ...")
        subprocess.run(["docker", "buildx", "build", "--platform", "linux/arm64", "--provenance=false",
                        "--load", "-t", image, tmp], check=True)

    # 2. ECR
    if aws(["ecr", "describe-repositories", "--repository-names", NAME], ctx, check=False, quiet=True) is None:
        aws(["ecr", "create-repository", "--repository-name", NAME, "--image-scanning-configuration", "scanOnPush=true"], ctx)
        # Keep only the 3 newest images (storage costs).
        policy = {"rules": [{"rulePriority": 1, "description": "keep 3", "selection": {
            "tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 3}, "action": {"type": "expire"}}]}
        aws(["ecr", "put-lifecycle-policy", "--repository-name", NAME, "--lifecycle-policy-text", json.dumps(policy)], ctx)
    pw = subprocess.run(["aws", "ecr", "get-login-password", "--profile", args.profile, "--region", args.region],
                        capture_output=True, text=True, check=True).stdout
    subprocess.run(["docker", "login", "--username", "AWS", "--password-stdin", registry], input=pw, text=True,
                   check=True, capture_output=True)
    print("pushing image ...")
    subprocess.run(["docker", "push", image], check=True)

    # 3. IAM role (logs only: the function calls no other AWS service)
    role = aws(["iam", "get-role", "--role-name", f"{NAME}-role"], ctx, check=False, quiet=True)
    if role is None:
        role = aws(["iam", "create-role", "--role-name", f"{NAME}-role", "--assume-role-policy-document", json.dumps(TRUST)], ctx)
        aws(["iam", "attach-role-policy", "--role-name", f"{NAME}-role", "--policy-arn",
             "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"], ctx)
        time.sleep(10)  # new roles take a few seconds before Lambda can assume them
    role_arn = role["Role"]["Arn"]

    # 4. function. Env vars go through a temp file so the key is not on the command line.
    env = {"Variables": {"GROQ_API_KEY": key, "WERKFLOW_CORS": args.cors}}
    if args.model:
        env["Variables"]["WERKFLOW_LLM_MODEL"] = args.model
    fd, env_path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(env, f)
        common = ["--memory-size", str(args.memory), "--timeout", "120", "--environment", f"file://{env_path}"]
        exists = aws(["lambda", "get-function", "--function-name", NAME], ctx, check=False, quiet=True) is not None
        if not exists:
            aws(["lambda", "create-function", "--function-name", NAME, "--package-type", "Image",
                 "--code", f"ImageUri={image}", "--role", role_arn, "--architectures", "arm64", *common], ctx)
            wait_ready(ctx)
        else:
            aws(["lambda", "update-function-code", "--function-name", NAME, "--image-uri", image], ctx)
            wait_ready(ctx)
            aws(["lambda", "update-function-configuration", "--function-name", NAME, *common], ctx)
            wait_ready(ctx)
    finally:
        os.remove(env_path)

    # 5. public Function URL: needs BOTH InvokeFunctionUrl and InvokeFunction (via URL only).
    url = aws(["lambda", "get-function-url-config", "--function-name", NAME], ctx, check=False, quiet=True)
    if url is None:
        url = aws(["lambda", "create-function-url-config", "--function-name", NAME, "--auth-type", "NONE"], ctx)
        aws(["lambda", "add-permission", "--function-name", NAME, "--statement-id", "public-url",
             "--action", "lambda:InvokeFunctionUrl", "--principal", "*", "--function-url-auth-type", "NONE"], ctx)
        aws(["lambda", "add-permission", "--function-name", NAME, "--statement-id", "public-url-invoke",
             "--action", "lambda:InvokeFunction", "--principal", "*", "--invoked-via-function-url"], ctx)
    print(f"\nDeployed. API URL: {url['FunctionUrl']}")
    print(f"Health check: {url['FunctionUrl']}api/health   (first call after idle takes ~30-40 s)")


if __name__ == "__main__":
    main()

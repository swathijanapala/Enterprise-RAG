# AWS deployment (ECS Fargate, ap-southeast-2)

The app runs as two ECS Fargate services built from **one Docker image**: the FastAPI backend (the image's default `CMD`) and the Streamlit UI (the task definition overrides the command). Both sit in private subnets behind one Application Load Balancer.

## Architecture

```mermaid
flowchart LR
    User((User)) -->|HTTP :80| ALB[Application Load Balancer<br/>public subnets]
    ALB -->|/ui*| UI[rag-ui<br/>Streamlit :8501]
    ALB -->|everything else| API[rag-api<br/>FastAPI :8080]
    UI -->|BACKEND_URL = ALB| ALB
    subgraph VPC 10.0.0.0/16
        subgraph Private subnets
            UI
            API
        end
        NAT[NAT gateway<br/>public subnet]
    end
    API --> NAT --> EXT[Groq · Cloudflare AI Gateway · Jina<br/>Qdrant · Neon Postgres · Upstash Redis]
    SM[(Secrets Manager<br/>rag/app-secrets)] -.injected at start.-> API
    SM -.-> UI
    ECR[(ECR<br/>enterprise-rag)] -.image.-> API
    ECR -.-> UI
    API -.logs.-> CW[(CloudWatch<br/>/ecs/rag-api)]
    UI -.logs.-> CW2[(CloudWatch<br/>/ecs/rag-ui)]
```

## Resources

| Area | Resource | Notes |
|---|---|---|
| Network | VPC `rag-vpc` 10.0.0.0/16 | 2 public subnets (ALB, NAT) and 2 private subnets (tasks) in ap-southeast-2a/2b |
| | Internet gateway, NAT gateway | Private tasks reach external APIs through the NAT |
| Security groups | `rag-alb-sg` | Port 80 from the internet |
| | `rag-api-sg`, `rag-ui-sg` | 8080 / 8501 only from `rag-alb-sg` |
| Registry | ECR `enterprise-rag` | Image is built for `linux/amd64` |
| Secrets | Secrets Manager `rag/app-secrets` | One JSON secret; task definitions reference keys as `ARN:KEY::` |
| IAM | `ecsTaskExecutionRole` | `AmazonECSTaskExecutionRolePolicy` + inline `rag-read-app-secret` (GetSecretValue on this one secret only) |
| Logs | `/ecs/rag-api`, `/ecs/rag-ui` | 7-day retention |
| Load balancer | `rag-alb` | Listener :80, rule `/ui*` → `rag-ui-tg`, default → `rag-api-tg` (health check `/health`) |
| Compute | ECS cluster `rag-cluster` | Services `rag-api` (1 vCPU / 2 GB) and `rag-ui` (0.5 vCPU / 1 GB), circuit breaker with rollback |

## Task definitions

[task-definitions/rag-api.json](task-definitions/rag-api.json) and [task-definitions/rag-ui.json](task-definitions/rag-ui.json) contain only ARNs, never secret values.

- `FORWARDED_ALLOW_IPS=10.0.0.0/16` makes uvicorn trust the ALB's `X-Forwarded-For`, so rate limits apply per real client IP. Don't add a `command` to the API task: the image's `CMD` carries `--proxy-headers`.
- The UI runs with `--server.baseUrlPath=ui` because the ALB serves it under `/ui`.
- Every key listed under `secrets` must exist in `rag/app-secrets`, or the task fails to start.

Register a changed definition, then roll the service onto it:

```powershell
aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definitions/rag-api.json
aws ecs update-service --cluster rag-cluster --service rag-api --task-definition rag-api
```

## Push a new image

```powershell
$ECR_URI = "436856560825.dkr.ecr.ap-southeast-2.amazonaws.com/enterprise-rag"
aws ecr get-login-password | docker login --username AWS --password-stdin 436856560825.dkr.ecr.ap-southeast-2.amazonaws.com
docker build --platform linux/amd64 -t "${ECR_URI}:v1" .
docker push "${ECR_URI}:v1"
```

## Cost and pausing

Running everything costs about **$4.50/day**: NAT ~$1.4, ALB ~$0.6, Fargate ~$2.1, public IPv4 addresses ~$0.4.

- Pause the containers (stops Fargate charges only): `aws ecs update-service --cluster rag-cluster --service <rag-api|rag-ui> --desired-count 0`
- The NAT gateway and the ALB keep charging while paused. To stop them, delete them.

## Teardown order

1. ECS services, then the cluster
2. ALB, then the target groups
3. NAT gateway, then release its Elastic IP
4. VPC (removes subnets, route tables, internet gateway and security groups)

ECR, the secret and the log groups cost only cents and can be kept for the next deployment.

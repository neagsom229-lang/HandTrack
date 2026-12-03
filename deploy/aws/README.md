# Retrolens on AWS (g4dn.xlarge, GPU)

This guide deploys the WebSocket counting service behind HTTPS. The browser does the camera capture; the EC2 instance only runs inference.

## Architecture

```
Browser (getUserMedia) --WSS--> ALB (443, ACM TLS) --> EC2 g4dn.xlarge:8000 (Docker, NVIDIA runtime)
                                      Route 53 --> ALB        CloudWatch <-- logs/metrics
```

## 0. Before you start ( quotas, keys, network )

1. **Region:** this guide uses **ap-southeast-1 (Singapore)**. Set your CLI/console region accordingly (`aws configure set region ap-southeast-1`). Prices and instance availability differ by region.
2. **Request a quota increase:** AWS Console (region **ap-southeast-1**) → *Service Quotas* → *Amazon EC2* → **"All G instance vCPU (vCPU)"** → request at least 16 (one g4dn.xlarge = 16 vCPU). If the quota is not listed there, use *AWS Support → Service limit increase → EC2 → G instances → ap-southeast-1*. Approval can take hours; do this before launching.
3. **Key pair:** EC2 → *Key Pairs* → *Create key pair* → name `retrolens-key`, type RSA, download `retrolens-key.pem`. `chmod 400 retrolens-key.pem`.
4. **Security group** `retrolens-sg`:
   - Inbound: TCP 80 (0.0.0.0/0, ::/0), TCP 443 (0.0.0.0/0, ::/0). **No other inbound ports.**
   - Outbound: all (for apt/pip/ACM validation).
   - Keep SSH **out of** this SG; use SSM Session Manager or a separate admin SG if you need shell access.
5. **Elastic IP:** VPC → *Elastic IPs* → *Allocate* (in ap-southeast-1) → associate with the instance after launch. This gives a stable IP for DNS/Caddy.

## 1. Launch the instance

- EC2 → *Launch instance* → **Deep Learning AMI GPU PyTorch 2.x (Ubuntu 22.04)** → `g4dn.xlarge` → select `retrolens-sg` → choose/associate the key pair → 30–50 GB gp3 storage.
- After launch, associate the **Elastic IP**.
- SSH (if you enabled it): `ssh -i retrolens-key.pem ubuntu@<elastic-ip>`.

Verify the GPU: `nvidia-smi` (should show a Tesla T4).

## 2. Install Docker + NVIDIA runtime

```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-plugin
sudo systemctl enable --now docker
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://#' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 3. Deploy the app

For a fresh instance you can replace the manual steps below with the one-command script (it installs Docker/NVIDIA toolkit, builds the right image, generates random secrets into `.env` with `chmod 600`, starts the service and prints PASS/FAIL):

```bash
sudo bash deploy/aws/bootstrap.sh
```

Manual equivalent:

```bash
git clone <your-repo-url> retrolens && cd retrolens
export API_KEY="$(openssl rand -hex 24)"          # for scripts (X-API-Key header)
export AUTH_PASSWORD="$(openssl rand -hex 12)"     # for the browser login box
export TOKEN_SECRET="$(openssl rand -hex 32)"      # short-lived signed WS tokens
printf 'API_KEY=%s\nAUTH_PASSWORD=%s\nTOKEN_SECRET=%s\nCORS_ORIGINS=https://count.example.com\n' "$API_KEY" "$AUTH_PASSWORD" "$TOKEN_SECRET" > .env
sudo docker compose up -d --build
curl http://127.0.0.1:8000/health
```

Open `http://<elastic-ip>:8000/`, enter `AUTH_PASSWORD` in the login box and click **Start**. Tokens expire after 10 minutes (`TOKEN_TTL`); the page prompts for the password again. Never put credentials in the URL — the service rejects `?api_key=...`. Keep `AUTH_PASSWORD` private; scripts use `API_KEY` in the `X-API-Key` header.

`restart: unless-stopped` in `docker-compose.yml` handles instance reboots. If you prefer systemd, create `/etc/systemd/system/retrolens.service` with `ExecStart=/usr/bin/docker compose -f /opt/retrolens/docker-compose.yml up -d` and enable it.

## 3b. CPU EC2 + ngrok redeploy (verified flow)

This is the current low-cost/headless web deployment flow (CPU Docker profile + ngrok). It is separate from the GPU ALB flow above.

**Ports:** `docker-compose.yml` CPU profile maps host `8001 -> container 8000`. ngrok must forward to host `8001`.

### Local (PowerShell)

```powershell
cd "D:\Project\from Github\Hand-Trace\python-handtrack"
git pull origin main

tar -czf retrolens_deploy.tar.gz `
  --exclude=.git --exclude=.venv --exclude=.venv-1 --exclude=.venv-2 --exclude=.venv-3 `
  --exclude=venv --exclude=__pycache__ --exclude=blobs --exclude=selftest_out `
  --exclude=screenshots --exclude=*.tar --exclude=*.tar.gz .

scp -i "$env:USERPROFILE\Downloads\smartscan1.pem" retrolens_deploy.tar.gz ec2-user@<ec2-ip>:/tmp/retrolens.tar.gz
```

### EC2

```bash
# 1) Confirm .env is present (never overwrite it)
ls -la /opt/retrolens/.env

# 2) Extract (preserve .env)
sudo tar -xzf /tmp/retrolens.tar.gz -C /opt/retrolens --exclude='.env'

# 3) Rebuild/restart CPU container
cd /opt/retrolens
sudo DOCKER_BUILDKIT=0 docker compose --profile cpu up -d --build retrolens-cpu

# 4) Verify
sudo docker inspect retrolens-cpu --format '{{.Created}}'
curl -s http://127.0.0.1:8001/health
```

Or use the helper script after uploading/extracting the tarball:

```bash
sudo bash /opt/retrolens/deploy/aws/redeploy-cpu-ngrok.sh /tmp/retrolens.tar.gz
```

### ngrok (required for external URL)

The ngrok service must forward to **8001**:

```bash
sudo systemctl cat ngrok.service
# ExecStart should include ... http --domain=<domain> 8001
sudo systemctl daemon-reload && sudo systemctl restart ngrok.service
curl -s https://<your-ngrok-domain>/health
```

### Gotchas

- If `docker compose ... --build` fails with `compose build requires buildx 0.17.0 or later`, use `DOCKER_BUILDKIT=0` as above.
- If ngrok returns 8012/connection refused, check `docker compose` port mapping and ngrok target port match (`8001`).
- Keep `.env` on server; never commit it. Required: `AUTH_PASSWORD`, `TOKEN_SECRET`, and `API_KEY` for scripts.

## 4. HTTPS — option A: ALB + ACM + Route 53 (recommended)

1. **ACM certificate:** Certificate Manager → *Request a public certificate* → `count.example.com` (and optionally `*.example.com`) → DNS validation → add the CNAME records it shows.
2. **ALB:** EC2 → *Load Balancers* → *Application Load Balancer* → internet-facing → the VPC of the instance → subnets in **two** AZs → listeners **443 TLS** with the ACM cert (and 80 redirect to 443) → target group:
   - target type `instance`, protocol HTTP, port `8000`.
   - health check path `/health`, healthy threshold 2.
   - register the g4dn instance.
3. **Security group for ALB:** inbound 80/443 only; outbound to the instance SG on 8000. Allow the instance SG to receive 8000 from the ALB SG.
4. **Route 53:** hosted zone for `example.com` → *Create record* → `count.example.com` → **A Alias** → ALB DNS name.
5. Test: `curl https://count.example.com/health`. Open `https://count.example.com/` in the browser and log in with `AUTH_PASSWORD`; scripts use `X-API-Key`.

## 5. HTTPS — option B: Caddy container (no ALB)

Point `count.example.com` A record at the Elastic IP and open 80/443 in `retrolens-sg`. The repo ships `deploy/aws/Caddyfile` and `docker-compose.https.yml`:

```bash
cd /opt/retrolens
printf 'DOMAIN=count.example.com\n' >> .env
docker compose -f docker-compose.yml -f docker-compose.https.yml --env-file .env up -d
curl -I https://count.example.com/health
```

Caddy obtains/renews a Let's Encrypt certificate automatically and proxies the WebSocket upgrade. Cheaper than an ALB for one instance, but no managed TLS or multi-AZ redundancy. **Browsers refuse `getUserMedia` camera access on plain HTTP** (except `localhost`); HTTPS is mandatory for a deployed app.

Alternative: ALB + ACM certificate + Route 53 as in option A — use this when you want managed TLS and multiple AZs.

## 6. CloudWatch basic logs and alarms

- Install the unified agent: `sudo apt-get install -y amazon-cloudwatch-agent` and configure a config that streams `/var/lib/docker/containers/*/*.log` (or simply attach the `CloudWatchAgentServerPolicy` IAM role and use `docker compose logs -f retrolens > /var/log/retrolens.log`).
- Create a log group `/aws/retrolens` and a metric filter for `ERROR`.
- Alarms: **CPUUtilization > 85% for 10 min**, **StatusCheckFailed > 0**, and an alarm on 5xx from the ALB target group. SNS topic for email.
- application metrics are available at `GET /metrics` (`fps`, `avg_infer_ms`, `active_sessions`, dropped frames).

## 7. Cost notes

- g4dn.xlarge on-demand in **ap-southeast-1** is roughly **US$0.6–0.7/hour ≈ US$440–510/month** running 24×7 (plus EBS, EIP idle and data transfer). This is an **estimate**; verify current pricing with the AWS Pricing Calculator for the Singapore region.
- **Stop the instance when idle:** an EBS-backed instance retains its disk; you stop paying compute. Re-associate the Elastic IP on restart (same IP persists while allocated).
- **Spot:** a g4dn.xlarge Spot request is often ~60–70% cheaper; use it with `restart: unless-stopped` and expect interruptions. For development, a `t3.large` with `DEVICE=cpu` (`docker compose --profile cpu up`) costs a fraction but serves far fewer streams.
- An ALB adds ~$20/month plus LCU charges; Caddy avoids that cost.
- An idle Elastic IP is charged ~$3.6/month — release it during teardown.

## 8. Teardown checklist (so you stop paying)

1. `sudo docker compose down` and stop the instance (AWS Console → EC2 → *Stop instance*).
2. Delete the ALB and its target group (if used).
3. Release the Elastic IP.
4. Delete the Route 53 record set, then the hosted zone if unused.
5. Delete the ACM certificate after the ALB is gone.
6. Delete CloudWatch alarms, log groups and the SNS topic.
7. Terminate the EC2 instance, then delete the EBS volume and key pair.
8. Run `aws ec2 describe-instances --query 'Reservations[].Instances[?State.Name!=`terminated`].InstanceId'` to confirm nothing is left running, and check the AWS Cost Explorer for residual charges.

## 9. Capacity (estimate)

A single g4dn.xlarge T4 with `yolo11n` at `IMGSZ=480` and FP16 should serve roughly **8–15 concurrent 12-FPS clients** with ~40–80 ms per frame. This is an **estimate from the local CPU load test scaled by typical T4/CPU ratios**, not an AWS measurement. Measure your workload with `scripts/load_test.py` against the deployed endpoint and watch `/metrics` (aim for `active_sessions`, `fps` and dropped frames).

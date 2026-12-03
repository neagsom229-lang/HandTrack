# AWS deployment checklist — ap-southeast-1 (Singapore)

Nothing here can be executed from this machine (no AWS CLI, no credentials, no domain). All items are **NOT VERIFIED** until you run them.

## One-time console prerequisites
- [ ] Region selected: **ap-southeast-1**.
- [ ] Service Quotas → Amazon EC2 → **All G instance vCPU** ≥ 16 (support ticket if missing).
- [ ] Key pair `retrolens-key` created; private key stored safely (`chmod 400`).
- [ ] VPC/security group `retrolens-sg`: inbound **80/443 only**; outbound all. SSH via SSM or a separate admin SG.
- [ ] Route 53 hosted zone for your domain.
- [ ] ACM certificate for `count.<your-domain>` issued/DNS-validated in ap-southeast-1 (if using ALB).
- [ ] AWS CLI v2 installed locally and `aws configure` run.

## Deploy (script, from PowerShell in the repo)
```powershell
.\deploy\aws\deploy.ps1 -Domain count.example.com -KeyName retrolens-key `
  -SecurityGroupId sg-xxxxxxxx -SubnetId subnet-xxxxxxxx
```
The script prints the instance ID and Elastic IP. Then SSH in:
```bash
ssh -i retrolens-key.pem ubuntu@<elastic-ip>
REPO_URL=https://github.com/neagsom229-lang/HandTrack.git sudo -E bash deploy/aws/bootstrap.sh
```
`bootstrap.sh` installs Docker/NVIDIA toolkit, builds the right image, writes `.env` with random secrets (`chmod 600`), starts the service and prints `PASS`/`FAIL` from `/health`.

## HTTPS — pick ONE
- **ALB + ACM (managed):** ALB in 2 AZs, listener 443 with ACM cert, 80→443 redirect, target group `instance:8000`, health path `/health`, Route 53 A Alias `count.example.com` → ALB DNS.
- **Caddy (Let's Encrypt):** Route 53 `count.example.com` A → Elastic IP; open 80/443; on instance:
  ```bash
  printf 'DOMAIN=count.example.com\n' >> .env
  docker compose -f docker-compose.yml -f docker-compose.https.yml --env-file .env up -d
  ```
Browsers block camera access on HTTP except `localhost` — HTTPS is required.

## Verify
```bash
curl https://count.example.com/health        # {"status":"ok",...}
curl https://count.example.com/metrics       # fps, latency, sessions
```
Open the site, log in with `AUTH_PASSWORD` from `/opt/retrolens/.env`, click Start, allow camera.

## Cost controls / teardown
- [ ] Stop the instance when idle (compute stops, EBS continues).
- [ ] Consider Spot for dev; release the Elastic IP if unused (~$3.6/mo idle).
- [ ] Teardown: `docker compose down` → terminate instance → delete ALB/target group → release EIP → delete Route 53 record/hosted zone → delete ACM cert → delete CloudWatch alarms/logs/SNS → verify no running instances. Full list in `deploy/aws/README.md`.

## CPU + ngrok redeploy (current verified flow)
- [ ] `git pull origin main` locally; package tar excluding `.git`, venvs, `__pycache__`, `blobs`, `*.tar*`.
- [ ] `scp` tar to EC2 `/tmp/retrolens.tar.gz`.
- [ ] On EC2: confirm `/opt/retrolens/.env` exists; extract with `--exclude='.env'`.
- [ ] `cd /opt/retrolens && sudo DOCKER_BUILDKIT=0 docker compose --profile cpu up -d --build retrolens-cpu`
- [ ] Verify: `curl -s http://127.0.0.1:8001/health` returns `{"status":"ok","device":"cpu"}`.
- [ ] Verify ngrok forwards to **8001**: `sudo systemctl cat ngrok.service` then `curl -s https://<ngrok-domain>/health`.
- [ ] If ngrok returns 8012, update ngrok service port to 8001, `daemon-reload`, restart.

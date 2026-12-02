#requires -Version 5.1
<#
  Retrolens AWS deployment helper (Windows PowerShell).
  Region: ap-southeast-1 (Singapore).

  PREREQUISITES (you do these once in the AWS Console):
    1. G-instance vCPU quota >= 16 in ap-southeast-1 (Service Quotas).
    2. Key pair + security group with inbound 80/443 only.
    3. Route 53 hosted zone for your domain.
    4. ACM certificate for count.<your-domain> (us-east-1 for CloudFront,
       ap-southeast-1 for ALB), DNS-validated.
    5. AWS CLI v2 installed and `aws configure` run (profile default).

  This script: creates an Elastic IP, launches g4dn.xlarge from the Deep
  Learning AMI, associates the EIP, prints the SSH command and the next
  steps. It never prints secrets.
#>
param(
  [Parameter(Mandatory = $true)][string]$Domain,          # e.g. count.example.com
  [Parameter(Mandatory = $true)][string]$KeyName,         # EC2 key pair name
  [Parameter(Mandatory = $true)][string]$SecurityGroupId, # sg-...
  [Parameter(Mandatory = $true)][string]$SubnetId,        # subnet-... public subnet
  [string]$Region = 'ap-southeast-1',
  [string]$InstanceType = 'g4dn.xlarge',
  [string]$Profile = 'default'
)

$ErrorActionPreference = 'Stop'
$ami = aws --profile $Profile --region $Region ec2 describe-images `
  --owners amazon `
  --filters 'Name=name,Values=Deep Learning AMI GPU PyTorch*Ubuntu*' 'Name=state,Values=available' `
  --query 'reverse(sort_by(Images,&CreationDate))[0].ImageId' --output text
if (-not $ami -or $ami -eq 'None') { throw "No Deep Learning AMI found in $Region" }
Write-Host "AMI: $ami"

$eip = aws --profile $Profile --region $Region ec2 allocate-address --domain vpc `
  --query AllocationId --output text
Write-Host "Elastic IP allocation: $eip"

$run = aws --profile $Profile --region $Region ec2 run-instances `
  --image-id $ami --instance-type $InstanceType --key-name $KeyName `
  --security-group-ids $SecurityGroupId --subnet-id $SubnetId `
  --associate-public-ip-address `
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":50,"VolumeType":"gp3"}}]' `
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=retrolens-counting}]" `
  --query 'Instances[0].InstanceId' --output text
Write-Host "Instance: $run"

aws --profile $Profile --region $Region ec2 associate-address `
  --instance-id $run --allocation-id $eip | Out-Null
aws --profile $Profile --region $Region ec2 wait instance-running --instance-ids $run
$publicIp = aws --profile $Profile --region $Region ec2 describe-addresses `
  --allocation-ids $eip --query 'Addresses[0].PublicIp' --output text

Write-Host @"

INSTANCE READY: $run at $publicIp
NEXT STEPS (run on the instance):
  ssh -i <your-key.pem> ubuntu@$publicIp
  # in the SSH session, from the repository directory:
  sudo bash deploy/aws/bootstrap.sh
  # or, to clone first on a fresh instance:
  REPO_URL=https://github.com/neagsom229-lang/HandTrack.git sudo -E bash deploy/aws/bootstrap.sh

HTTPS (choose ONE):
  A) ALB + ACM + Route 53: create an ALB in two AZs, listener 443 with your ACM cert,
     target group instance:8000 with health check /health, then a Route 53 A Alias
     record $Domain -> ALB DNS name.
  B) Caddy (Let's Encrypt): point $Domain A record -> $publicIp, open 80/443,
     then on the instance: printf 'DOMAIN=$Domain\n' >> .env
     docker compose -f docker-compose.yml -f docker-compose.https.yml --env-file .env up -d

Then open https://$Domain/ , enter AUTH_PASSWORD from /opt/retrolens/.env , click Start.
Camera access REQUIRES HTTPS (except localhost). Expected cost and teardown are in
deploy/aws/README.md.
"@

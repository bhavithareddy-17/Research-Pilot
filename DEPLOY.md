# ResearchPilot Deployment Guide (Oracle Cloud Always Free ARM64)

This guide covers every manual step from creating a free Oracle Cloud Ampere A1 VM to opening your live HTTPS ResearchPilot site and enabling automatic GitHub Actions deployments.

> **Verified Always Free Limits (`docs.oracle.com`):**
> - Ampere A1 Compute (`VM.Standard.A1.Flex`): **2 OCPUs, 12 GB RAM total** per tenancy.
> - Block Volume storage: **200 GB total** (boot volume + any extra block volumes combined).
> - Always Free compute must be created in your **home region**.

---

## 1. Create the Oracle Cloud VM

1. Sign in to Oracle Cloud Console → **Compute → Instances → Create instance**.
2. **Name:** `researchpilot`
3. **Image:** Ubuntu **24.04 Minimal (aarch64 / Arm)** or **22.04 (aarch64 / Arm)**.
4. **Shape:** **Ampere → `VM.Standard.A1.Flex`** → set **2 OCPUs** and **12 GB memory**.
5. **Networking:** Create or choose a public VCN subnet and ensure **Assign a public IPv4 address** is enabled.
6. **SSH keys:** Upload your public key (or download the generated key pair and keep the `.key` file safe — never commit it).
7. **Boot volume:** Keep default (50–100 GB; stays comfortably within the 200 GB Always Free limit and leaves plenty of room for Docker images + Hugging Face models + PDFs).
8. Click **Create** and note the VM's **Public IPv4 address**.

*(Tip: Reserve the public IP in Networking → Reserved Public IPs so it never changes across reboots.)*

---

## 2. Configure Oracle Cloud Firewall (Security List)

1. Go to the instance → click its **Subnet** → open the **Default Security List** → **Add Ingress Rules**.
2. Add rules allowing only ports **22, 80, and 443** (TCP):
   - Source `0.0.0.0/0`, Protocol `TCP`, Destination Port `22` (SSH — optionally restrict to your own IP).
   - Source `0.0.0.0/0`, Protocol `TCP`, Destination Port `80` (HTTP — needed by Caddy Let's Encrypt challenge).
   - Source `0.0.0.0/0`, Protocol `TCP`, Destination Port `443` (HTTPS).
   - Source `0.0.0.0/0`, Protocol `UDP`, Destination Port `443` (HTTP/3 optional).

---

## 3. Set Up Free Domain with DuckDNS

1. Visit https://www.duckdns.org/ and sign in.
2. Create a subdomain, e.g. `researchpilot-yourname.duckdns.org`.
3. Paste your VM's **Public IPv4 address** into the IP field and click **Update IP**.
4. Copy your DuckDNS **token** if you want the VM to keep the DNS record fresh via cron.

---

## 4. Prepare the VM (SSH, Firewall, Swap, Docker)

SSH into your VM:
```bash
ssh ubuntu@<VM_PUBLIC_IP>
```

### 4.1 System updates & VM firewall
Oracle Ubuntu images ship with strict `iptables` rules alongside `ufw`. Open ports 22, 80, and 443 cleanly:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl ufw ca-certificates

sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw allow 443/udp
sudo ufw --force enable

# Ensure Oracle's default iptables doesn't drop 80/443
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
sudo netfilter-persistent save 2>/dev/null || true
```

### 4.2 Add a 4 GB swap file (OOM safety net for local ML models on 12 GB RAM)
```bash
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

### 4.3 Install Docker Engine + Compose plugin
```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
docker --version && docker compose version
```

---

## 5. Clone the Repo & Configure `.env`

```bash
sudo mkdir -p /opt/researchpilot
sudo chown "$USER:$USER" /opt/researchpilot
git clone https://github.com/bhavithareddy-17/Research-Pilot.git /opt/researchpilot
cd /opt/researchpilot
cp .env.example .env
```

Generate strong random secrets on the VM:
```bash
openssl rand -hex 32   # use for SECRET_KEY
openssl rand -hex 24   # use for POSTGRES_PASSWORD
```

Edit `/opt/researchpilot/.env` (`nano .env`) and fill in:
```env
APP_ENV=production
APP_DEBUG=false
COOKIE_SECURE=true
LOG_FORMAT=json

SECRET_KEY=<64-char-hex-secret>
POSTGRES_USER=researchpilot
POSTGRES_PASSWORD=<strong-db-password>
POSTGRES_DB=researchpilot
DATABASE_URL=postgresql+asyncpg://researchpilot:<strong-db-password>@postgres:5432/researchpilot

ALLOWED_ORIGINS=https://researchpilot-yourname.duckdns.org
DOMAIN=researchpilot-yourname.duckdns.org
ACME_EMAIL=you@example.com

GEMINI_API_KEY=<your-free-tier-gemini-key>
# Tip: if gemini-3.8-flash returns 504 timeouts on the free tier, switch GEMINI_MODEL to gemini-3.5-flash-lite
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_LIGHT_MODEL=gemini-3.1-flash-lite

# Start with the fast, low-RAM MiniLM reranker; benchmark bge-reranker-v2-m3 later
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

Restrict permissions on `.env`:
```bash
chmod 600 /opt/researchpilot/.env
```

---

## 6. First Deploy

```bash
cd /opt/researchpilot
docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --build
```

*(First build downloads CPU-only PyTorch wheels for `linux/arm64` and builds the React SPA, so expect 5–15 minutes.)*

Check service health:
```bash
docker compose -f deploy/docker-compose.prod.yml --env-file .env ps
docker compose -f deploy/docker-compose.prod.yml --env-file .env exec api \
  python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready').read().decode())"
```

---

## 7. Benchmark Reranker on the Server (Optional)

Run inside the `ml` container to compare CPU latency and RAM before changing `RERANKER_MODEL`:
```bash
docker compose -f deploy/docker-compose.prod.yml --env-file .env cp scripts/bench_reranker.py ml:/tmp/bench_reranker.py
docker compose -f deploy/docker-compose.prod.yml --env-file .env exec ml python /tmp/bench_reranker.py --runs 3
```

---

## 8. Create Your First Invite Code & Log In

```bash
docker compose -f deploy/docker-compose.prod.yml --env-file .env exec api \
  python -m app.auth.cli create-invite --label "owner" --max-uses 3 --days 30
```

Open **`https://researchpilot-yourname.duckdns.org`**, switch to **Create account**, register with your invite code and a 10+ character password, upload a PDF, and verify click-to-source highlights!

---

## 9. Enable Automatic GitHub Actions Deployments

On GitHub → your repo → **Settings → Secrets and variables → Actions → New repository secret**, add:

| Secret Name | Value |
|---|---|
| `VM_HOST` | Your VM's Public IPv4 address |
| `VM_USER` | `ubuntu` |
| `VM_SSH_KEY` | Contents of your private SSH key file |
| `VM_SSH_PORT` | `22` (optional) |
| `VM_APP_DIR` | `/opt/researchpilot` (optional) |

Now every push to `main` runs **CI** first; if CI passes, `.github/workflows/deploy.yml` SSHes into the VM, builds images, runs `alembic upgrade head`, restarts containers, polls `/api/v1/ready`, and **automatically rolls back** to the previous commit on failure.

---

## 10. Nightly Backups, Restore & Vector Rebuild

Make scripts executable:
```bash
chmod +x /opt/researchpilot/deploy/backup.sh /opt/researchpilot/deploy/restore.sh
```

Add nightly backup cron (03:00 UTC daily):
```bash
crontab -e
# Add:
0 3 * * * /opt/researchpilot/deploy/backup.sh >> /home/ubuntu/researchpilot-backup.log 2>&1
```

Test a manual backup right away:
```bash
/opt/researchpilot/deploy/backup.sh
ls -lh /opt/researchpilot/backups/
```

Restore from backup:
```bash
/opt/researchpilot/deploy/restore.sh \
  /opt/researchpilot/backups/postgres_<TIMESTAMP>.sql.gz \
  /opt/researchpilot/backups/uploads_<TIMESTAMP>.tar.gz
```

Rebuild Qdrant vectors strictly from PostgreSQL (source of truth):
```bash
docker compose -f deploy/docker-compose.prod.yml --env-file .env run --rm \
  -v /opt/researchpilot/deploy/rebuild_vectors.py:/tmp/rebuild_vectors.py:ro \
  api python /tmp/rebuild_vectors.py --recreate
```

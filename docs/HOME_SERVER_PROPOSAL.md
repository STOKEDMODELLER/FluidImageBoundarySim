# On‑Prem / Home‑Server Proposal — Replicating Your AWS Stack

**Prepared:** 27 June 2026
**For:** STOKEDMODELLER fluid‑dynamics platform
**Scope:** Replace AWS with a self‑hosted server rig that runs your CFD
simulator and multi‑user notebook platform, with headroom for storage growth
and a single dedicated 1 Gbps uplink.

> **Note on access:** I could not reach the Mac desktop you mentioned — this
> agent runs in an isolated cloud container and only has your two GitHub repos
> (`FluidImageBoundarySim`, `The_Fluid_as_a_Continuum`) mounted. This proposal
> is therefore built from analysing the actual platform code in those repos.
> If there is additional AWS infrastructure that isn't in git (Terraform,
> Docker, Lambda, RDS, etc.), tell me and I'll fold it in — but nothing in the
> code suggests anything beyond what's covered below.

---

## 1. What the platform actually is (workload characterisation)

I read both repos to size the hardware against the *real* workload rather than
guessing.

| Component | What it does | Resource profile |
|---|---|---|
| **FluidImageBoundarySim** | 2‑D Lattice Boltzmann (D2Q9 BGK) CFD solver. NumPy/SciPy kernel, image‑based obstacles, validation scripts, MP4/PNG rendering (matplotlib + OpenCV), tkinter GUI. | **CPU‑bound**, array‑heavy, embarrassingly parallel per‑cell. Memory scales with grid size (`nx·ny·9` floats). Rendering is I/O + CPU. **GPU‑accelerable** (the LBM kernel maps almost 1:1 to CuPy/CUDA). |
| **The_Fluid_as_a_Continuum** | Educational Jupyter notebooks (continuum mechanics, stress tensor, density sampling). | **Interactive, multi‑user**. Light per‑user CPU/RAM, but you want many concurrent sessions. |

**Implications for the rig:**

1. The simulator wants **many CPU cores and high memory bandwidth** (LBM is
   bandwidth‑bound). A high‑core workstation/server CPU is the single most
   important purchase.
2. There is a **clear GPU upgrade path** — porting the D2Q9 kernel to CuPy
   typically yields 10–50× speedups for large grids. Budget for at least one
   capable GPU so the platform scales without buying more whole machines.
3. "Multiple users" = a **JupyterHub** front end + a **batch job queue** for
   long simulations. Both are light to host; the heavy lifting is the solver.
4. Output (PNG sequences, MP4s, datasets) accumulates → **bulk storage that
   can grow** is a first‑class requirement.

---

## 2. AWS → self‑hosted mapping

Whatever you're paying AWS for, here's the on‑prem equivalent. This is the
"replicate the functionality" core of the request.

| AWS service (likely use) | Self‑hosted replacement | Notes |
|---|---|---|
| EC2 (compute / running sims) | **Compute node** (Threadripper PRO or EPYC) | The main rig. |
| SageMaker / EC2 + JupyterHub | **JupyterHub** (Docker/`systemd`) | Multi‑user notebooks, per‑user containers. |
| S3 (output, datasets) | **MinIO** (S3‑compatible) on a **ZFS** pool | Your code can keep using the S3 API unchanged. |
| EBS (block volumes) | **ZFS / NVMe** local volumes | Snapshots + checksums built in. |
| Batch / Step Functions | **SLURM** or **Dask** scheduler | Queue + fan out simulations across cores/GPUs. |
| ALB / API Gateway | **Caddy** or **Nginx** reverse proxy + TLS | Auto HTTPS via Let's Encrypt. |
| Route 53 / public access | **DDNS** + your 1 Gbps line + firewall | Cloudflare Tunnel optional to hide home IP. |
| CloudWatch | **Prometheus + Grafana** | Free, better dashboards. |
| IAM / Cognito | **Authentik** or JupyterHub OAuth | Central SSO for users. |
| RDS (if used) | **PostgreSQL** container | Only if you actually use a DB. |
| Backups / Glacier | **3‑2‑1**: ZFS snapshots + offsite (Backblaze B2/rsync.net) | See §8. |

Everything above is mature open‑source. None of it requires per‑user licensing.

---

## 3. Target architecture

```
                 Internet (1 Gbps dedicated line)
                              │
                     [ Firewall / Router ]   ← OPNsense/pfSense mini‑PC
                              │  (10GbE uplink to switch)
                     [ 10GbE Managed Switch ]
                       │              │
              ┌────────┘              └────────┐
        [ Compute Node ]                 [ Storage Node / NAS ]
   Threadripper PRO / EPYC          TrueNAS (ZFS), 100–200 TB
   + 1–2 GPUs, 256 GB ECC          MinIO (S3) + NFS shares
   Runs: JupyterHub, SLURM,        Holds: sim output, datasets,
   the LBM solver, MinIO gw        snapshots, user homes
                       │              │
                  [ UPS — battery backup on both ]
```

Two‑box design (compute + storage) is the sweet spot: it lets you **scale each
axis independently** — add GPUs/RAM to compute, add drive shelves to storage,
without rebuilding the other. A single‑box variant is offered in Tier 1 to
save money.

---

## 4. Three build tiers (pick by user count & budget)

All prices are **USD, mid‑2026 street prices**, parts only.
⚠️ **2026 caveat:** DRAM and NAND prices spiked hard this year (AI‑datacenter
demand). ECC RAM and SSDs are **30–80 % above 2024 levels and volatile** —
the RAM line items below are the biggest swing factor. HDDs are steadier.

### Tier 1 — "Starter" (≈ 5–10 concurrent users) — **~$6,500–8,500**
Single box, no separate NAS. Good if you want to start now and grow later.

| Part | Pick | Price |
|---|---|---|
| CPU | AMD Ryzen 9 9950X (16c/32t) **or** Threadripper 7960X (24c) | $650 / $1,400 |
| Board | X870E (Ryzen) or TRX50 | $400–700 |
| RAM | 128 GB DDR5 ECC (4×32 GB) | $1,400–2,200 |
| GPU | 1× RTX 4090 24 GB (used/refurb) | $2,500–3,000 |
| Boot/scratch | 2× 2 TB Gen4 NVMe | $250 |
| Bulk storage | 4× 20 TB enterprise HDD (RAIDZ1 ≈ 54 TB) | $1,400 |
| Case + 1000 W PSU + cooler | — | $700 |
| **Subtotal** | | **~$7,500** |

### Tier 2 — "Growth" ⭐ **Recommended** (≈ 20–40 users) — **~$18,000–22,000**
Separate compute + storage nodes. This is the right balance of capacity,
scalability and cost for "multiple users + room to grow." Detailed BOM in §5.

### Tier 3 — "Scale" (≈ 50–100+ users, heavy GPU CFD) — **~$40,000–60,000**
Dual‑socket EPYC compute node + 2–4 GPUs + 200 TB+ NAS + redundant
networking/PSUs. Add nodes horizontally under SLURM as demand grows.

| Part | Pick | Price |
|---|---|---|
| CPU | 2× AMD EPYC 9354 (32c) **or** 1× EPYC 9554 (64c) | $7,000–9,000 |
| Board | Dual‑socket SP5 server board | $1,500 |
| RAM | 512 GB–1 TB DDR5 ECC RDIMM | $8,000–16,000 |
| GPU | 2–4× RTX 5090 32 GB | $6,500–14,000 |
| Storage node | 200–300 TB ZFS (12× 26 TB RAIDZ2 + hot spare) | $6,000–8,000 |
| Networking | 10/25 GbE switch + NICs | $1,500 |
| Rack, UPS(s), PDU | — | $3,000 |
| **Subtotal** | | **~$45,000** |

---

## 5. Recommended build — Tier 2 "Growth" (detailed bill of materials)

### Compute node (the workhorse)

| # | Component | Recommended part | ~Price (USD) |
|---|---|---|---|
| 1 | CPU | **AMD Threadripper PRO 7975WX** (32c/64t, 8‑ch ECC, 128 PCIe lanes) | $3,600–4,000 |
| 2 | Motherboard | ASUS Pro WS WRX90E‑SAGE SE (sTR5, 7× PCIe x16, 10GbE onboard) | $1,200 |
| 3 | RAM | 256 GB DDR5‑ECC RDIMM (8×32 GB, 8 channels) | $2,400–3,200 |
| 4 | GPU | **1× NVIDIA RTX 5090 32 GB** (GPU‑accelerated LBM headroom) | $3,000–3,800 |
| 5 | OS/scratch | 2× 2 TB Gen4 NVMe (mirror) + 1× 4 TB Gen5 NVMe scratch | $600 |
| 6 | Cooler | 360 mm AIO (sTR5 bracket) | $200 |
| 7 | PSU | 1600 W Platinum | $350 |
| 8 | Case | Full‑tower / 4U rackmount | $300 |
| | **Compute subtotal** | | **~$12,000** |

*Why Threadripper PRO over plain Threadripper:* 8‑channel **ECC** memory
(bandwidth = LBM performance, and ECC matters for long scientific runs) and
128 PCIe lanes (room for a 2nd/3rd GPU and 10GbE without contention).
*Why one RTX 5090 now:* the WRX90 board takes more later — start with one,
add a second when you port the kernel to CuPy.

### Storage node (NAS — grows independently)

| # | Component | Recommended part | ~Price (USD) |
|---|---|---|---|
| 9 | Chassis | 8‑bay hot‑swap NAS chassis (4U) or prebuilt | $900 |
| 10 | Board/CPU/RAM | Ryzen/Xeon‑D board, 8‑core, 64 GB ECC (ZFS likes RAM) | $1,300 |
| 11 | Bulk drives | **8× 24 TB enterprise HDD** (Exos/IronWolf Pro), RAIDZ2 → **~120 TB usable** | $3,200–3,600 |
| 12 | ZFS cache | 2× 1 TB NVMe (L2ARC/metadata special vdev) | $250 |
| 13 | NIC | 10GbE SFP+ (used ConnectX‑4) | $40 |
| 14 | PSU | 750 W redundant (optional) | $300 |
| | **Storage subtotal** | | **~$6,000** |

### Networking, power, rack

| # | Component | Recommended part | ~Price (USD) |
|---|---|---|---|
| 15 | Firewall/router | OPNsense mini‑PC (Intel N305, 2× 10G SFP+ + 4× 2.5GbE) | $350 |
| 16 | Switch | 8‑port 10GbE/SFP+ managed (e.g. QNAP QSW‑M408 / MikroTik CRS) | $300–400 |
| 17 | NICs/cables | DACs + extra ConnectX NIC | $120 |
| 18 | UPS | 2200–3000 VA line‑interactive (runtime for graceful ZFS shutdown) | $700 |
| 19 | Rack + PDU | 12–18U open‑frame rack, metered PDU, KVM | $450 |
| | **Infra subtotal** | | **~$2,000** |

### **Recommended total: ≈ $20,000 (parts) / ≈ $22,000–24,000 if you buy prebuilt + spares.**

---

## 6. Networking & the 1 Gbps line

Your dedicated 1 Gbps line is **plenty** for this platform — the bottleneck
will be your ISP **upload** speed and disk, not the LAN.

- **Routing 1 Gbps is trivial** for any modern mini‑PC firewall (N150/N305
  class handles 1–2.5 Gbps wire‑speed). Don't overspend here.
- **Internal LAN at 10GbE**, not 1GbE: the compute↔storage link must move
  simulation data far faster than the WAN. 10GbE between the two boxes + the
  switch is the key performance link; a used ConnectX NIC pair is ~$60–80.
- **Confirm the line is symmetric.** If it's 1 Gbps *down* but, say, 100–200
  Mbps *up*, that caps how fast remote users pull results. For many remote
  notebook/render users you want as much **upload** as possible.
- **Don't expose the rig directly.** Put OPNsense/pfSense in front; terminate
  TLS at Caddy; optionally use a **Cloudflare Tunnel** so you never open inbound
  ports or reveal your home IP. Fail2ban + key‑only SSH.
- **Capacity math:** 1 Gbps ≈ 125 MB/s ≈ ~108 TB/month theoretical. A 50 MB
  MP4 render served to 40 users many times a day is a rounding error. The line
  is not your constraint; plan around upload and concurrency instead.

---

## 7. Storage capacity & scalability

- **Start:** 8× 24 TB in **RAIDZ2** = ~120 TB usable, survives 2 simultaneous
  drive failures. (RAIDZ2 strongly recommended over RAIDZ1 at these drive
  sizes — rebuild times on 24 TB drives are long and risky.)
- **Grow in place:** add a second 8‑drive **vdev** to the same pool to roughly
  double capacity (~240 TB) without downtime, or attach a JBOD shelf.
- **S3 compatibility:** run **MinIO** on the pool so the code keeps using the
  S3 API exactly as it did against AWS — zero code change for object access.
- **Tiering:** NVMe special vdev holds ZFS metadata + small files (fast
  notebook I/O); spinning disks hold bulk PNG/MP4/datasets.
- **Per‑TB economics:** enterprise 24 TB drives land around **$15–20/TB** in
  2026 (~$350–450/drive, volatile). 120 TB usable for ~$3,400 in drives vs.
  S3 at ~$23/TB/month = **~$2,760/month** for the same 120 TB on AWS.

---

## 8. Software stack (all open‑source, no licensing)

| Layer | Software |
|---|---|
| OS (compute) | Ubuntu Server 24.04 LTS |
| OS (storage) | **TrueNAS SCALE** (ZFS, web UI, snapshots) |
| Multi‑user notebooks | **JupyterHub** + DockerSpawner (per‑user containers) |
| Job scheduling | **SLURM** (batch sims) or **Dask** (Python‑native fan‑out) |
| Object storage | **MinIO** (S3 API) |
| Containers | Docker / Podman; **NVIDIA Container Toolkit** for GPU jobs |
| Reverse proxy / TLS | **Caddy** (auto‑HTTPS) |
| Auth / SSO | JupyterHub OAuth or **Authentik** |
| Monitoring | **Prometheus + Grafana**, `node_exporter`, `nvidia‑dcgm` |
| Backups | ZFS snapshots → **Backblaze B2 / rsync.net** offsite (3‑2‑1) |
| GPU CFD (roadmap) | Port D2Q9 kernel to **CuPy** — near‑1:1 from current NumPy |

**Backups (3‑2‑1):** 3 copies, 2 media, 1 offsite. ZFS auto‑snapshots locally;
`zfs send`/restic pushes encrypted deltas to Backblaze B2 (~$6/TB/month — only
back up what's irreplaceable, e.g. source + curated datasets, not regenerable
render output).

---

## 9. Power, cooling, noise

- **Draw:** Tier 2 under full load ≈ 700–1,100 W (CPU ~350 W + GPU ~575 W +
  NAS ~150 W + overhead). Idle ≈ 150–250 W.
- **Electricity:** at ~600 W average 24/7 and $0.15/kWh ≈ **$65/month**
  (~$790/yr). Factor this into the TCO below.
- **UPS** sized for ~5–10 min runtime so ZFS and running jobs shut down cleanly
  on outage; NUT daemon triggers graceful shutdown.
- **Heat/noise:** a 32‑core + GPU box is loud and warm — put it in a garage,
  basement, or closet with airflow, not a bedroom. A 4U rackmount in an
  open‑frame rack is easiest to cool and service.

---

## 10. Total cost of ownership vs. AWS (the payoff)

A single always‑on **c7i.16xlarge** (64 vCPU, 128 GB) is **~$2.86/hr ≈
$2,089/month ≈ $25,000/year** on‑demand — *before* storage and egress.
Add S3 for 120 TB (~$2,760/mo) and data‑transfer‑out (AWS egress is ~$0.09/GB;
this is often the silent budget killer), and a comparable AWS footprint is
easily **$50,000–70,000/year**.

| | On‑prem (Tier 2) | AWS (comparable, on‑demand) |
|---|---|---|
| Up‑front | ~$20,000 (one‑time) | $0 |
| Compute / yr | ~$0 (owned) | ~$25,000 |
| 120 TB storage / yr | ~$0 (owned) | ~$33,000 |
| Egress / yr | $0 (flat 1 Gbps line) | $1,000s (per‑GB) |
| Power + ISP / yr | ~$800 power + your line | included |
| Offsite backup / yr | ~$300–700 (B2) | (extra) |
| **Year‑1 total** | **~$21,000** | **~$50,000–70,000** |
| **Year‑2+ /yr** | **~$1,500** | **~$50,000–70,000** |

**Break‑even is well under 12 months** vs. a single always‑on large instance,
and the gap widens every year. The trade‑offs you accept in return: you own
uptime/maintenance, you're capped by your physical line for remote bursts, and
you have no instant elastic scale‑out (mitigated by SLURM + the option to
cloud‑burst occasionally for spikes).

---

## 11. Recommended shopping list (where to buy)

| Category | Vendors |
|---|---|
| CPU / GPU / board / RAM | Newegg, Amazon, B&H, Micro Center (in‑store TR deals) |
| Prebuilt workstation (no‑hassle) | BIZON, Puget Systems, ZWorkstations, Superworkstations |
| Enterprise HDDs (best $/TB) | **ServerPartDeals**, Newegg; compare on **diskprices.com** |
| NAS prebuilt (alternative) | TrueNAS Mini/R‑series (iXsystems), QNAP, Synology |
| Firewall / switch | MikroTik, QNAP, TP‑Link; OPNsense box from CWWK/MOGINSOK |
| UPS | APC Smart‑UPS, CyberPower OR/PR series |
| Used 10GbE NICs | eBay (ConnectX‑3/‑4, $20–40) |

**Suggested first order (Tier 2):** Threadripper PRO 7975WX + WRX90 board +
256 GB ECC + RTX 5090 + NVMe → stand up compute + JupyterHub first; then the
8‑bay NAS + drives; then firewall/switch/UPS. This sequencing lets users start
working before the full storage tier lands.

---

## 12. Open items I'd confirm when you're back (none block ordering)

1. **Is the 1 Gbps line symmetric?** Upload speed caps remote user experience.
2. **Peak concurrent users & sim sizes?** Drives RAM and whether to jump to
   Tier 3 / dual EPYC. I sized Tier 2 for ~20–40 users at current grid sizes.
3. **Any AWS pieces not in git** (RDS, Lambda, managed auth)? If so I'll add
   the on‑prem equivalent.
4. **GPU port appetite?** If you want the 10–50× LBM speedup, I can port the
   D2Q9 kernel to CuPy — that changes how many GPUs are worth buying.

---

### Sources (mid‑2026 pricing)
- AWS EC2 on‑demand (c7i.16xlarge ≈ $2.856/hr): https://aws.amazon.com/ec2/pricing/on-demand/ , https://instances.vantage.sh/aws/ec2/c7i.16xlarge
- RTX 5090 / 4090 street pricing 2026: https://tech-insider.org/rtx-5090-vs-4090-2026/ , https://www.trackalacker.com/articles/news/nvidia-rtx-5090-price-increase-2026
- Threadripper PRO 7000WX line: https://www.amd.com/en/products/processors/workstations/ryzen-threadripper.html , https://www.newegg.com/amd-threadripper-pro-7975wx-350w-sp6-ryzen-threadripper-7000-series/p/N82E16819113807
- EPYC 9004/9005 servers: https://www.amd.com/en/products/processors/server/epyc/9005-series.html , https://bizon-tech.com/amd-epyc-workstation-computers-servers
- Enterprise HDD $/TB: https://diskprices.com/ , https://serverpartdeals.com/collections/20tb-to-30tb-hard-drives
- DDR5 ECC RDIMM 2026 pricing: https://memory.net/memory-prices/
- Firewall / 10GbE gear: https://techfuelhq.com/networking/10gbe-home-networking-budget-2026/ , https://www.pfsense.org/products/
- JupyterHub / MinIO self‑host: https://blog.reviewnb.com/choosing-multiuser-jupyter-platform/ , https://opensourcealternative.to/alternativesto/amazon-s3

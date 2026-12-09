"""Build a realistic 120-document, 60-query production engineering RAG benchmark.

Why 120 docs with sibling distractors?
In toy 10-doc demos, every retriever looks 100% accurate. Real company docs have dozens of
documents per subsystem (Postgres, Kubernetes, Linux, Redis, APIs, Kafka) sharing nearly
identical prose, plus opaque incident codes / flags that fracture under BPE tokenizers, AND
symptom questions that share almost no keywords with the technical runbook.
"""
from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent


def build() -> None:
    # Load the 60 rich core engineering runbooks we wrote
    core_docs: list[dict] = json.loads((DATA_DIR / "docs.json").read_text(encoding="utf-8"))
    # Keep only the original 60 core docs if re-run
    core_docs = [d for d in core_docs if not d["id"].startswith("dist_")]

    # Assign realistic internal runbook codes & expand each doc slightly with standard SRE header/footer
    # so documents are ~180-220 words and realistically share subsystem boilerplate (just like real wikis!)
    subsystem_meta = {
        "pg": ("PostgreSQL Database Runbook", "Database Reliability Engineering", "psql / pg_stat / postgresql.conf"),
        "k8s": ("Kubernetes Cluster Runbook", "Container Platform Team", "kubectl / kubelet / cgroups"),
        "net": ("Linux Networking Runbook", "Core Infrastructure Team", "sysctl / ss / tcpdump"),
        "red": ("Redis Caching Runbook", "Storage & Cache Team", "redis-cli / INFO / redis.conf"),
        "api": ("Backend API Gateway Runbook", "Platform API Team", "HTTP / Envoy / gRPC"),
        "kaf": ("Kafka Streaming Runbook", "Event Platform Team", "kafka-consumer-groups / topics"),
        "obs": ("Observability & Telemetry Runbook", "Site Reliability Team", "Prometheus / OpenTelemetry"),
        "sys": ("Linux Systems Performance Runbook", "Kernel & Runtime Team", "perf / strace / memory"),
        "ai": ("AI Retrieval & Inference Runbook", "Applied ML Platform Team", "PyTorch / Embeddings / LLM"),
    }

    enriched: list[dict] = []
    code_map: dict[str, str] = {}

    for idx, doc in enumerate(core_docs, start=1):
        prefix = doc["id"].split("_")[0]
        rb_type, owner, tools = subsystem_meta.get(prefix, ("Engineering Runbook", "Core Team", "CLI"))
        runbook_code = f"RB-{prefix.upper()}-{4100 + idx * 17}"
        alert_code = f"ALT_{prefix.upper()}_{880 + idx * 13}"
        code_map[doc["id"]] = (runbook_code, alert_code)

        # Remove any previous enrichment if re-running
        base_text = doc["text"].split(" Escalation metadata:")[0].strip()
        full_text = (
            f"{rb_type} ({runbook_code}, alert {alert_code}). Owned by {owner}; standard diagnostics: {tools}. "
            f"{base_text} "
            f"Escalation metadata: verify dashboards before applying configuration updates, record the runbook "
            f"reference {runbook_code} and alert identifier {alert_code} in the incident timeline, validate staging "
            f"rollout metrics for fifteen minutes, and notify the {owner} on-call rotation if error rates persist."
        )
        enriched.append({"id": doc["id"], "title": doc["title"], "text": full_text})

    # Add 60 realistic sibling distractor runbooks (same subsystems, same boilerplate, different codes & topics)
    distractor_specs = [
        ("pg", "PostgreSQL Checkpoint Spread Tuning", "Adjust checkpoint_completion_target to 0.9 and max_wal_size to smooth periodic disk write spikes during heavy bulk ingestion."),
        ("pg", "PostgreSQL Shared Buffers Sizing", "Allocate roughly 25% of host RAM to shared_buffers while leaving the remainder for the OS page cache and sort work_mem."),
        ("pg", "PostgreSQL TOAST Compression Strategy", "Oversized JSONB or text columns exceeding 2 KB are compressed and moved out-of-line into TOAST tables using LZ4 or pglz."),
        ("pg", "PostgreSQL Partial Index Filtering", "Create partial indexes with WHERE status = 'pending' to shrink index size by 95% when only active rows are queried."),
        ("pg", "PostgreSQL Statement Timeout Guardrails", "Configure statement_timeout per web role to abort runaway analytical queries before they consume all backend CPU cores."),
        ("pg", "PostgreSQL Streaming Standby Lag", "Monitor pg_stat_replication replay_lag on physical standbys when network congestion delays WAL shipping across availability zones."),
        ("pg", "PostgreSQL BRIN Indexes for Time-Series", "Block Range Indexes store min and max values per 128-page block, using kilobytes instead of gigabytes on append-only event logs."),
        ("pg", "PostgreSQL Foreign Key Index Overhead", "Unindexed foreign key columns force full sequential scans on child tables whenever a parent row is deleted."),
        ("k8s", "Kubernetes InitContainers Migration Hook", "Run database schema checks in an initContainer so the main application pod never starts against an uninitialized schema."),
        ("k8s", "Kubernetes Ephemeral Storage Eviction", "Unbounded container logs written to /tmp exhaust node ephemeral-storage and trigger kubelet pod eviction."),
        ("k8s", "Kubernetes NetworkPolicy Default Deny", "Apply a namespace-wide default-deny ingress NetworkPolicy and explicitly allowlist only required service-to-service ports."),
        ("k8s", "Kubernetes Topology Spread Constraints", "Use maxSkew: 1 on topology.kubernetes.io/zone so replicas distribute evenly across data centers."),
        ("k8s", "Kubernetes StartupProbe for Slow Boot", "Configure startupProbe with a generous failureThreshold for legacy Java services so livenessProbe never kills slow warmups."),
        ("k8s", "Kubernetes ResourceQuota Namespace Caps", "Enforce per-namespace CPU and memory ResourceQuota objects so one staging workload cannot starve production nodes."),
        ("k8s", "Kubernetes ConfigMap Hot Reloading", "Mounting ConfigMaps via subPath disables automatic symlink updates; mount the directory root to observe live edits."),
        ("k8s", "Kubernetes TerminationGracePeriodSeconds", "Extend terminationGracePeriodSeconds beyond preStop plus worst-case request duration so SIGKILL never interrupts active writes."),
        ("net", "Linux TCP SYN Cookies Protection", "Enable net.ipv4.tcp_syncookies = 1 so half-open SYN floods do not exhaust the kernel SYN queue."),
        ("net", "Linux MTU Path Discovery Blackholes", "Blocking ICMP Fragmentation Needed packets breaks Path MTU Discovery and stalls large TLS payloads silently."),
        ("net", "Linux BBR Congestion Control", "Switching net.ipv4.tcp_congestion_control from cubic to bbr improves throughput on high-BDP WAN links with mild packet loss."),
        ("net", "Reverse Proxy X-Forwarded-For Trust", "Strip untrusted client-supplied X-Forwarded-For headers at the edge proxy so callers cannot spoof IP rate limiters."),
        ("net", "mTLS Client Certificate Rotation", "Automate short-lived 24-hour X.509 leaf certificates via SPIFFE/SPIRE so service-to-service mTLS never breaks on expiry."),
        ("net", "BGP Anycast Edge Routing", "Announce the same IPv4 prefix from multiple global PoPs so users automatically route to the nearest healthy edge node."),
        ("net", "Linux Conntrack Table Overflow", "High-churn NAT gateways drop packets with nf_conntrack: table full; monitor nf_conntrack_count against nf_conntrack_max."),
        ("net", "HTTP Keep-Alive Pool Sizing", "Match outbound HTTP client maxIdleConnsPerHost to expected downstream concurrency to avoid constant TLS re-handshakes."),
        ("red", "Redis HyperLogLog Unique Counting", "Estimate cardinalities across millions of unique visitors using PFADD and PFCOUNT in a fixed 12 KB memory footprint."),
        ("red", "Redis Lua Script Atomicity", "Execute multi-key check-and-set workflows inside EVALSHA Lua scripts so no concurrent client interleaves between read and write."),
        ("red", "Redis Streams Consumer Groups", "Use XREADGROUP and XACK on Redis Streams for lightweight persistent work queues with pending-entry recovery."),
        ("red", "Redis Big Key Latency Spikes", "Deleting a 5-million-element hash with DEL freezes the main thread; use UNLINK for asynchronous background deallocation."),
        ("red", "Redis Sentinel Failover Quorum", "Deploy at least three Sentinel nodes across distinct failure domains so leader election survives single-zone partitions."),
        ("red", "Redis TLS Termination Overhead", "Native Redis TLS adds CPU overhead on the single main thread; enable io-threads for socket read/write offloading."),
        ("api", "GraphQL N+1 DataLoader Batching", "Wrap nested GraphQL field resolvers in a per-request DataLoader that coalesces duplicate ID lookups into one batched query."),
        ("api", "API Versioning via Media Types vs Path", "Prefix breaking external API versions in the URL path (/v2/orders) and maintain strict backward compatibility for additive JSON fields."),
        ("api", "Webhook HMAC Signature Verification", "Sign outbound webhook payloads with HMAC-SHA256 plus a replay timestamp window and compare signatures in constant time."),
        ("api", "CORS Preflight Cache Max-Age", "Return Access-Control-Max-Age: 86400 on OPTIONS preflight responses so browsers skip redundant round trips before POST calls."),
        ("api", "HTTP ETag Conditional GET 304", "Compute strong ETags on read-heavy resources and return 304 Not Modified when If-None-Match matches, saving egress bandwidth."),
        ("api", "Graceful Degradation & Shedding Load", "Reject low-priority background traffic with HTTP 503 early when queue latency crosses 50 ms to keep checkout endpoints fast."),
        ("api", "Streaming Chunked Transfer Encoding", "Flush Server-Sent Events (SSE) incrementally with X-Accel-Buffering: no so reverse proxies do not buffer AI token streams."),
        ("api", "API Request Payload Size Limits", "Cap max HTTP request body bytes at the ingress gateway to prevent memory exhaustion from malformed multi-gigabyte JSON uploads."),
        ("kaf", "Kafka Log Compaction for State Topics", "Enable cleanup.policy=compact on entity-state topics so Kafka retains the latest value per key while discarding older overwrites."),
        ("kaf", "Kafka Producer Batching linger.ms", "Set linger.ms=10 and compression.type=lz4 on high-volume producers to pack messages into fewer larger broker network requests."),
        ("kaf", "Kafka min.insync.replicas Durability", "Combine acks=all with min.insync.replicas=2 on replication-factor-3 topics so acknowledged writes survive a sudden broker loss."),
        ("kaf", "Kafka Schema Registry Compatibility", "Enforce BACKWARD schema compatibility in Avro/Protobuf registries so new consumers can always deserialize historical events."),
        ("kaf", "Kafka Zero-Copy Broker Transfers", "Kafka brokers transfer segment files directly from disk page cache to consumer sockets without deserializing payloads in JVM heap."),
        ("obs", "Structured JSON Logging & Sampling", "Emit machine-parseable JSON logs with correlation IDs and tail-sample verbose debug traces to control log-ingestion spend."),
        ("obs", "Golden Signals Four-Metric Dashboard", "Track Latency, Traffic, Errors, and Saturation per service before adding secondary infrastructure charts."),
        ("obs", "Prometheus Counter Reset & rate()", "Always wrap monotonically increasing Prometheus counters in rate() or increase() so pod restarts do not create negative spikes."),
        ("obs", "Synthetic Canary Probes from Edge", "Run external multi-region synthetic checks every 60 seconds to detect DNS or TLS outages that internal metrics miss."),
        ("obs", "Log Retention Tiering Hot vs Cold", "Keep 7 days of indexed logs on NVMe for instant incident search and archive 1-year compliance logs to compressed object storage."),
        ("sys", "Linux HugePages & TLB Miss Reduction", "Enable 2 MB Transparent or Explicit HugePages for multi-gigabyte databases to slash page-table walks and CPU TLB misses."),
        ("sys", "Memory Leak Triage with RSS vs Heap", "Compare process RSS against language heap metrics to distinguish native C extension leaks from garbage-collected object retention."),
        ("sys", "Linux io_uring Async Disk I/O", "Submit batches of non-blocking storage reads and writes via shared ring buffers in io_uring to avoid per-operation syscall overhead."),
        ("sys", "CPU Context Switch & Run Queue Latency", "Inspect vmstat cs and /proc/schedstat when oversubscribed containers spend more cycles switching threads than running work."),
        ("sys", "Ring Buffer Lock-Free SPSC Queues", "Single-producer single-consumer ring buffers using acquire/release atomic indices pass millions of messages per second without mutexes."),
        ("sys", "Copy-on-Write Fork Memory Spikes", "Forking a write-heavy in-memory process duplicates dirty 4 KB pages on every mutation, briefly doubling host RAM consumption."),
        ("ai", "Cross-Encoder Reranking Top-20 Candidates", "After fast hybrid retrieval returns 20 candidates, a cross-encoder scores query-document pairs jointly for top-5 precision gains."),
        ("ai", "Embedding Matryoshka Dimension Truncation", "Models trained with Matryoshka Representation Learning allow slicing 1536-dim vectors down to 256 dims with minimal recall loss."),
        ("ai", "Prompt Caching Prefix KV Reuse", "Keep static system prompts and tool schemas byte-identical at the start of LLM requests so inference engines reuse cached KV prefixes."),
        ("ai", "Vector Quantization Scalar int8 & Binary", "Compressing float32 embeddings into int8 slashes vector RAM by 4x while retaining over 97% retrieval recall after rescoring."),
        ("ai", "Semantic Caching for Repeated Queries", "Cache LLM answers keyed by normalized query embeddings above 0.96 cosine similarity to serve frequent FAQ prompts in 5 ms."),
        ("ai", "RAG Faithfulness & Context Recall Evals", "Evaluate retrieval Recall@K independently from LLM generation faithfulness so you know whether hallucinations stem from search or prompting."),
    ]

    for j, (prefix, title, body) in enumerate(distractor_specs, start=1):
        rb_type, owner, tools = subsystem_meta[prefix]
        runbook_code = f"RB-{prefix.upper()}-{7100 + j * 19}"
        alert_code = f"ALT_{prefix.upper()}_{2100 + j * 11}"
        full_text = (
            f"{rb_type} ({runbook_code}, alert {alert_code}). Owned by {owner}; standard diagnostics: {tools}. "
            f"{body} "
            f"Escalation metadata: verify dashboards before applying configuration updates, record the runbook "
            f"reference {runbook_code} and alert identifier {alert_code} in the incident timeline, validate staging "
            f"rollout metrics for fifteen minutes, and notify the {owner} on-call rotation if error rates persist."
        )
        enriched.append({"id": f"dist_{j:02d}", "title": title, "text": full_text})

    # Write 120 realistic docs
    (DATA_DIR / "docs.json").write_text(json.dumps(enriched, indent=2), encoding="utf-8")

    # Build 60 realistic evaluation queries:
    # - 30 Exact/Opaque Code & Flag queries (real on-call searches: bare incident code, alert ID, SQLSTATE, flag!)
    # - 30 Pure Conceptual / Symptom queries (real user questions with minimal lexical overlap!)
    exact_targets = [
        "pg_01", "pg_02", "pg_03", "pg_04", "pg_05", "pg_07", "pg_08", "pg_09",
        "k8s_01", "k8s_03", "k8s_06", "k8s_08",
        "net_01", "net_03", "net_04", "net_07",
        "red_01", "red_03", "red_04",
        "api_01", "api_02", "api_05", "api_07",
        "kaf_02", "kaf_03",
        "obs_03", "obs_04",
        "sys_01", "sys_03", "sys_06",
    ]
    queries: list[dict] = []
    for idx, did in enumerate(exact_targets, start=1):
        rb_code, alt_code = code_map[did]
        # Alternate between bare runbook ID, bare alert ID, and incident lookup phrasing
        if idx % 3 == 1:
            q_str = f"remediation steps for {rb_code}"
        elif idx % 3 == 2:
            q_str = f"how to resolve alert {alt_code}"
        else:
            q_str = f"{rb_code} {alt_code}"
        queries.append({"id": f"q{idx:02d}", "category": "exact_code", "query": q_str, "expected_doc": did})

    conceptual_pairs = [
        ("pg_01", "too many simultaneous browser sessions eating nine megabytes each and blocking logins"),
        ("pg_02", "hard drive keeps getting fuller even after wiping out millions of old entries"),
        ("pg_05", "simple column addition caused every normal storefront viewer to hang indefinitely"),
        ("pg_06", "looking up customer purchases scans the entire disk instead of jumping straight there"),
        ("pg_09", "non-critical click telemetry writes feel slow because every commit waits on spinning disk"),
        ("pg_10", "which field belongs first when ordering a two-column lookup structure"),
        ("k8s_02", "container orchestrator keeps murdering healthy web workers whenever the storage tier blips"),
        ("k8s_04", "brief gateway failures show up for a couple seconds every time we push a new version"),
        ("k8s_05", "orchestrator cannot fetch container artifacts because public registry throttled our pulls"),
        ("k8s_07", "routine host patching knocked out all replicas of our stateless frontend at once"),
        ("net_02", "pooled outbound socket throws reset because an intermediate firewall quietly hung up"),
        ("net_05", "is early resumed encryption round trip safe for charging someone a second time"),
        ("net_06", "dropping one single packet on spotty cellular stalls every parallel stream sharing that pipe"),
        ("net_08", "clients keep talking to a dead regional endpoint for an hour after we switched regions"),
        ("red_02", "popular item disappears and five hundred concurrent shoppers hammer storage simultaneously"),
        ("red_05", "fetching a hundred tiny values sequentially spends almost all its time flying over the wire"),
        ("red_06", "one famous influencer account overwhelms one single partition across twenty machines"),
        ("api_03", "one frozen third-party checkout endpoint freezes completely unrelated sign-in screens"),
        ("api_04", "synchronized automated re-attempts multiplied incoming traffic and stopped recovery"),
        ("api_06", "jumping to page five thousand crawls slowly and repeats items as new posts arrive"),
        ("api_08", "how to immediately kick out a hijacked stateless credential before its clock expires"),
        ("kaf_01", "twelve worker containers deployed yet eight sit completely idle while backlog grows"),
        ("kaf_04", "one broken malformed event repeatedly crashes the worker and stalls everything behind it"),
        ("obs_01", "mean response looks snappy yet one out of five multi-call page loads feels sluggish"),
        ("obs_02", "how many minutes of outage per month does three nines reliability actually allow"),
        ("sys_02", "two threads modifying completely unrelated numbers still fight over hardware memory blocks"),
        ("sys_04", "serving big static downloads wastes cycles copying bytes repeatedly between kernel and app"),
        ("sys_05", "adding one extra cache box forced almost every stored entry to move to a new host"),
        ("ai_01", "rigid fixed-length text splits chop right between a failure symptom and its fix"),
        ("ai_06", "long conversations eat massive GPU memory storing past attention tensors"),
    ]
    for offset, (did, q_str) in enumerate(conceptual_pairs, start=31):
        queries.append({"id": f"q{offset:02d}", "category": "conceptual", "query": q_str, "expected_doc": did})

    (DATA_DIR / "queries.json").write_text(json.dumps(queries, indent=2), encoding="utf-8")
    print(f"Wrote {len(enriched)} docs and {len(queries)} queries to {DATA_DIR}")


if __name__ == "__main__":
    build()

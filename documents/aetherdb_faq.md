# AetherDB Distributed Database FAQ & Reference Guide

Welcome to the official technical documentation for AetherDB, a next-generation distributed document database designed for high performance, vector search, and strict consistency.

---

## 1. Overview and Architecture

### What is AetherDB?
AetherDB is a decentralized, serverless document database built from the ground up for hybrid transactional and analytical processing (HTAP). It uses a custom consensus engine built on the Raft-based consensus protocol to guarantee high availability and database consistency.

### What is the node topology of AetherDB?
AetherDB utilizes a strict Coordinator-Worker topology:
* **Coordinator Nodes:** Responsible for query parsing, authentication, request routing, and transaction coordination. They do not store user data shards.
* **Worker Nodes:** Responsible for storing data shards, executing local index scans, and performing vector similarity operations.

### What ports are used by AetherDB?
By default, Coordinator nodes listen for client connections on port **18450**. Worker nodes communicate internally with each other and with the coordinators using port **18451** for data replication and consensus heartbeats.

---

## 2. Write Concerns and Durability

### What write concern levels does AetherDB support?
AetherDB supports three distinct write concern levels to allow developers to balance write speed and durability guarantees:
1. `AETHER_LOCAL`: The write is acknowledged as soon as it is written to the local page cache of the primary Worker node. This offers the lowest latency but carries a risk of data loss if the node crashes before disk flushing.
2. `AETHER_REPLICATED`: The write is acknowledged only after being successfully written to the page cache of a quorum of Worker nodes (majority) in the replica set.
3. `AETHER_STRONG`: The write is acknowledged only after it has been committed and flushed to non-volatile disk storage across all active Worker nodes in the replica set, ensuring strict serializability.

---

## 3. Indexing Mechanisms

### What indexing strategies does AetherDB support?
AetherDB provides native indexing optimizations:
* **VectorIndex:** Specifically designed for semantic search and high-dimensional embeddings. It implements the HNSW (Hierarchical Navigable Small World) algorithm. The maximum supported dimension count is **1536**.
* **TimeIndex:** Tailored for time-series datasets. It automatically shards documents into 1-hour time-based partitions on disk based on a specified timestamp field, allowing extremely fast time-range queries.

---

## 4. Aether Query Language (AEQL)

### What is the query language of AetherDB?
AetherDB uses **AEQL (Aether Query Language)**, a JSON-based querying format. 

### How do I write a basic query in AEQL?
To filter documents in a collection where the field `status` is equal to `"active"`, use the following JSON payload:
```json
{
  "query": {
    "field": "status",
    "operator": "EQUALS",
    "value": "active"
  }
}
```

### How do I execute a vector search in AEQL?
To perform a vector similarity search using an embedding, use the `vector_search` construct:
```json
{
  "vector_search": {
    "index": "my_vector_index",
    "vector": [0.15, -0.22, 0.89, 0.04],
    "top_k": 5
  }
}
```

---

## 5. System Limits and Payloads

### What is the maximum document size limit?
The maximum individual document size allowed in AetherDB is **16 megabytes (16MB)**. Documents exceeding this size will trigger a `PayloadTooLargeException`.

### What is the maximum query payload size limit?
The maximum size of a single incoming AEQL query request is **32 megabytes (32MB)**.

### What is the connection limit?
A standard AetherDB cluster limits the maximum number of concurrent client connections to **10,000** to protect coordinator nodes from resource exhaustion.

---

## 6. Pricing Tiers and SLA

AetherDB offers three primary hosting tiers:
* **Developer Tier:** Cost is **$0/month**. Includes up to 5GB of storage, shared coordinators, and has no uptime SLA guarantee.
* **Scale Tier:** Cost is **$99/month**. Includes up to 500GB of storage, dedicated coordinators, and a **99.9% uptime SLA** guarantee.
* **Enterprise Tier:** Cost is **Custom**. Includes unlimited storage, dedicated multi-region clusters, and a **99.99% uptime SLA** guarantee.

---

## 7. Backup and Disaster Recovery

### How are backups initiated in AetherDB?
Database backups are triggered via the command-line interface using the `aether-cli backup` command with the `--backup-type=snapshot` parameter.

### What is the default compression and file format?
By default, snapshot backups are compressed using the **zstd** algorithm and saved to disk with the file extension **.aether_backup**.

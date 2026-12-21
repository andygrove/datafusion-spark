<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# datafusion-spark-connect

A [Spark Connect] server for [Apache DataFusion]. PySpark and the other Spark Connect clients
can run SQL and DataFrame queries on DataFusion, with the Spark functions of
[`datafusion-spark`](../spark) and the Spark SQL planner of [`datafusion-spark-sql`](../sql).

```shell
cargo run --release -p datafusion-spark-connect --example server -- 127.0.0.1:15002
```

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder.remote("sc://localhost:15002").getOrCreate()
spark.sql("SELECT xxhash64(1)").show()
spark.range(5).filter("id % 2 = 0").show()
```

The server implements the Spark Connect protocol of Spark 4.1.1. Building it needs `protoc`.

## Sessions

Each Spark Connect session gets its own DataFusion `SessionContext`. `SparkConnectServer::new()`
creates it in this process with `spark_session_state`. To run sessions elsewhere, for example on
a distributed engine, give the server a function that creates them:

```rust,ignore
let server = SparkConnectServer::with_session_factory(|user| async move {
    // A SessionContext with the Spark functions of datafusion-spark registered.
    my_session(user).await
});
```

## What is supported

- SQL, planned by `datafusion-spark-sql`, and `selectExpr`/`expr` strings
- DataFrame relations: projections, filters, joins, aggregates, sorts, set operations, windows,
  subqueries, generators such as `explode`, and the `stat` functions `cov`, `corr`,
  `approxQuantile` and `crosstab`
- Reading and writing Parquet, CSV and JSON files, temporary views and the catalog API
- `spark.conf`, `printSchema`, `explain` and `show`

Results match Spark only as far as `datafusion-spark` and DataFusion implement Spark's behavior.
Python UDFs, artifacts, streaming and global temporary views are not supported.

[Spark Connect]: https://spark.apache.org/docs/latest/spark-connect-overview.html
[Apache DataFusion]: https://datafusion.apache.org

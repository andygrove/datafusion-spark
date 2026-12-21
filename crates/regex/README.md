<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# datafusion-spark-regex

Regular expressions with the syntax and behavior of Java's `java.util.regex` on JDK 17, which
Apache Spark uses for its regex functions such as `rlike`, `regexp_replace` and `split`.

```rust
use datafusion_spark_regex::JavaRegex;

let re = JavaRegex::new(r"(?i)\QA.B\E\d+$").unwrap();
assert!(re.is_match("xa.b12\n").unwrap());
```

`JavaRegex` parses a pattern with Java's rules and translates it into an equivalent
[fancy-regex] pattern, which runs it. The translation covers Java's syntax, its line
terminators, ASCII-only `\w`, `\d`, `\s` and case folding by default, JDK 17's `\b`, and the
character properties of JDK 17. The crate documentation lists the differences that remain.

The behavior was established by testing JDK 17 as a black box, not from its source code.
`tests/java` holds the corpus of patterns, the expected results generated on a JVM, and the
programs that generate them and the tables in `src/tables.rs`.

## Benchmarks

`benches/java_regex.rs` times common Spark patterns, and `benches/java/Bench.java` runs the same
patterns on the same rows with `java.util.regex`:

```shell
cargo bench -p datafusion-spark-regex
java crates/regex/benches/java/Bench.java
```

[fancy-regex]: https://crates.io/crates/fancy-regex

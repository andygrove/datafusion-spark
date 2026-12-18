// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! End-to-end tests: Spark SQL parsed and planned by this crate, executed by
//! DataFusion with the Spark functions registered.

#![cfg(feature = "core")]

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, IntervalUnit, TimeUnit};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::{Result, TableReference};
use datafusion::error::DataFusionError;
use datafusion::execution::SessionStateBuilder;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_spark::SessionStateBuilderSpark;
use datafusion_spark_sql::ast::{ExtensionNode, Ident, Statement};
use datafusion_spark_sql::parser::{PResult, Parser, ParserExtension, parse_query};
use datafusion_spark_sql::planner::{PlannerExtension, PlanningContext};
use datafusion_spark_sql::session::{SparkSql, SparkSqlContext};

async fn context() -> SessionContext {
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_spark_features()
        .build();
    let ctx = SessionContext::new_with_state(state);
    for sql in [
        "CREATE TABLE t (a INT, b VARCHAR, c DOUBLE) AS VALUES \
         (1, 'x', 1.5), (2, 'y', NULL), (3, NULL, 3.5), (NULL, 'x', 4.0)",
        "CREATE TABLE u (a INT, d VARCHAR) AS VALUES (1, 'one'), (3, 'three'), (5, 'five')",
        "CREATE TABLE arrays (id INT, xs INT[]) AS VALUES (1, [1, 2]), (2, []), (3, NULL)",
    ] {
        ctx.sql(sql).await.unwrap().collect().await.unwrap();
    }
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> String {
    let batches = ctx
        .spark_sql(sql)
        .await
        .unwrap_or_else(|e| panic!("planning {sql}: {e}"))
        .collect()
        .await
        .unwrap_or_else(|e| panic!("running {sql}: {e}"));
    pretty_format_batches(&batches).unwrap().to_string()
}

async fn query(sql: &str) -> String {
    run(&context().await, sql).await
}

async fn types(sql: &str) -> Vec<DataType> {
    let df = context().await.spark_sql(sql).await.unwrap();
    df.schema()
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect()
}

async fn error(sql: &str) -> String {
    match context().await.spark_sql(sql).await {
        Ok(df) => match df.collect().await {
            Ok(_) => panic!("{sql} should fail"),
            Err(e) => e.to_string(),
        },
        Err(e) => e.to_string(),
    }
}

fn lines(table: &str) -> Vec<&str> {
    table.lines().collect()
}

#[tokio::test]
async fn literal_types() {
    assert_eq!(
        types("SELECT 1, 2147483648, 1.5, 1e3, 1Y, 2S, 3L, 4.0F, 5.0D, 6.5BD, 'a', X'0A', NULL").await,
        vec![
            DataType::Int32,
            DataType::Int64,
            DataType::Decimal128(2, 1),
            DataType::Float64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int64,
            DataType::Float32,
            DataType::Float64,
            DataType::Decimal128(2, 1),
            DataType::Utf8,
            DataType::Binary,
            DataType::Null,
        ]
    );
    assert_eq!(types("SELECT -2147483648").await, vec![DataType::Int32]);
    assert_eq!(
        types("SELECT DATE '2020-01-01', TIMESTAMP_NTZ '2020-01-01 00:00:00'").await,
        vec![
            DataType::Date32,
            DataType::Timestamp(TimeUnit::Microsecond, None)
        ]
    );
}

#[tokio::test]
async fn spark_arithmetic() {
    let result = query("SELECT 5 / 2, 5 DIV 2, 7 % 3").await;
    assert_eq!(
        lines(&result),
        vec![
            "+---------+-----------+---------+",
            "| (5 / 2) | (5 DIV 2) | (7 % 3) |",
            "+---------+-----------+---------+",
            "| 2.5     | 2         | 1       |",
            "+---------+-----------+---------+",
        ]
    );
    assert_eq!(
        types("SELECT 5 / 2, 5 DIV 2").await,
        vec![DataType::Float64, DataType::Int64]
    );
    let result =
        query("SELECT 'a' || 'b' AS s, 1 <=> NULL AS n, NULL <=> NULL AS m").await;
    assert!(result.contains("| ab | false | true |"), "{result}");
    let result = query("SELECT shiftleft(1, 3) AS l, 8 >> 1 AS r, -8 >>> 28 AS u").await;
    assert!(result.contains("| 8 | 4 | 15 |"), "{result}");
}

#[tokio::test]
async fn case_insensitive_names() {
    let result = query("SELECT T.A, B FROM T WHERE A = 1").await;
    assert!(result.contains("| 1 | x |"), "{result}");
}

#[tokio::test]
async fn group_by_ordinal_and_alias() {
    let expected = vec![
        "+---+---+",
        "| k | n |",
        "+---+---+",
        "|   | 1 |",
        "| x | 2 |",
        "| y | 1 |",
        "+---+---+",
    ];
    let result = query("SELECT b AS k, count(*) AS n FROM t GROUP BY 1 ORDER BY 1").await;
    assert_eq!(lines(&result), expected);
    let result = query("SELECT b AS k, count(*) AS n FROM t GROUP BY k ORDER BY k").await;
    assert_eq!(lines(&result), expected);
    let result = query("SELECT b, count(*) FROM t GROUP BY ALL ORDER BY b").await;
    assert_eq!(lines(&result).len(), 7, "{result}");
    let result =
        query("SELECT b, sum(a) AS s FROM t GROUP BY b HAVING s > 1 ORDER BY s DESC")
            .await;
    assert!(
        !result.contains("| x | 1 |") && result.contains("| y | 2 |"),
        "{result}"
    );
}

#[tokio::test]
async fn order_by_nulls_default() {
    let result = query("SELECT a FROM t ORDER BY a").await;
    assert_eq!(lines(&result)[3], "|   |", "{result}");
    let result = query("SELECT a FROM t ORDER BY a DESC").await;
    assert_eq!(lines(&result)[6], "|   |", "{result}");
    let result = query("SELECT a, c FROM t ORDER BY c DESC NULLS FIRST, a").await;
    assert_eq!(lines(&result)[3], "| 2 |     |", "{result}");
}

#[tokio::test]
async fn order_by_column_not_selected() {
    let result = query("SELECT b FROM t WHERE a IS NOT NULL ORDER BY a DESC").await;
    assert_eq!(lines(&result)[3], "|   |", "{result}");
}

#[tokio::test]
async fn values_and_aliases() {
    let result = query("SELECT * FROM VALUES (1, 'a'), (2, 'b')").await;
    assert!(result.contains("| col1 | col2 |"), "{result}");
    let result = query("SELECT x, y FROM VALUES (1, 'a') AS v(x, y)").await;
    assert!(result.contains("| 1 | a |"), "{result}");
    let result = query("VALUES (1, 2) AS t(a, b)").await;
    assert!(result.contains("| a | b |"), "{result}");
    let result = query("SELECT * FROM (SELECT 1, 2) AS s(p, q)").await;
    assert!(result.contains("| p | q |"), "{result}");
}

#[tokio::test]
async fn set_operations_default_to_distinct() {
    let result = query("SELECT 1 AS x UNION SELECT 1 UNION SELECT 2 ORDER BY x").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT 1 AS x UNION ALL SELECT 1").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT a FROM t INTERSECT SELECT a FROM u ORDER BY 1").await;
    assert!(
        result.contains("| 1 |") && result.contains("| 3 |"),
        "{result}"
    );
    let result = query("SELECT a FROM u EXCEPT SELECT a FROM t").await;
    assert!(
        result.contains("| 5 |") && !result.contains("| 1 |"),
        "{result}"
    );
}

#[tokio::test]
async fn joins() {
    let result = query("SELECT t.a, d FROM t JOIN u ON t.a = u.a ORDER BY t.a").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT * FROM t JOIN u USING (a) ORDER BY a").await;
    assert!(result.contains("| a | b | c   | d     |"), "{result}");
    let result = query("SELECT count(*) FROM t LEFT ANTI JOIN u ON t.a = u.a").await;
    assert!(result.contains("| 2 "), "{result}");
    let result = query("SELECT count(*) FROM t LEFT SEMI JOIN u ON t.a = u.a").await;
    assert!(result.contains("| 2 "), "{result}");
    let result = query("SELECT count(*) FROM t, u").await;
    assert!(result.contains("| 12 "), "{result}");
    let result = query("SELECT a, d FROM t NATURAL JOIN u ORDER BY a").await;
    assert!(result.contains("| 3 | three |"), "{result}");
}

#[tokio::test]
async fn subqueries() {
    let result = query("SELECT a FROM t WHERE a IN (SELECT a FROM u) ORDER BY a").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query(
        "SELECT a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a) ORDER BY a",
    )
    .await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT (SELECT max(a) FROM u) AS m").await;
    assert!(result.contains("| 5 |"), "{result}");
    let result =
        query("SELECT a, (SELECT max(d) FROM u WHERE u.a = t.a) AS d FROM t WHERE a = 3")
            .await;
    assert!(result.contains("| 3 | three |"), "{result}");
}

#[tokio::test]
async fn windows() {
    let result = query(
        "SELECT a, row_number() OVER (ORDER BY a) AS r, sum(a) OVER w AS s FROM t \
         WHERE a IS NOT NULL WINDOW w AS (ORDER BY a ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) \
         ORDER BY a",
    )
    .await;
    assert!(result.contains("| 3 | 3 | 6 |"), "{result}");
    let result = query(
        "SELECT a FROM t WHERE a IS NOT NULL QUALIFY row_number() OVER (ORDER BY a DESC) = 1",
    )
    .await;
    assert!(result.contains("| 3 |"), "{result}");
}

#[tokio::test]
async fn ctes() {
    let result = query(
        "WITH x AS (SELECT a FROM t WHERE a > 1), y(z) AS (SELECT a * 10 FROM x) \
         SELECT z FROM y ORDER BY z",
    )
    .await;
    assert!(
        result.contains("| 20 |") && result.contains("| 30 |"),
        "{result}"
    );
}

#[tokio::test]
async fn lateral_view_explode() {
    let result =
        query("SELECT id, x FROM arrays LATERAL VIEW explode(xs) e AS x ORDER BY id, x")
            .await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query(
        "SELECT id, e.x FROM arrays LATERAL VIEW OUTER explode(xs) e AS x ORDER BY id, x",
    )
    .await;
    assert_eq!(lines(&result).len(), 8, "{result}");
}

#[tokio::test]
async fn grouping_sets() {
    let result =
        query("SELECT b, count(*) AS n FROM t GROUP BY ROLLUP (b) ORDER BY b, n").await;
    assert!(
        result.contains("|   | 1 |") && result.contains("|   | 4 |"),
        "{result}"
    );
    let result = query(
        "SELECT b, count(*) AS n FROM t GROUP BY GROUPING SETS ((b), ()) ORDER BY n DESC",
    )
    .await;
    assert!(lines(&result)[3].contains("| 4 |"), "{result}");
}

#[tokio::test]
async fn expressions() {
    let result = query(
        "SELECT CASE WHEN a > 1 THEN 'big' ELSE 'small' END AS s, a BETWEEN 1 AND 2 AS bt, \
         b LIKE 'x%' AS l, b RLIKE '^y' AS r, CAST(a AS STRING) AS cs, a::BIGINT AS dc \
         FROM t WHERE a = 2",
    )
    .await;
    assert!(
        result.contains("| big | true | false | true | 2  | 2  |"),
        "{result}"
    );
    let result = query(
        "SELECT EXTRACT(YEAR FROM DATE '2024-03-05') AS y, SUBSTRING('spark' FROM 2 FOR 3) AS s, \
         TRIM(BOTH 'x' FROM 'xxaxx') AS t, POSITION('a' IN 'spark') AS p",
    )
    .await;
    assert!(result.contains("| 2024 | par | a | 3 |"), "{result}");
    let result = query(
        "SELECT array(1, 2, 3)[0] AS e, named_struct('k', 1).k AS f, (1 AS x, 2 AS y).y AS g, \
         STRUCT(a, b AS bb).bb AS h FROM t WHERE a = 1",
    )
    .await;
    assert!(result.contains("| 1 | 1 | 2 | x |"), "{result}");
    let result =
        query("SELECT (a, b) IN ((1, 'x'), (2, 'z')) AS m FROM t ORDER BY a NULLS LAST")
            .await;
    assert!(lines(&result)[3].contains("true"), "{result}");
}

#[tokio::test]
async fn intervals() {
    assert_eq!(
        types("SELECT INTERVAL '1' YEAR, INTERVAL 1 DAY 2 HOURS").await,
        vec![
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Duration(TimeUnit::Microsecond),
        ]
    );
}

#[tokio::test]
async fn pipe_operators() {
    let result =
        query("FROM t |> WHERE a > 1 |> SELECT a, b |> ORDER BY a DESC |> LIMIT 1").await;
    assert!(result.contains("| 3 |   |"), "{result}");
    let result = query("TABLE u |> AGGREGATE count(*) AS n").await;
    assert!(result.contains("| 3 |"), "{result}");
}

#[tokio::test]
async fn statements() {
    let ctx = context().await;
    run(&ctx, "CREATE TEMPORARY VIEW v AS SELECT a + 1 AS a1 FROM t").await;
    let result = run(&ctx, "SELECT max(a1) FROM v").await;
    assert!(result.contains("| 4 "), "{result}");
    run(&ctx, "CREATE TABLE w AS SELECT a FROM u WHERE a > 1").await;
    run(&ctx, "INSERT INTO w VALUES (7)").await;
    let result = run(&ctx, "SELECT count(*) FROM w").await;
    assert!(result.contains("| 3 "), "{result}");
    run(&ctx, "DROP TABLE w").await;
    run(&ctx, "SET spark.sql.session.timeZone = 'UTC'").await;
    assert_eq!(
        ctx.state()
            .config_options()
            .execution
            .time_zone
            .as_ref()
            .map(|t| t.to_string()),
        Some("UTC".to_string())
    );
    let result = run(&ctx, "EXPLAIN SELECT a FROM t").await;
    assert!(result.contains("logical_plan"), "{result}");
}

#[tokio::test]
async fn clear_errors() {
    assert!(
        error("SELECT nope FROM t")
            .await
            .contains("Cannot resolve column `nope`")
    );
    assert!(
        error("SELECT * FROM t TABLESAMPLE (10 PERCENT)")
            .await
            .contains("TABLESAMPLE")
    );
    assert!(
        error("SELECT a, count(*) FROM t")
            .await
            .contains("GROUP BY")
    );
    assert!(
        error("SELECT nofunc(1)")
            .await
            .contains("Unknown function `nofunc`")
    );
}

// ---------------------------------------------------------------------------
// Extensions
// ---------------------------------------------------------------------------

/// `SHOW ROW COUNT table`: a statement added by an extension.
#[derive(Debug, Clone, PartialEq)]
struct ShowRowCount(Ident);

impl fmt::Display for ShowRowCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SHOW ROW COUNT {}", self.0)
    }
}

#[derive(Debug)]
struct RowCountParser;

impl ParserExtension for RowCountParser {
    fn parse_statement(&self, p: &mut Parser<'_>) -> PResult<Option<Statement>> {
        if !p.eat_keywords(&["SHOW", "ROW", "COUNT"]) {
            return Ok(None);
        }
        let table = p.parse_ident()?;
        Ok(Some(Statement::Extension(ExtensionNode::new(
            ShowRowCount(table),
        ))))
    }
}

#[derive(Debug)]
struct RowCountPlanner;

impl PlannerExtension for RowCountPlanner {
    fn table_references(&self, node: &ExtensionNode) -> Vec<TableReference> {
        match node.downcast_ref::<ShowRowCount>() {
            Some(ShowRowCount(table)) => {
                vec![TableReference::bare(table.value.to_lowercase())]
            }
            None => vec![],
        }
    }

    fn plan_statement(
        &self,
        node: &ExtensionNode,
        planner: &dyn PlanningContext,
    ) -> Result<Option<LogicalPlan>> {
        let Some(ShowRowCount(table)) = node.downcast_ref::<ShowRowCount>() else {
            return Ok(None);
        };
        let query = parse_query(&format!("SELECT count(*) AS row_count FROM {table}"))
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        planner.plan_query(&query).map(Some)
    }
}

#[tokio::test]
async fn parser_and_planner_extensions() {
    let ctx = context().await;
    let spark = SparkSql::new()
        .with_parser_extension(Arc::new(RowCountParser))
        .with_planner_extension(Arc::new(RowCountPlanner));
    let statements = spark.parse("SHOW ROW COUNT u").unwrap();
    assert_eq!(statements[0].to_string(), "SHOW ROW COUNT u");
    let batches = spark
        .sql(&ctx, "SHOW ROW COUNT u")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let result = pretty_format_batches(&batches).unwrap().to_string();
    assert!(result.contains("| 3 "), "{result}");
    // The core parser does not know the statement.
    assert!(SparkSql::new().parse("SHOW ROW COUNT u").is_err());
}

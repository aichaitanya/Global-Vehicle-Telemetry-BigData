from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    avg,
    sum as spark_sum,
    concat,
    lit,
    floor,
    rand,
    when,
    split,
    round as spark_round
)

# Spark Session
spark = (
    SparkSession.builder
    .appName("TelemetrySaltingPartitioning")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("=" * 75)
print("PART 3.2 - SALTING AND HASH PARTITIONING")
print("=" * 75)

# Load telemetry dataset
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/synthetic_fleet_telemetry.csv")
)

# Remove rows where engine temperature is missing.
clean_df = df.filter(col("engine_temp").isNotNull())

# Identify skewed / hot vehicles
# Dataset analysis showed these three vehicles contain
# approximately 63,000 records each versus ~62 normally.
# We detect them programmatically rather than hard-code them.
# Threshold 1000 safely separates normal and skewed keys here.

vehicle_counts = (
    clean_df
    .groupBy("vehicle_id")
    .agg(count("*").alias("log_count"))
)

hot_vehicle_rows = (
    vehicle_counts
    .filter(col("log_count") > 1000)
    .select("vehicle_id")
    .collect()
)

hot_vehicles = [row["vehicle_id"] for row in hot_vehicle_rows]

print("\nDetected hot vehicles:")
for vehicle in hot_vehicles:
    print(" -", vehicle)

# Baseline aggregation WITHOUT salting
print("\n--- BASELINE: UNSALTED AGGREGATION ---")

baseline = (
    clean_df
    .groupBy("vehicle_id")
    .agg(
        spark_round(
            avg("engine_temp"), 2
        ).alias("avg_engine_temp")
    )
)

baseline_hot = (
    baseline
    .filter(col("vehicle_id").isin(hot_vehicles))
    .orderBy("vehicle_id")
)

baseline_hot.show(truncate=False)

# Add salt to hot keys
SALT_BUCKETS = 8

salted_df = (
    clean_df
    .withColumn(
        "salt",
        when(
            col("vehicle_id").isin(hot_vehicles),
            floor(rand(seed=42) * SALT_BUCKETS)
        ).otherwise(lit(0))
    )
    .withColumn(
        "salted_vehicle_id",
        concat(
            col("vehicle_id"),
            lit("_"),
            col("salt").cast("int")
        )
    )
)

# Show how hot records are distributed across salt buckets
print("\n--- HOT KEY DISTRIBUTION AFTER SALTING ---")

(
    salted_df
    .filter(col("vehicle_id").isin(hot_vehicles))
    .groupBy(
        "vehicle_id",
        "salt"
    )
    .agg(count("*").alias("records"))
    .orderBy(
        "vehicle_id",
        "salt"
    )
    .show(50, truncate=False)
)

# Explicit HASH partitioning
# repartition(number, key) uses hash partitioning.
# Records are distributed using the salted key rather than
# the original skewed vehicle_id.
partitioned_df = salted_df.repartition(
    SALT_BUCKETS,
    "salted_vehicle_id"
)

print(
    "\nPartitions after hash repartitioning:",
    partitioned_df.rdd.getNumPartitions()
)

# First-stage partial aggregation
# We calculate sum and count for every salted key.
# Splitting hot keys allows their workload to execute
# across several partitions.
partial_agg = (
    partitioned_df
    .groupBy(
        "vehicle_id",
        "salt"
    )
    .agg(
        spark_sum("engine_temp").alias("temp_sum"),
        count("engine_temp").alias("temp_count")
    )
)

# Second-stage aggregation removes salt
final_agg = (
    partial_agg
    .groupBy("vehicle_id")
    .agg(
        spark_sum("temp_sum").alias("total_temp"),
        spark_sum("temp_count").alias("total_count")
    )
    .withColumn(
        "avg_engine_temp",
        spark_round(
            col("total_temp") / col("total_count"),
            2
        )
    )
    .select(
        "vehicle_id",
        "avg_engine_temp"
    )
)

print("\n--- SALTED FINAL AGGREGATION ---")

salted_hot = (
    final_agg
    .filter(col("vehicle_id").isin(hot_vehicles))
    .orderBy("vehicle_id")
)

salted_hot.show(truncate=False)

# Verify correctness
comparison = (
    baseline
    .alias("baseline")
    .join(
        final_agg.alias("salted"),
        on="vehicle_id"
    )
    .select(
        "vehicle_id",
        col("baseline.avg_engine_temp").alias("baseline_avg"),
        col("salted.avg_engine_temp").alias("salted_avg")
    )
    .filter(col("vehicle_id").isin(hot_vehicles))
    .orderBy("vehicle_id")
)

print("\n--- CORRECTNESS CHECK ---")
comparison.show(truncate=False)

# Examine physical plan
print("\n" + "=" * 75)
print("PHYSICAL PLAN - SALTED AGGREGATION")
print("=" * 75)

final_agg.explain(mode="formatted")

spark.stop()
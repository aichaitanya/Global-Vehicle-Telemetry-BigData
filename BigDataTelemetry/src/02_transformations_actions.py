from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, round as spark_round

# Create Spark Session
spark = (
    SparkSession.builder
    .appName("TelemetryTransformationsActions")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# Load telemetry data
telemetry_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/synthetic_fleet_telemetry.csv")
)

print("=" * 70)
print("PART 3.1 - TRANSFORMATIONS AND ACTIONS")
print("=" * 70)

print(f"\nOriginal record count: {telemetry_df.count():,}")

# Narrow transformations
selected_df = telemetry_df.select(
    "vehicle_id",
    "vehicle_model",
    "timestamp",
    "engine_temp"
)

# filter() removes invalid engine temperature records.
# No redistribution of records between partitions is required.
clean_df = selected_df.filter(
    col("engine_temp").isNotNull()
)

print(f"Valid engine temperature records: {clean_df.count():,}")

# Wide transformation
avg_temp_df = (
    clean_df
    .groupBy("vehicle_model")
    .agg(
        spark_round(
            avg("engine_temp"), 2
        ).alias("avg_engine_temp")
    )
    .orderBy("vehicle_model")
)

# Action
print("\nAverage Engine Temperature per Vehicle Model:")
avg_temp_df.show(truncate=False)

# Examine physical execution plan
print("\n" + "=" * 70)
print("SPARK PHYSICAL EXECUTION PLAN")
print("=" * 70)

avg_temp_df.explain(mode="formatted")

# Partition information
print("\nInput partitions :", telemetry_df.rdd.getNumPartitions())
print("Result partitions:", avg_temp_df.rdd.getNumPartitions())

spark.stop()
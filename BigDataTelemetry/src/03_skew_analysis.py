from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count

spark = (
    SparkSession.builder
    .appName("TelemetrySkewAnalysis")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# Load telemetry dataset
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/synthetic_fleet_telemetry.csv")
)

print("=" * 70)
print("PART 3.2 - DATA SKEW ANALYSIS")
print("=" * 70)

# Basic vehicle statistics
total_records = df.count()
unique_vehicles = df.select("vehicle_id").distinct().count()

print(f"\nTotal telemetry records : {total_records:,}")
print(f"Unique vehicles         : {unique_vehicles:,}")

average_logs = total_records / unique_vehicles

print(f"Average logs/vehicle    : {average_logs:.2f}")

# Count telemetry records per vehicle
vehicle_counts = (
    df.groupBy("vehicle_id")
    .agg(count("*").alias("log_count"))
)

print("\nTop 15 vehicles by telemetry volume:")

vehicle_counts.orderBy(
    col("log_count").desc()
).show(15, truncate=False)

# Obtain most heavily represented vehicle
hot_vehicle = (
    vehicle_counts
    .orderBy(col("log_count").desc())
    .first()
)

hot_vehicle_id = hot_vehicle["vehicle_id"]
hot_vehicle_logs = hot_vehicle["log_count"]

print(f"\nMost frequent vehicle : {hot_vehicle_id}")
print(f"Logs generated        : {hot_vehicle_logs:,}")

skew_ratio = hot_vehicle_logs / average_logs

print(f"Skew ratio vs average : {skew_ratio:.2f}x")

# Examine distribution statistics
print("\nDistribution of logs per vehicle:")

vehicle_counts.select("log_count").summary(
    "count",
    "min",
    "25%",
    "50%",
    "75%",
    "max"
).show()

# Physical plan
print("\nPhysical plan for vehicle aggregation:")

vehicle_counts.explain(mode="formatted")

spark.stop()
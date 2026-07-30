from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when

# Create Spark Session
spark = (
    SparkSession.builder
    .appName("GlobalVehicleTelemetry")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("=" * 60)
print("GLOBAL VEHICLE TELEMETRY - DATA INGESTION")
print("=" * 60)

print(f"Spark Version : {spark.version}")
print(f"Spark Master  : {spark.sparkContext.master}")

# Load historical telemetry dataset
data_path = "data/synthetic_fleet_telemetry.csv"

telemetry_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(data_path)
)

# Dataset overview
print("\n--- DATASET SCHEMA ---")
telemetry_df.printSchema()

print("\n--- SAMPLE TELEMETRY RECORDS ---")
telemetry_df.show(10, truncate=False)

print("\n--- DATASET STATISTICS ---")

row_count = telemetry_df.count()
column_count = len(telemetry_df.columns)

print(f"Total Records : {row_count:,}")
print(f"Total Columns : {column_count}")

print("\nColumns:")
for column_name in telemetry_df.columns:
    print(f" - {column_name}")

# Check missing values
print("\n--- MISSING VALUE ANALYSIS ---")

missing_df = telemetry_df.select([
    count(
        when(col(c).isNull(), c)
    ).alias(c)
    for c in telemetry_df.columns
])

missing_df.show(truncate=False)

# Inspect Spark partitions
partition_count = telemetry_df.rdd.getNumPartitions()

print("\n--- PARTITION INFORMATION ---")
print(f"Initial number of partitions : {partition_count}")

print("\nData ingestion completed successfully.")

spark.stop()
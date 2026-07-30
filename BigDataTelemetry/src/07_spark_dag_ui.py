from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, round as spark_round
import time


# Create Spark Session

spark = (
    SparkSession.builder
    .appName("GlobalTelemetry_DAG_Demonstration")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.ui.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("=" * 75)
print("PART 4.1 - SPARK LAZY EVALUATION AND DAG DEMONSTRATION")
print("=" * 75)

print("\nSpark UI:")
print(spark.sparkContext.uiWebUrl)


# Load telemetry dataset

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/synthetic_fleet_telemetry.csv")
)


# Define transformations

# These transformations are LAZY.
# Spark builds a logical execution plan but does not yet
# execute the complete pipeline.

valid_df = (
    df
    .filter(col("engine_temp").isNotNull())
    .select(
        "vehicle_id",
        "vehicle_model",
        "engine_temp",
        "speed"
    )
)

high_speed_df = valid_df.filter(
    col("speed") > 80
)

model_stats_df = (
    high_speed_df
    .groupBy("vehicle_model")
    .agg(
        spark_round(
            avg("engine_temp"), 2
        ).alias("avg_engine_temp"),

        count("*").alias("telemetry_records")
    )
    .orderBy("vehicle_model")
)

print("\nTransformations have been DEFINED.")
print("The final telemetry pipeline has not yet been materialised.")
print("\nPress ENTER to trigger the ACTION...")

input()


# ACTION

# show() triggers Spark execution.
# Spark now optimises the plan, creates the DAG,
# separates stages at shuffle boundaries and schedules tasks.

print("\nACTION triggered.\n")

model_stats_df.show(truncate=False)


# Display physical execution plan

print("\n" + "=" * 75)
print("PHYSICAL EXECUTION PLAN")
print("=" * 75)

model_stats_df.explain(mode="formatted")


# Keep Spark UI alive
print("\n" + "=" * 75)
print("SPARK UI IS ACTIVE")
print("=" * 75)

print("\nOpen this URL in your browser:")
print(spark.sparkContext.uiWebUrl)

print("""
Navigate to:

1. Jobs
2. Open the completed job
3. View DAG Visualization
4. Open the Stages tab

Keep this terminal running while inspecting the Spark UI.
""")

print("Press ENTER after you finish viewing the Spark UI...")

input()

spark.stop()
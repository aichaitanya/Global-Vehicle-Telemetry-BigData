from pyspark.sql import SparkSession

# Create Spark Session
spark = (
    SparkSession.builder
    .appName("TelemetryRDDLineage")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")
sc = spark.sparkContext

print("=" * 75)
print("PART 3.3 - RDD LINEAGE AND FAULT TOLERANCE")
print("=" * 75)

# Load telemetry dataset
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/synthetic_fleet_telemetry.csv")
)

# Convert selected telemetry data to an RDD
# Keep vehicle model and engine temperature.
base_rdd = (
    df.select("vehicle_model", "engine_temp")
    .rdd
)

print("\nBase RDD partitions:", base_rdd.getNumPartitions())

# Narrow transformation: filter
# Each output partition depends on only one input partition.
valid_rdd = base_rdd.filter(
    lambda row: row["engine_temp"] is not None
)

# Narrow transformation: map
# Convert every valid row to:
# (vehicle_model, (engine_temperature, 1))
pair_rdd = valid_rdd.map(
    lambda row: (
        row["vehicle_model"],
        (row["engine_temp"], 1)
    )
)

# Wide transformation: reduceByKey
# Records with the same vehicle model may exist in different
# partitions, therefore Spark must shuffle data across nodes.
aggregated_rdd = pair_rdd.reduceByKey(
    lambda a, b: (
        a[0] + b[0],
        a[1] + b[1]
    ),
    numPartitions=8
)

# Narrow transformation: calculate average
average_rdd = aggregated_rdd.mapValues(
    lambda x: round(x[0] / x[1], 2)
)

# Display lineage graph BEFORE action
print("\n" + "=" * 75)
print("RDD LINEAGE / DEPENDENCY GRAPH")
print("=" * 75)

print(average_rdd.toDebugString().decode("utf-8"))

# Action triggers execution
print("\nAverage engine temperature by vehicle model:\n")

results = sorted(average_rdd.collect())

for model, avg_temp in results:
    print(f"{model:20s} : {avg_temp:.2f}")

# Partition information
print("\nResult partitions:", average_rdd.getNumPartitions())

print("\n" + "=" * 75)
print("FAULT TOLERANCE INTERPRETATION")
print("=" * 75)

print("""
The RDD lineage records how every derived RDD was created from its
parent RDD. If a partition of a derived RDD is lost because an executor
or worker fails, Spark can use this lineage graph to recompute the
missing partition from the required parent partitions.

This avoids eagerly maintaining a complete replicated copy of every
intermediate RDD. Narrow dependencies such as map and filter can usually
be recomputed locally from their parent partitions, while wide
dependencies such as reduceByKey require shuffle dependencies.
""")

spark.stop()
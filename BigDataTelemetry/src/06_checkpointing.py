from pyspark.sql import SparkSession
import os
import shutil


# Spark Session

spark = (
    SparkSession.builder
    .appName("TelemetryCheckpointing")
    .master("local[4]")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")
sc = spark.sparkContext

print("=" * 75)
print("PART 3.4 - ITERATIVE LINEAGE AND CHECKPOINTING")
print("=" * 75)


# Reliable checkpoint directory

checkpoint_dir = os.path.abspath("checkpoints/rdd_checkpoint")

# Remove previous experimental checkpoint
if os.path.exists(checkpoint_dir):
    shutil.rmtree(checkpoint_dir)

os.makedirs(checkpoint_dir, exist_ok=True)

sc.setCheckpointDir(checkpoint_dir)

print("\nCheckpoint directory:")
print(checkpoint_dir)


# Load actual telemetry dataset

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/synthetic_fleet_telemetry.csv")
)


# Prepare representative iterative state

# We use a representative subset because the objective of
# this experiment is lineage behaviour rather than volume.

sample_df = (
    df
    .select("vehicle_id", "engine_temp")
    .filter("engine_temp IS NOT NULL")
    .limit(10000)
)

base_rdd = (
    sample_df.rdd
    .map(
        lambda row: (
            row["vehicle_id"],
            float(row["engine_temp"])
        )
    )
    .repartition(4)
)

print("\nRepresentative records:", base_rdd.count())
print("Initial partitions     :", base_rdd.getNumPartitions())


# Simulate iterative processing

# mapValues represents repeated updates to iterative state.

iterative_rdd = base_rdd

ITERATIONS = 50

for i in range(ITERATIONS):
    iterative_rdd = iterative_rdd.mapValues(
        lambda value: value * 1.0001
    )

print(f"\nApplied {ITERATIONS} iterative state updates.")


# Lineage before checkpoint

print("\n" + "=" * 75)
print("LINEAGE BEFORE CHECKPOINT")
print("=" * 75)

lineage_before = iterative_rdd.toDebugString().decode("utf-8")

print(lineage_before)


# Mark for reliable checkpoint

iterative_rdd.checkpoint()

print("\nCheckpoint requested.")
print(
    "Checkpointed before action:",
    iterative_rdd.isCheckpointed()
)


# Trigger checkpoint materialisation

# checkpoint() itself is lazy.
# count() triggers execution and checkpoint writing.

materialised_count = iterative_rdd.count()

print(
    "\nMaterialised records:",
    materialised_count
)

print(
    "Checkpointed after action:",
    iterative_rdd.isCheckpointed()
)

print(
    "Checkpoint file:",
    iterative_rdd.getCheckpointFile()
)


# Lineage after checkpoint

print("\n" + "=" * 75)
print("LINEAGE AFTER CHECKPOINT")
print("=" * 75)

lineage_after = iterative_rdd.toDebugString().decode("utf-8")

print(lineage_after)


# Verify checkpointed RDD remains usable

print("\nSample checkpointed state:")

for record in iterative_rdd.take(5):
    print(record)

# Interpretation
print("\n" + "=" * 75)
print("CHECKPOINT INTERPRETATION")
print("=" * 75)

print("""
The iterative RDD represents state that is repeatedly transformed.

Spark normally retains lineage so that lost partitions can be
recomputed from their ancestors. As iterative processing continues,
that recovery ancestry can become increasingly complex.

Reliable checkpointing materialises the current state to checkpoint
storage. After materialisation, Spark can use the checkpointed RDD as
a recovery boundary instead of traversing the complete earlier
dependency chain.

This limits recovery complexity for long-running iterative workloads.

Caching is different: cache() primarily improves performance by
retaining computed partitions, but lineage is preserved so lost cache
partitions can still be recomputed. Reliable checkpointing creates a
durable recovery boundary and truncates the dependency ancestry.
""")

spark.stop()
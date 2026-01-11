import time
import csv
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

DATA_PATH = "data/ml-100k/u.data"
OUT_CSV = "results/metrics.csv"

def main():
    spark = SparkSession.builder.appName("MovieLens-ALS-Grid").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    ratings = (spark.read.option("sep", "\t").option("inferSchema", True).csv(DATA_PATH)
               .toDF("userId", "movieId", "rating", "timestamp")
               .select(col("userId").cast("int"),
                       col("movieId").cast("int"),
                       col("rating").cast("float")))

    train, test = ratings.randomSplit([0.8, 0.2], seed=42)

    rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    mae_eval  = RegressionEvaluator(metricName="mae",  labelCol="rating", predictionCol="prediction")

    ranks = [10, 20, 50, 100]
    regs  = [0.01, 0.05, 0.1, 0.2]
    iters = [5, 10]

    rows = []
    best = None

    for r in ranks:
        for reg in regs:
            for it in iters:
                t0 = time.time()

                als = ALS(
                    userCol="userId",
                    itemCol="movieId",
                    ratingCol="rating",
                    coldStartStrategy="drop",
                    nonnegative=True,
                    rank=r,
                    regParam=reg,
                    maxIter=it
                )

                model = als.fit(train)
                preds = model.transform(test)

                rmse = rmse_eval.evaluate(preds)
                mae  = mae_eval.evaluate(preds)
                sec  = time.time() - t0

                row = (r, reg, it, rmse, mae, sec)
                rows.append(row)

                if best is None or rmse < best[3]:
                    best = row

                print(f"rank={r:3d} reg={reg:>4} it={it:2d}  RMSE={rmse:.4f}  MAE={mae:.4f}  time={sec:.1f}s")

    # save results
    import os
    os.makedirs("results", exist_ok=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "regParam", "maxIter", "rmse", "mae", "time_sec"])
        w.writerows(rows)

    print("\nBEST (by RMSE):", best)

    spark.stop()

if __name__ == "__main__":
    main()

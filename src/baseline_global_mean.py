from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, lit
from pyspark.ml.evaluation import RegressionEvaluator

DATA_PATH = "data/ml-100k/u.data"


def main():
    spark = SparkSession.builder.appName("Baseline-GlobalMean").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    ratings = (spark.read.option("sep", "\t").option("inferSchema", True).csv(DATA_PATH)
               .toDF("userId", "movieId", "rating", "timestamp")
               .select(col("userId").cast("int"),
                       col("movieId").cast("int"),
                       col("rating").cast("float")))

    train, test = ratings.randomSplit([0.8, 0.2], seed=42)

    mean_rating = train.select(avg("rating").alias("m")).collect()[0]["m"]

    preds = test.withColumn("prediction", lit(float(mean_rating)))

    rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    mae_eval = RegressionEvaluator(metricName="mae", labelCol="rating", predictionCol="prediction")

    rmse = rmse_eval.evaluate(preds)
    mae = mae_eval.evaluate(preds)

    print(f"Global mean = {mean_rating:.4f}")
    print(f"Baseline RMSE: {rmse:.4f}")
    print(f"Baseline MAE:  {mae:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

DATA_PATH = "data/ml-100k/u.data"

def main():
    spark = SparkSession.builder.appName("MovieLens-ALS").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    ratings = (spark.read
               .option("sep", "\t")
               .option("inferSchema", True)
               .csv(DATA_PATH)
               .toDF("userId", "movieId", "rating", "timestamp")
               .select(col("userId").cast("int"),
                       col("movieId").cast("int"),
                       col("rating").cast("float")))

    train, test = ratings.randomSplit([0.8, 0.2], seed=42)

    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        coldStartStrategy="drop",
        nonnegative=True,
        rank=50,
        regParam=0.1,
        maxIter=10
    )

    model = als.fit(train)
    preds = model.transform(test)

    rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    mae_eval  = RegressionEvaluator(metricName="mae",  labelCol="rating", predictionCol="prediction")

    rmse = rmse_eval.evaluate(preds)
    mae = mae_eval.evaluate(preds)

    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")

    spark.stop()

if __name__ == "__main__":
    main()

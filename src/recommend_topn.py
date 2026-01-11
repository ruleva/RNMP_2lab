from pyspark.sql import SparkSession
from pyspark.sql.functions import col, split

import os

DATA_PATH = "data/ml-100k/u.data"
ITEM_PATH = "data/ml-100k/u.item"

def main():
    spark = SparkSession.builder.appName("ALS-Recs").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    ratings = (spark.read.option("sep", "\t").option("inferSchema", True).csv(DATA_PATH)
               .toDF("userId", "movieId", "rating", "timestamp")
               .select(col("userId").cast("int"),
                       col("movieId").cast("int"),
                       col("rating").cast("float")))

    from pyspark.ml.recommendation import ALS
    als = ALS(
        userCol="userId", itemCol="movieId", ratingCol="rating",
        coldStartStrategy="drop", nonnegative=True,
        rank=100, regParam=0.1, maxIter=10
    )
    model = als.fit(ratings)

    recs = model.recommendForAllUsers(10)  # top 10 for each user
    sample = recs.orderBy("userId").limit(3)


    try:
        items = (spark.read.option("sep", "|").option("inferSchema", True).csv(ITEM_PATH)
                 .toDF("movieId", "title", "release_date", "video_release_date", "imdb_url",
                       "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
                       "Documentary", "Drama", "Fantasy", "FilmNoir", "Horror", "Musical", "Mystery",
                       "Romance", "SciFi", "Thriller", "War", "Western")
                 .select(col("movieId").cast("int"), col("title")))
        # explode recommendations
        from pyspark.sql.functions import explode
        nice = (sample
                .select("userId", explode("recommendations").alias("rec"))
                .select("userId", col("rec.movieId").alias("movieId"), col("rec.rating").alias("score"))
                .join(items, on="movieId", how="left")
                .orderBy("userId", col("score").desc()))
        nice.show(30, truncate=False)
        nice.toPandas().to_csv(
            "results/recommendations_user1_3.csv",
            index=False
        )
    except Exception:
        # fallback without titles
        sample.show(truncate=False)

    spark.stop()

if __name__ == "__main__":
    main()
